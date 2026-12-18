from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import gc
import json
import time
from pathlib import Path

import httpx
import torch

from benchmarks.bench_m1_baseline import _detect_gpu_spec_key
from benchmarks.bench_m2_serving import WorkloadItem, _percentile
from benchmarks.bench_m3_paged import _run_serving_policy, generate_shared_prefix_workload
from minserve.config import ModelConfig
from minserve.engine import PagedEngine
from minserve.model import QwenForCausalLM
from minserve.roofline import HARDWARE_SPECS, decode_step_analysis
from minserve.sampler import SamplingParams
from minserve.scheduler import PagedSchedulerConfig
from minserve.server import create_app


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _bench_pure_decode_for_batch(
    engine: PagedEngine,
    batch_size: int,
    prompt_len: int,
    decode_steps: int,
    runs: int,
    seed: int = 999,
) -> tuple[float, float, list[list[int]]]:
    """Measure steady-state pure-decode throughput at fixed batch_size."""
    vocab_size = engine.model.config.vocab_size
    prompts = [
        [100 + ((b * 37 + i) % (vocab_size - 200)) for i in range(prompt_len)]
        for b in range(batch_size)
    ]

    def _run_once() -> tuple[float, list[list[int]]]:
        engine.block_manager.prefix_cache_hits_tokens = 0
        engine.block_manager.prefix_cache_queries_tokens = 0
        seqs = [
            engine.add_request(
                p,
                SamplingParams(
                    max_new_tokens=decode_steps + 1,
                    temperature=0.0,
                    ignore_eos=True,
                ),
            )
            for p in prompts
        ]
        # Drive prefill until all B sequences have generated token 0 and entered decode
        while any(not s.is_decoding for s in seqs):
            engine.step()

        _sync(engine.device)
        t0 = time.perf_counter()
        for _ in range(decode_steps):
            stats = engine.step()
            assert stats is not None and stats.num_decode_seqs == batch_size
        _sync(engine.device)
        elapsed_s = time.perf_counter() - t0

        # Drain any remaining steps cleanly
        engine.run_to_completion()
        return elapsed_s, [list(s.output_ids) for s in seqs]

    # Warmup
    _ = _run_once()

    times: list[float] = []
    outputs: list[list[int]] = []
    for _ in range(runs):
        elapsed_s, outs = _run_once()
        times.append(elapsed_s)
        outputs = outs

    med_s = sorted(times)[len(times) // 2]
    total_tok_s = (batch_size * decode_steps) / med_s
    tpot_ms = (med_s * 1e3) / decode_steps
    return total_tok_s, tpot_ms, outputs


def _run_http_workload(
    engine: PagedEngine,
    workload: list[WorkloadItem],
    model_name: str,
) -> dict:
    """Measure concurrent OpenAI /v1/completions throughput over ASGI HTTP."""
    app = create_app(engine, model_name=model_name)

    async def _drive() -> dict:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test", timeout=120.0
            ) as client:
                # Warmup
                warm = await client.post(
                    "/v1/completions",
                    json={
                        "model": model_name,
                        "prompt_token_ids": workload[0].prompt_ids[:16],
                        "max_tokens": 2,
                    },
                )
                assert warm.status_code == 200
                engine.cudagraph_replays = 0
                engine.block_manager.prefix_cache_hits_tokens = 0
                engine.block_manager.prefix_cache_queries_tokens = 0

                latencies_ms: list[float] = []
                out_tokens = 0

                async def _send_one(item: WorkloadItem) -> None:
                    nonlocal out_tokens
                    if item.arrival_offset_s > 0:
                        await asyncio.sleep(item.arrival_offset_s)
                    t_req = time.perf_counter()
                    resp = await client.post(
                        "/v1/completions",
                        json={
                            "model": model_name,
                            "prompt_token_ids": item.prompt_ids,
                            "max_tokens": item.max_new_tokens,
                            "temperature": 0.0,
                        },
                    )
                    assert resp.status_code == 200, resp.text
                    data = resp.json()
                    latencies_ms.append((time.perf_counter() - t_req) * 1e3)
                    out_tokens += data["usage"]["completion_tokens"]

                t0 = time.perf_counter()
                await asyncio.gather(*[_send_one(w) for w in workload])
                wall_s = time.perf_counter() - t0
                return {
                    "wall_time_s": wall_s,
                    "output_tok_s": out_tokens / wall_s,
                    "e2e_p50_ms": _percentile(latencies_ms, 50),
                    "e2e_p99_ms": _percentile(latencies_ms, 99),
                    "prefix_hit_pct": 100.0 * engine.block_manager.prefix_cache_hit_rate,
                    "cudagraph_replays": engine.cudagraph_replays,
                }

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_drive())
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, _drive()).result()


def _benchmark_vllm(
    model_id: str,
    dtype_str: str,
    workload: list[WorkloadItem],
    max_model_len: int,
    output_len: int,
) -> dict:
    try:
        from vllm import LLM
        from vllm import SamplingParams as VllmSamplingParams
    except Exception as exc:
        return {"skipped": True, "reason": str(exc)}

    try:
        llm = LLM(
            model=model_id,
            dtype=dtype_str,
            enable_prefix_caching=True,
            enable_chunked_prefill=True,
            gpu_memory_utilization=0.80,
            max_model_len=max_model_len,
        )
        prompts = [{"prompt_token_ids": w.prompt_ids} for w in workload]
        sp = VllmSamplingParams(temperature=0.0, max_tokens=output_len)

        # Warmup
        _ = llm.generate(prompts[:2], sp)

        times: list[float] = []
        total_out = 0
        for _ in range(2):
            t0 = time.perf_counter()
            outs = llm.generate(prompts, sp)
            times.append(time.perf_counter() - t0)
            total_out = sum(len(o.outputs[0].token_ids) for o in outs)

        med_s = sorted(times)[len(times) // 2]
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {
            "skipped": False,
            "wall_time_s": med_s,
            "output_tok_s": total_out / med_s,
            "total_out_tokens": total_out,
        }
    except Exception as exc:
        return {"skipped": True, "reason": f"vLLM run failed: {exc}"}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Milestone 4 benchmark: CUDA Graph roofline sweep + HTTP + optional vLLM."
    )
    parser.add_argument("--model", default=None, help="HF model ID/dir; omit to use tiny CPU model")
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--decode-prompt-len", type=int, default=64)
    parser.add_argument("--decode-steps", type=int, default=64)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--num-requests", type=int, default=16)
    parser.add_argument("--arrival-rate", type=float, default=10.0)
    parser.add_argument("--prefix-len", type=int, default=256)
    parser.add_argument("--output-len", type=int, default=48)
    parser.add_argument("--chunk-budget", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--num-blocks", type=int, default=512)
    parser.add_argument("--max-model-len", type=int, default=512)
    parser.add_argument("--ttft-slo-ms", type=float, default=500.0)
    parser.add_argument("--tpot-slo-ms", type=float, default=50.0)
    parser.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--compare-vllm", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    if args.model is None:
        torch.manual_seed(0)
        cfg = ModelConfig.tiny(qwen3=False)
        cfg = ModelConfig(**{**cfg.__dict__, "eos_token_id": None})
        dtype = torch.float32
        model = QwenForCausalLM(cfg).to(device=device, dtype=dtype).eval()
        label = "tiny-2L-cpu"
    else:
        dtype = getattr(torch, args.dtype)
        model = QwenForCausalLM.from_pretrained(args.model, dtype=dtype, device=device)
        label = args.model

    batches = sorted(set(args.batches))
    max_b = max(batches)
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    gpu_key = _detect_gpu_spec_key()
    hw = HARDWARE_SPECS[gpu_key] if gpu_key is not None else None
    elem_bytes = float(torch.empty((), dtype=dtype).element_size())

    eager_engine = PagedEngine(
        model,
        scheduler_config=PagedSchedulerConfig(
            max_num_seqs=max_b,
            max_num_batched_tokens=max(args.chunk_budget, max_b * args.decode_prompt_len),
            max_model_len=args.max_model_len,
            block_size=args.block_size,
            num_blocks=args.num_blocks,
            enable_chunked_prefill=True,
            enable_prefix_caching=False,
            use_triton=True,
            use_cudagraph=False,
        ),
    )
    graph_engine = PagedEngine(
        model,
        scheduler_config=PagedSchedulerConfig(
            max_num_seqs=max_b,
            max_num_batched_tokens=max(args.chunk_budget, max_b * args.decode_prompt_len),
            max_model_len=args.max_model_len,
            block_size=args.block_size,
            num_blocks=args.num_blocks,
            enable_chunked_prefill=True,
            enable_prefix_caching=False,
            use_triton=True,
            use_cudagraph=True,
            cudagraph_batch_sizes=tuple(batches),
        ),
    )

    print(f"Model: {label} | Device: {dev_name} ({dtype})")
    print(
        f"CUDA Graph captured: "
        f"{bool(graph_engine.graph_runner and graph_engine.graph_runner.is_captured)} "
        f"| buckets={batches}\n"
    )

    # Part A: Decode batch roofline sweep
    sweep_header = (
        f"{'Batch':>5} | {'Eager tok/s':>11} | {'Graph tok/s':>11} | {'Speedup':>7} | "
        f"{'Graph TPOT':>10} | {'Roofline':>10} | {'HBM %':>6}"
    )
    print("Part A — Pure-Decode Batch Sweep:")
    print(sweep_header)
    print("-" * len(sweep_header))

    sweep_results: list[dict] = []
    parity_checks: dict[str, bool] = {}

    for b in batches:
        eager_tok_s, eager_tpot_ms, eager_outs = _bench_pure_decode_for_batch(
            eager_engine, b, args.decode_prompt_len, args.decode_steps, args.runs
        )
        graph_tok_s, graph_tpot_ms, graph_outs = _bench_pure_decode_for_batch(
            graph_engine, b, args.decode_prompt_len, args.decode_steps, args.runs
        )
        if b in (1, 4):
            parity_checks[f"B={b}"] = eager_outs == graph_outs

        speedup = graph_tok_s / max(eager_tok_s, 1e-9)
        if hw is not None:
            ctx = args.decode_prompt_len + args.decode_steps // 2
            roof = decode_step_analysis(
                model.config,
                hw,
                batch_size=b,
                context_len=ctx,
                weight_dtype_bytes=elem_bytes,
                kv_dtype_bytes=elem_bytes,
            )
            roof_str = f"{roof.total_tok_per_s:10.1f}"
            hbm_pct = 100.0 * graph_tok_s / roof.total_tok_per_s
            hbm_str = f"{hbm_pct:5.1f}%"
            roof_tok_s = roof.total_tok_per_s
        else:
            roof_str = "       n/a"
            hbm_str = "   n/a"
            hbm_pct = None
            roof_tok_s = None

        print(
            f"{b:>5} | {eager_tok_s:>11.1f} | {graph_tok_s:>11.1f} | {speedup:>6.2f}x | "
            f"{graph_tpot_ms:>8.2f}ms | {roof_str} | {hbm_str}"
        )
        sweep_results.append(
            {
                "batch_size": b,
                "eager_tok_s": eager_tok_s,
                "eager_tpot_ms": eager_tpot_ms,
                "graph_tok_s": graph_tok_s,
                "graph_tpot_ms": graph_tpot_ms,
                "speedup": speedup,
                "roofline_tok_s": roof_tok_s,
                "graph_hbm_pct": hbm_pct,
            }
        )

    print(f"\nDecode greedy parity (Eager == CUDAGraph): {parity_checks}")
    print(f"Total CUDA Graph replays during sweep: {graph_engine.cudagraph_replays}\n")

    del eager_engine, graph_engine
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Part B: Shared-prefix continuous batching + HTTP/SSE + optional vLLM
    workload = generate_shared_prefix_workload(
        num_requests=args.num_requests,
        arrival_rate_rps=args.arrival_rate,
        vocab_size=model.config.vocab_size,
        prefix_len=args.prefix_len,
        output_len=args.output_len,
    )

    m3_eager_serve = PagedEngine(
        model,
        scheduler_config=PagedSchedulerConfig(
            max_num_seqs=max_b,
            max_num_batched_tokens=args.chunk_budget,
            max_model_len=args.max_model_len,
            block_size=args.block_size,
            num_blocks=args.num_blocks,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,
            use_triton=True,
            use_cudagraph=False,
        ),
    )
    m4_graph_serve = PagedEngine(
        model,
        scheduler_config=PagedSchedulerConfig(
            max_num_seqs=max_b,
            max_num_batched_tokens=args.chunk_budget,
            max_model_len=args.max_model_len,
            block_size=args.block_size,
            num_blocks=args.num_blocks,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,
            use_triton=True,
            use_cudagraph=True,
            cudagraph_batch_sizes=tuple(batches),
        ),
    )

    m3_res = _run_serving_policy(m3_eager_serve, workload, args.ttft_slo_ms, args.tpot_slo_ms)
    m4_graph_serve.cudagraph_replays = 0
    m4_res = _run_serving_policy(m4_graph_serve, workload, args.ttft_slo_ms, args.tpot_slo_ms)
    m4_res["cudagraph_replays"] = m4_graph_serve.cudagraph_replays

    m4_http_res = _run_http_workload(m4_graph_serve, workload, label)

    print(
        f"Part B — Shared-Prefix Serving ({args.num_requests} reqs, "
        f"prefix={args.prefix_len}, out={args.output_len} @ {args.arrival_rate:.1f} req/s):"
    )
    print(
        f"  M3 Paged+Radix (eager):     out={m3_res['output_tok_s']:6.1f} tok/s | "
        f"TTFT p50={m3_res['ttft_p50_ms']:5.1f} ms | TPOT p50={m3_res['tpot_p50_ms']:5.1f} ms | "
        f"hit={m3_res['prefix_hit_pct']:4.1f}%"
    )
    print(
        f"  M4 Paged+Radix+CUDAGraph:   out={m4_res['output_tok_s']:6.1f} tok/s | "
        f"TTFT p50={m4_res['ttft_p50_ms']:5.1f} ms | TPOT p50={m4_res['tpot_p50_ms']:5.1f} ms | "
        f"hit={m4_res['prefix_hit_pct']:4.1f}% | replays={m4_res['cudagraph_replays']}"
    )
    print(
        f"  M4 HTTP/SSE (async client): out={m4_http_res['output_tok_s']:6.1f} tok/s | "
        f"e2e p50={m4_http_res['e2e_p50_ms']:5.1f} ms | "
        f"replays={m4_http_res['cudagraph_replays']}"
    )

    vllm_res: dict | None = None
    if args.compare_vllm and args.model is not None:
        del model, m3_eager_serve, m4_graph_serve
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        vllm_res = _benchmark_vllm(
            args.model, args.dtype, workload, args.max_model_len, args.output_len
        )
        if not vllm_res.get("skipped", True):
            print(
                f"  vLLM (offline prefix+chunk): out={vllm_res['output_tok_s']:6.1f} tok/s "
                f"({vllm_res['wall_time_s']:.2f} s)"
            )
        else:
            print(f"  vLLM skipped: {vllm_res['reason']}")

    payload = {
        "model": label,
        "device": dev_name,
        "dtype": str(dtype),
        "batches": batches,
        "parity_checks": parity_checks,
        "decode_sweep": sweep_results,
        "serving": {
            "m3_eager": {k: v for k, v in m3_res.items() if k != "sample_outputs"},
            "m4_cudagraph": {k: v for k, v in m4_res.items() if k != "sample_outputs"},
            "m4_http": m4_http_res,
            "vllm": vllm_res,
        },
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved results to {args.output}")


if __name__ == "__main__":
    main()
