from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path

import torch


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def build_deterministic_workloads(
    batches: list[int],
    prompt_len: int,
    decode_tokens: int,
    prefix_requests: int,
    prefix_len: int,
    prefix_output_len: int,
    prefix_runs: int = 2,
    vocab_size: int = 151_936,
    seed: int = 2026,
) -> dict:
    """Create deterministic token-ID workloads shared verbatim by minserve and vLLM."""
    rng = random.Random(seed)
    lo = min(100, max(1, vocab_size // 8))
    hi = max(lo + 1, vocab_size - lo)
    span = hi - lo
    batch_prompts: dict[str, list[list[int]]] = {}
    for b in batches:
        batch_prompts[str(b)] = [
            [lo + ((idx * 53 + j * 7) % span) for j in range(prompt_len)]
            for idx in range(b)
        ]

    shared_prefix = [rng.randint(lo, hi) for _ in range(prefix_len)]
    prefix_seed_prompt = shared_prefix + [rng.randint(lo, hi) for _ in range(32)]
    prefix_prompt_sets = [
        [
            shared_prefix + [rng.randint(lo, hi) for _ in range(rng.randint(24, 48))]
            for _ in range(prefix_requests)
        ]
        for _ in range(prefix_runs)
    ]

    return {
        "batches": batches,
        "prompt_len": prompt_len,
        "decode_tokens": decode_tokens,
        "prefix_requests": prefix_requests,
        "prefix_len": prefix_len,
        "prefix_output_len": prefix_output_len,
        "prefix_runs": prefix_runs,
        "batch_prompts": batch_prompts,
        "prefix_seed_prompt": prefix_seed_prompt,
        "prefix_prompt_sets": prefix_prompt_sets,
    }


def _run_minserve_batch_e2e(
    engine,
    prompts: list[list[int]],
    decode_tokens: int,
    runs: int,
) -> dict:
    from minserve.sampler import SamplingParams

    bsz = len(prompts)

    def _once() -> tuple[float, float, list[list[int]]]:
        engine.block_manager.prefix_cache_hits_tokens = 0
        engine.block_manager.prefix_cache_queries_tokens = 0
        seqs = [
            engine.add_request(
                p,
                SamplingParams(max_new_tokens=decode_tokens, temperature=0.0, ignore_eos=True),
            )
            for p in prompts
        ]
        _sync(engine.device)
        t_start = time.perf_counter()

        # Prefill phase until all B sequences have emitted token 0 and entered decode
        while any(not s.is_decoding for s in seqs):
            engine.step()

        _sync(engine.device)
        t_decode_start = time.perf_counter()
        decode_steps = 0
        while engine.has_unfinished_requests():
            stats = engine.step()
            if stats is not None and stats.num_decode_seqs == bsz:
                decode_steps += 1
        _sync(engine.device)
        t_end = time.perf_counter()

        e2e_s = t_end - t_start
        decode_s = t_end - t_decode_start
        assert decode_steps == decode_tokens - 1, (
            f"Expected {decode_tokens - 1} full decode steps at B={bsz}, got {decode_steps}"
        )
        return e2e_s, decode_s, [list(s.output_ids) for s in seqs]

    # Warmup
    _ = _once()

    e2e_times: list[float] = []
    dec_times: list[float] = []
    outs: list[list[int]] = []
    for _ in range(runs):
        e2e_s, dec_s, outs = _once()
        e2e_times.append(e2e_s)
        dec_times.append(dec_s)

    med_e2e = sorted(e2e_times)[len(e2e_times) // 2]
    med_dec = sorted(dec_times)[len(dec_times) // 2]
    return {
        "batch_size": bsz,
        "e2e_time_s": med_e2e,
        "e2e_tok_s": (bsz * decode_tokens) / med_e2e,
        "decode_time_s": med_dec,
        "decode_tok_s": (bsz * (decode_tokens - 1)) / med_dec,
        "tpot_ms": (med_dec * 1e3) / max(decode_tokens - 1, 1),
        "sample_output_0": outs[0][:32],
    }


def _run_minserve_prefix_batch(
    engine,
    seed_prompt: list[int],
    prompt_sets: list[list[list[int]]],
    output_len: int,
) -> dict:
    from minserve.sampler import SamplingParams

    def _once(prompts: list[list[int]]) -> tuple[float, float, int, int]:
        engine.block_manager.prefix_cache_hits_tokens = 0
        engine.block_manager.prefix_cache_queries_tokens = 0
        engine.cudagraph_replays = 0
        seqs = [
            engine.add_request(
                p,
                SamplingParams(max_new_tokens=output_len, temperature=0.0, ignore_eos=True),
            )
            for p in prompts
        ]
        _sync(engine.device)
        t0 = time.perf_counter()
        engine.run_to_completion()
        _sync(engine.device)
        wall_s = time.perf_counter() - t0
        out_toks = sum(len(s.output_ids) for s in seqs)
        in_toks = sum(s.prompt_len for s in seqs)
        return wall_s, 100.0 * engine.block_manager.prefix_cache_hit_rate, out_toks, in_toks

    # Seed the shared system prefix into the cache and warm up kernels
    _run_minserve_warmup(engine, [seed_prompt], 8)

    times: list[float] = []
    hits: list[float] = []
    out_toks = 0
    in_toks = 0
    for prompts in prompt_sets:
        wall_s, hit_pct, out_toks, in_toks = _once(prompts)
        times.append(wall_s)
        hits.append(hit_pct)

    med_idx = sorted(range(len(times)), key=times.__getitem__)[len(times) // 2]
    med_s = times[med_idx]
    return {
        "wall_time_s": med_s,
        "output_tok_s": out_toks / med_s,
        "total_tok_s": (in_toks + out_toks) / med_s,
        "prefix_hit_pct": hits[med_idx],
        "cudagraph_replays": engine.cudagraph_replays,
    }


def _run_minserve_warmup(engine, prompts: list[list[int]], max_new: int) -> None:
    from minserve.sampler import SamplingParams

    sp = SamplingParams(max_new_tokens=max_new, temperature=0.0, ignore_eos=True)
    for p in prompts:
        engine.add_request(p, sp)
    engine.run_to_completion()


def run_minserve_suite(args: argparse.Namespace, workload: dict) -> dict:
    from benchmarks.bench_m1_baseline import _detect_gpu_spec_key
    from minserve.config import ModelConfig
    from minserve.engine import PagedEngine
    from minserve.model import QwenForCausalLM
    from minserve.roofline import HARDWARE_SPECS, decode_step_analysis
    from minserve.scheduler import PagedSchedulerConfig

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

    batches: list[int] = workload["batches"]
    max_b = max(max(batches), workload["prefix_requests"])
    prompt_len: int = workload["prompt_len"]
    decode_tokens: int = workload["decode_tokens"]
    max_model_len = args.max_model_len
    block_size = args.block_size
    num_blocks = max(args.num_blocks, max_b * ((max_model_len + block_size - 1) // block_size))

    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    gpu_key = _detect_gpu_spec_key()
    hw = HARDWARE_SPECS[gpu_key] if gpu_key is not None else None
    elem_bytes = float(torch.empty((), dtype=dtype).element_size())

    eager_engine = PagedEngine(
        model,
        scheduler_config=PagedSchedulerConfig(
            max_num_seqs=max_b,
            max_num_batched_tokens=max(args.chunk_budget, max(batches) * prompt_len),
            max_model_len=max_model_len,
            block_size=block_size,
            num_blocks=num_blocks,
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
            max_num_batched_tokens=max(args.chunk_budget, max(batches) * prompt_len),
            max_model_len=max_model_len,
            block_size=block_size,
            num_blocks=num_blocks,
            enable_chunked_prefill=True,
            enable_prefix_caching=False,
            use_triton=True,
            use_cudagraph=True,
            cudagraph_batch_sizes=tuple(batches),
        ),
    )

    captured = bool(graph_engine.graph_runner and graph_engine.graph_runner.is_captured)
    print(
        f"[minserve] Model={label} | Device={dev_name} ({dtype}) | Graph captured={captured}",
        flush=True,
    )

    batch_rows: list[dict] = []
    for b in batches:
        prompts = workload["batch_prompts"][str(b)]
        e_res = _run_minserve_batch_e2e(eager_engine, prompts, decode_tokens, args.runs)
        g_res = _run_minserve_batch_e2e(graph_engine, prompts, decode_tokens, args.runs)

        roof_tok_s = None
        hbm_pct = None
        if hw is not None:
            ctx = prompt_len + decode_tokens // 2
            roof = decode_step_analysis(
                model.config,
                hw,
                batch_size=b,
                context_len=ctx,
                weight_dtype_bytes=elem_bytes,
                kv_dtype_bytes=elem_bytes,
            )
            roof_tok_s = roof.total_tok_per_s
            hbm_pct = 100.0 * g_res["decode_tok_s"] / roof_tok_s

        row = {
            "batch_size": b,
            "eager_e2e_tok_s": e_res["e2e_tok_s"],
            "eager_decode_tok_s": e_res["decode_tok_s"],
            "graph_e2e_tok_s": g_res["e2e_tok_s"],
            "graph_decode_tok_s": g_res["decode_tok_s"],
            "graph_tpot_ms": g_res["tpot_ms"],
            "graph_speedup": g_res["decode_tok_s"] / max(e_res["decode_tok_s"], 1e-9),
            "roofline_tok_s": roof_tok_s,
            "graph_hbm_pct": hbm_pct,
            "eager_graph_parity": e_res["sample_output_0"] == g_res["sample_output_0"],
            "sample_output_0": g_res["sample_output_0"],
        }
        batch_rows.append(row)
        print(
            f"  [minserve] B={b:>2} | eager_e2e={row['eager_e2e_tok_s']:6.1f} | "
            f"graph_e2e={row['graph_e2e_tok_s']:6.1f} | "
            f"graph_dec={row['graph_decode_tok_s']:6.1f} | "
            f"tpot={row['graph_tpot_ms']:5.2f}ms | hbm={hbm_pct or 0:5.1f}%",
            flush=True,
        )

    del eager_engine, graph_engine
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Shared-prefix offline batch throughput (32 requests, prefix_len=256)
    prefix_seed = workload["prefix_seed_prompt"]
    prefix_sets = workload["prefix_prompt_sets"][: args.runs]
    prefix_out_len = workload["prefix_output_len"]
    prefix_bsz = workload["prefix_requests"]
    prefix_buckets = tuple(sorted(set(batches + [prefix_bsz])))

    radix_eager = PagedEngine(
        model,
        scheduler_config=PagedSchedulerConfig(
            max_num_seqs=prefix_bsz,
            max_num_batched_tokens=args.chunk_budget,
            max_model_len=max_model_len,
            block_size=block_size,
            num_blocks=num_blocks,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,
            use_triton=True,
            use_cudagraph=False,
        ),
    )
    radix_graph = PagedEngine(
        model,
        scheduler_config=PagedSchedulerConfig(
            max_num_seqs=prefix_bsz,
            max_num_batched_tokens=args.chunk_budget,
            max_model_len=max_model_len,
            block_size=block_size,
            num_blocks=num_blocks,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,
            use_triton=True,
            use_cudagraph=True,
            cudagraph_batch_sizes=prefix_buckets,
        ),
    )
    prefix_eager_res = _run_minserve_prefix_batch(
        radix_eager, prefix_seed, prefix_sets, prefix_out_len
    )
    prefix_graph_res = _run_minserve_prefix_batch(
        radix_graph, prefix_seed, prefix_sets, prefix_out_len
    )
    print(
        f"  [minserve] Prefix batch ({prefix_bsz} reqs): "
        f"eager={prefix_eager_res['output_tok_s']:.1f} tok/s | "
        f"graph={prefix_graph_res['output_tok_s']:.1f} tok/s "
        f"(hit={prefix_graph_res['prefix_hit_pct']:.1f}%)",
        flush=True,
    )

    return {
        "model": label,
        "device": dev_name,
        "gpu_key": gpu_key,
        "dtype": str(dtype),
        "batch_sweep": batch_rows,
        "prefix_batch_eager": prefix_eager_res,
        "prefix_batch_graph": prefix_graph_res,
    }


def _shutdown_vllm(llm) -> None:
    try:
        engine = getattr(llm, "llm_engine", None)
        if engine is not None:
            core = getattr(engine, "engine_core", None)
            if core is not None and hasattr(core, "shutdown"):
                core.shutdown()
    except Exception:
        pass
    try:
        from vllm.distributed.parallel_state import destroy_model_parallel

        destroy_model_parallel()
    except Exception:
        pass
    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    time.sleep(2.0)


def run_vllm_suite(args: argparse.Namespace, workload: dict) -> dict:
    import vllm
    from vllm import LLM
    from vllm import SamplingParams as VllmSamplingParams

    if args.model is None:
        raise ValueError("--model is required for --runner vllm")

    batches: list[int] = workload["batches"]
    decode_tokens: int = workload["decode_tokens"]
    prefix_seed: list[int] = workload["prefix_seed_prompt"]
    prefix_sets: list[list[list[int]]] = workload["prefix_prompt_sets"][: args.runs]
    prefix_out_len: int = workload["prefix_output_len"]
    prefix_bsz: int = workload["prefix_requests"]
    max_seqs = max(max(batches), prefix_bsz)
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(
        f"[vLLM {vllm.__version__}] Model={args.model} | Device={dev_name} ({args.dtype})",
        flush=True,
    )

    # 1. Fixed-batch decode sweep (prefix caching OFF to match minserve's Part A cleanly)
    llm_sweep = LLM(
        model=args.model,
        dtype=args.dtype,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        max_num_seqs=max_seqs,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    sp_batch = VllmSamplingParams(
        temperature=0.0,
        max_tokens=decode_tokens,
        ignore_eos=True,
    )

    # Warmup
    _ = llm_sweep.generate(
        [{"prompt_token_ids": workload["batch_prompts"]["1"][0]}],
        VllmSamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True),
        use_tqdm=False,
    )

    batch_rows: list[dict] = []
    for b in batches:
        prompts = [{"prompt_token_ids": p} for p in workload["batch_prompts"][str(b)]]
        # Per-batch warmup so CUDA graph bucket is hot
        _ = llm_sweep.generate(prompts, sp_batch, use_tqdm=False)

        times: list[float] = []
        outs = None
        for _ in range(args.runs):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            outs = llm_sweep.generate(prompts, sp_batch, use_tqdm=False)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)

        med_s = sorted(times)[len(times) // 2]
        assert outs is not None
        out_toks = sum(len(o.outputs[0].token_ids) for o in outs)
        row = {
            "batch_size": b,
            "e2e_time_s": med_s,
            "e2e_tok_s": out_toks / med_s,
            "sample_output_0": list(outs[0].outputs[0].token_ids)[:32],
        }
        batch_rows.append(row)
        print(
            f"  [vLLM] B={b:>2} | e2e={row['e2e_tok_s']:6.1f} tok/s ({med_s:.3f}s)",
            flush=True,
        )

    _shutdown_vllm(llm_sweep)

    # 2. Shared-prefix offline batch throughput (prefix caching ON)
    llm_prefix = LLM(
        model=args.model,
        dtype=args.dtype,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        max_num_seqs=max_seqs,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    sp_prefix = VllmSamplingParams(
        temperature=0.0,
        max_tokens=prefix_out_len,
        ignore_eos=True,
    )
    # Seed the shared system prefix into APC and warm up kernels (same as minserve)
    _ = llm_prefix.generate(
        [{"prompt_token_ids": prefix_seed}],
        VllmSamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True),
        use_tqdm=False,
    )

    p_times: list[float] = []
    out_toks = 0
    in_toks = 0
    for prompt_set in prefix_sets:
        vllm_prompts = [{"prompt_token_ids": p} for p in prompt_set]
        in_toks = sum(len(p) for p in prompt_set)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        p_outs = llm_prefix.generate(vllm_prompts, sp_prefix, use_tqdm=False)
        torch.cuda.synchronize()
        p_times.append(time.perf_counter() - t0)
        out_toks = sum(len(o.outputs[0].token_ids) for o in p_outs)

    med_p = sorted(p_times)[len(p_times) // 2]
    prefix_res = {
        "wall_time_s": med_p,
        "output_tok_s": out_toks / med_p,
        "total_tok_s": (in_toks + out_toks) / med_p,
    }
    print(
        f"  [vLLM] Prefix batch ({prefix_bsz} reqs): "
        f"{prefix_res['output_tok_s']:.1f} tok/s ({med_p:.3f}s)",
        flush=True,
    )

    _shutdown_vllm(llm_prefix)

    return {
        "vllm_version": vllm.__version__,
        "model": args.model,
        "device": dev_name,
        "dtype": args.dtype,
        "batch_sweep": batch_rows,
        "prefix_batch": prefix_res,
    }


def merge_and_print(minserve_data: dict, vllm_data: dict | None, workload: dict) -> dict:
    vllm_by_b = (
        {r["batch_size"]: r for r in vllm_data["batch_sweep"]} if vllm_data is not None else {}
    )

    print(
        f"\n=== Apples-to-Apples Comparison: {minserve_data['model']} "
        f"on {minserve_data['device']} ===\n"
    )
    header = (
        f"{'Batch':>5} | {'minserve Eager':>14} | {'minserve Graph':>14} | "
        f"{'vLLM e2e':>10} | {'% of vLLM':>9} | {'HBM %':>6} | {'Parity'}"
    )
    print(header)
    print("-" * len(header))

    merged_batches: list[dict] = []
    for row in minserve_data["batch_sweep"]:
        b = row["batch_size"]
        vr = vllm_by_b.get(b)
        v_tok = vr["e2e_tok_s"] if vr is not None else None
        pct_vllm = (100.0 * row["graph_e2e_tok_s"] / v_tok) if v_tok else None
        parity_vllm = (
            row["sample_output_0"] == vr["sample_output_0"] if vr is not None else None
        )
        v_str = f"{v_tok:10.1f}" if v_tok is not None else "       n/a"
        pct_str = f"{pct_vllm:8.1f}%" if pct_vllm is not None else "      n/a"
        hbm_str = f"{row['graph_hbm_pct']:5.1f}%" if row["graph_hbm_pct"] is not None else "   n/a"
        par_str = str(parity_vllm) if parity_vllm is not None else "n/a"

        print(
            f"{b:>5} | {row['eager_e2e_tok_s']:>14.1f} | {row['graph_e2e_tok_s']:>14.1f} | "
            f"{v_str} | {pct_str} | {hbm_str} | {par_str}"
        )
        merged_batches.append(
            {
                "batch_size": b,
                "minserve_eager_e2e_tok_s": row["eager_e2e_tok_s"],
                "minserve_graph_e2e_tok_s": row["graph_e2e_tok_s"],
                "minserve_graph_decode_tok_s": row["graph_decode_tok_s"],
                "minserve_graph_tpot_ms": row["graph_tpot_ms"],
                "minserve_roofline_tok_s": row["roofline_tok_s"],
                "minserve_hbm_pct": row["graph_hbm_pct"],
                "vllm_e2e_tok_s": v_tok,
                "minserve_pct_of_vllm": pct_vllm,
                "exact_parity_vs_vllm_first32": parity_vllm,
            }
        )

    mg = minserve_data["prefix_batch_graph"]
    me = minserve_data["prefix_batch_eager"]
    vp = vllm_data["prefix_batch"] if vllm_data is not None else None
    print("\nShared-prefix batch throughput:")
    print(
        f"  minserve (Radix eager): {me['output_tok_s']:7.1f} out tok/s ({me['wall_time_s']:.3f}s)"
    )
    print(
        f"  minserve (Radix graph): {mg['output_tok_s']:7.1f} out tok/s "
        f"({mg['wall_time_s']:.3f}s, hit={mg['prefix_hit_pct']:.1f}%)"
    )
    pct_p = None
    if vp is not None:
        pct_p = 100.0 * mg["output_tok_s"] / vp["output_tok_s"]
        print(
            f"  vLLM (prefix+chunked):  {vp['output_tok_s']:7.1f} out tok/s "
            f"({vp['wall_time_s']:.3f}s) -> minserve is {pct_p:.1f}% of vLLM"
        )

    return {
        "model": minserve_data["model"],
        "device": minserve_data["device"],
        "gpu_key": minserve_data["gpu_key"],
        "dtype": minserve_data["dtype"],
        "vllm_version": vllm_data.get("vllm_version") if vllm_data is not None else None,
        "workload": {
            "batches": workload["batches"],
            "prompt_len": workload["prompt_len"],
            "decode_tokens": workload["decode_tokens"],
            "prefix_requests": workload["prefix_requests"],
            "prefix_len": workload["prefix_len"],
            "prefix_output_len": workload["prefix_output_len"],
        },
        "batch_comparison": merged_batches,
        "prefix_batch_comparison": {
            "minserve_eager": me,
            "minserve_graph": mg,
            "vllm": vp,
            "minserve_pct_of_vllm": pct_p,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apples-to-apples minserve vs vLLM benchmark."
    )
    parser.add_argument(
        "--runner",
        required=True,
        choices=["make-workload", "minserve", "vllm", "merge"],
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minserve-json", type=Path, default=None)
    parser.add_argument("--vllm-json", type=Path, default=None)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    parser.add_argument("--prompt-len", type=int, default=64)
    parser.add_argument("--decode-tokens", type=int, default=128)
    parser.add_argument("--prefix-requests", type=int, default=32)
    parser.add_argument("--prefix-len", type=int, default=256)
    parser.add_argument("--prefix-output-len", type=int, default=64)
    parser.add_argument("--vocab-size", type=int, default=151_936)
    parser.add_argument("--chunk-budget", type=int, default=512)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--num-blocks", type=int, default=1024)
    parser.add_argument("--max-model-len", type=int, default=512)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.runner == "make-workload":
        wl = build_deterministic_workloads(
            batches=args.batches,
            prompt_len=args.prompt_len,
            decode_tokens=args.decode_tokens,
            prefix_requests=args.prefix_requests,
            prefix_len=args.prefix_len,
            prefix_output_len=args.prefix_output_len,
            prefix_runs=args.runs,
            vocab_size=args.vocab_size,
        )
        args.workload.parent.mkdir(parents=True, exist_ok=True)
        args.workload.write_text(json.dumps(wl), encoding="utf-8")
        print(f"Wrote workload to {args.workload}", flush=True)
        return

    workload = json.loads(args.workload.read_text(encoding="utf-8"))

    if args.runner == "merge":
        assert args.minserve_json is not None
        ms_data = json.loads(args.minserve_json.read_text(encoding="utf-8"))
        v_data = (
            json.loads(args.vllm_json.read_text(encoding="utf-8"))
            if args.vllm_json is not None and args.vllm_json.exists()
            else None
        )
        merged = merge_and_print(ms_data, v_data, workload)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(merged, indent=2), encoding="utf-8")
        print(f"\nSaved merged results to {args.output}", flush=True)
        return

    if args.runner == "minserve":
        res = run_minserve_suite(args, workload)
    else:
        res = run_vllm_suite(args, workload)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {args.runner} results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
