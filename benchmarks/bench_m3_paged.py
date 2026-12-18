from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from benchmarks.bench_m2_serving import WorkloadItem, _percentile
from minserve.config import ModelConfig
from minserve.engine import ContinuousEngine, PagedEngine
from minserve.kernels.paged_ops import (
    TRITON_AVAILABLE,
    fused_rope_and_kv_write,
    fused_rope_and_kv_write_ref,
    paged_decode_attention,
    paged_decode_attention_ref,
)
from minserve.model import QwenForCausalLM, RotaryEmbedding
from minserve.sampler import SamplingParams
from minserve.scheduler import PagedSchedulerConfig, SchedulerConfig
from minserve.sequence import Sequence


@dataclass(frozen=True)
class TritonCheckResult:
    name: str
    max_diff: float
    passed: bool


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def generate_shared_prefix_workload(
    num_requests: int,
    arrival_rate_rps: float,
    vocab_size: int,
    prefix_len: int = 256,
    suffix_range: tuple[int, int] = (24, 48),
    output_len: int = 48,
    seed: int = 42,
) -> list[WorkloadItem]:
    """Generate Poisson workload where requests share a common system prefix."""
    rng = random.Random(seed)
    shared_prefix = [rng.randint(16, vocab_size - 1) for _ in range(prefix_len)]
    items: list[WorkloadItem] = []
    t = 0.0
    for i in range(num_requests):
        if i > 0 and arrival_rate_rps > 0:
            t += rng.expovariate(arrival_rate_rps)
        s_len = rng.randint(*suffix_range)
        suffix = [rng.randint(16, vocab_size - 1) for _ in range(s_len)]
        items.append(
            WorkloadItem(
                arrival_offset_s=t,
                prompt_ids=shared_prefix + suffix,
                max_new_tokens=output_len,
            )
        )
    return items


@torch.inference_mode()
def verify_triton_kernels(device: torch.device) -> dict:
    """Verify Triton vs PyTorch references across dtypes, batch sizes, and GQA shapes."""
    if device.type != "cuda" or not TRITON_AVAILABLE:
        return {"skipped": True, "reason": "CUDA + Triton required"}

    checks: list[TritonCheckResult] = []
    block_size = 16

    # 1. Verify fused_rope_and_kv_write
    for dtype, rtol, atol in [
        (torch.float32, 1e-5, 1e-5),
        (torch.bfloat16, 1.6e-2, 2e-2),
    ]:
        rope = RotaryEmbedding(128, rope_theta=1_000_000.0).to(device)
        for num_tokens in [1, 16, 128]:
            num_blocks = 64
            h_q, h_kv, head_dim = 16, 2, 128
            torch.manual_seed(10 + num_tokens)
            q = torch.randn((num_tokens, h_q, head_dim), dtype=dtype, device=device)
            k = torch.randn((num_tokens, h_kv, head_dim), dtype=dtype, device=device)
            v = torch.randn((num_tokens, h_kv, head_dim), dtype=dtype, device=device)
            pos = torch.randint(0, 512, (num_tokens,), device=device)
            cos, sin = rope.forward_1d(pos, dtype=dtype)
            perm = torch.randperm(num_blocks * block_size, device=device)[:num_tokens].to(
                torch.int32
            )

            kc_ref = torch.zeros(
                (num_blocks, h_kv, block_size, head_dim), dtype=dtype, device=device
            )
            vc_ref = torch.zeros_like(kc_ref)
            kc_tri = torch.zeros_like(kc_ref)
            vc_tri = torch.zeros_like(kc_ref)

            q_ref = fused_rope_and_kv_write_ref(q, k, v, cos, sin, kc_ref, vc_ref, perm)
            q_tri = fused_rope_and_kv_write(
                q, k, v, cos, sin, kc_tri, vc_tri, perm, use_triton=True
            )

            q_diff = (q_ref - q_tri).abs().max().item()
            k_diff = (kc_ref - kc_tri).abs().max().item()
            v_diff = (vc_ref - vc_tri).abs().max().item()
            max_diff = max(q_diff, k_diff, v_diff)
            ok = (
                torch.allclose(q_tri, q_ref, rtol=rtol, atol=atol)
                and torch.allclose(kc_tri, kc_ref, rtol=rtol, atol=atol)
                and torch.allclose(vc_tri, vc_ref, rtol=rtol, atol=atol)
            )
            checks.append(
                TritonCheckResult(
                    name=f"fused_rope_kv[{dtype}, T={num_tokens}]",
                    max_diff=max_diff,
                    passed=ok,
                )
            )
            if not ok:
                raise AssertionError(
                    f"fused_rope_kv parity failed ({dtype}, T={num_tokens}): "
                    f"q={q_diff}, k={k_diff}, v={v_diff}"
                )

    # 2. Verify paged_decode_attention for Qwen2.5-3B (16/2) and Qwen3-4B (32/8) GQA shapes
    shapes = [("qwen2.5-3b", 16, 2, 128), ("qwen3-4b", 32, 8, 128)]
    for label, h_q, h_kv, head_dim in shapes:
        for dtype, rtol, atol in [
            (torch.float32, 1e-5, 1e-5),
            (torch.bfloat16, 1.6e-2, 2e-2),
        ]:
            for bsz in [1, 8, 32]:
                for ctx_len in [64, 512, 2048]:
                    blocks_per_seq = math.ceil(ctx_len / block_size)
                    num_blocks = bsz * blocks_per_seq + 16
                    torch.manual_seed(100 + bsz + ctx_len)
                    q = torch.randn((bsz, h_q, head_dim), dtype=dtype, device=device)
                    kc = torch.randn(
                        (num_blocks, h_kv, block_size, head_dim), dtype=dtype, device=device
                    )
                    vc = torch.randn_like(kc)
                    perm = torch.randperm(num_blocks, device=device)[: bsz * blocks_per_seq]
                    bt = perm.view(bsz, blocks_per_seq).to(torch.int32)
                    ctxs = torch.full((bsz,), ctx_len, dtype=torch.int32, device=device)
                    scale = 1.0 / math.sqrt(head_dim)

                    out_ref = paged_decode_attention_ref(q, kc, vc, bt, ctxs, scale=scale)
                    out_tri = paged_decode_attention(
                        q, kc, vc, bt, ctxs, scale=scale, use_triton=True
                    )
                    max_diff = (out_ref - out_tri).abs().max().item()
                    ok = torch.allclose(out_tri, out_ref, rtol=rtol, atol=atol)
                    checks.append(
                        TritonCheckResult(
                            name=f"paged_attn[{label}, {dtype}, B={bsz}, ctx={ctx_len}]",
                            max_diff=max_diff,
                            passed=ok,
                        )
                    )
                    if not ok:
                        raise AssertionError(
                            f"paged_attn parity failed ({label}, {dtype}, B={bsz}, ctx={ctx_len}): "
                            f"max_diff={max_diff}"
                        )

    # 3. Microbenchmark paged_decode_attention Triton vs PyTorch ref at B=16, ctx=1024
    bsz, ctx_len = 16, 1024
    h_q, h_kv, head_dim = 16, 2, 128
    blocks_per_seq = math.ceil(ctx_len / block_size)
    num_blocks = bsz * blocks_per_seq + 8
    q = torch.randn((bsz, h_q, head_dim), dtype=torch.bfloat16, device=device)
    kc = torch.randn((num_blocks, h_kv, block_size, head_dim), dtype=torch.bfloat16, device=device)
    vc = torch.randn_like(kc)
    bt = (
        torch.randperm(num_blocks, device=device)[: bsz * blocks_per_seq]
        .view(bsz, blocks_per_seq)
        .to(torch.int32)
    )
    ctxs = torch.full((bsz,), ctx_len, dtype=torch.int32, device=device)
    scale = 1.0 / math.sqrt(head_dim)

    def _bench_fn(use_triton: bool) -> float:
        for _ in range(10):
            _ = paged_decode_attention(q, kc, vc, bt, ctxs, scale=scale, use_triton=use_triton)
        _sync(device)
        times_ms: list[float] = []
        for _ in range(50):
            _sync(device)
            t0 = time.perf_counter()
            _ = paged_decode_attention(q, kc, vc, bt, ctxs, scale=scale, use_triton=use_triton)
            _sync(device)
            times_ms.append((time.perf_counter() - t0) * 1e3)
        return sorted(times_ms)[len(times_ms) // 2]

    triton_ms = _bench_fn(use_triton=True)
    ref_ms = _bench_fn(use_triton=False)

    return {
        "skipped": False,
        "num_checks": len(checks),
        "all_passed": all(c.passed for c in checks),
        "max_diff_f32": max(c.max_diff for c in checks if "float32" in c.name),
        "max_diff_bf16": max(c.max_diff for c in checks if "bfloat16" in c.name),
        "microbench_b16_ctx1024": {
            "triton_ms": triton_ms,
            "pytorch_ref_ms": ref_ms,
            "speedup": ref_ms / max(triton_ms, 1e-9),
        },
    }


def _run_serving_policy(
    engine: ContinuousEngine | PagedEngine,
    workload: list[WorkloadItem],
    ttft_slo_ms: float,
    tpot_slo_ms: float,
) -> dict:
    # Warmup
    warm_seq = engine.add_request(
        workload[0].prompt_ids[:16], SamplingParams(max_new_tokens=2, temperature=0.0)
    )
    engine.run_to_completion()
    engine.scheduler.finished.remove(warm_seq)
    engine.step_history.clear()
    if isinstance(engine, PagedEngine):
        engine.block_manager.prefix_cache_hits_tokens = 0
        engine.block_manager.prefix_cache_queries_tokens = 0
        engine.block_manager.evictions = 0

    pending = list(workload)
    submitted: list[Sequence] = []
    t_start = time.perf_counter()

    while pending or engine.has_unfinished_requests():
        now = time.perf_counter() - t_start
        while pending and pending[0].arrival_offset_s <= now:
            w = pending.pop(0)
            seq = engine.add_request(
                w.prompt_ids,
                SamplingParams(max_new_tokens=w.max_new_tokens, temperature=0.0),
                arrival_time_s=t_start + w.arrival_offset_s,
            )
            submitted.append(seq)

        if engine.has_unfinished_requests():
            engine.step()
        elif pending:
            sleep_s = pending[0].arrival_offset_s - (time.perf_counter() - t_start)
            if sleep_s > 0:
                time.sleep(sleep_s)

    wall_s = time.perf_counter() - t_start
    ttfts_ms = [s.ttft_s * 1e3 for s in submitted if s.ttft_s is not None]
    tpots_ms = [s.tpot_s * 1e3 for s in submitted if s.tpot_s is not None]
    itls_ms = [dt * 1e3 for s in submitted for dt in s.inter_token_latencies_s]
    total_out_tokens = sum(len(s.output_ids) for s in submitted)
    total_in_tokens = sum(s.prompt_len for s in submitted)

    slo_met = sum(
        1
        for s in submitted
        if (s.ttft_s is not None and s.ttft_s * 1e3 <= ttft_slo_ms)
        and (s.tpot_s is None or s.tpot_s * 1e3 <= tpot_slo_ms)
    )

    prefix_hit_pct = 0.0
    preemptions = sum(s.num_preemptions for s in submitted)
    if isinstance(engine, PagedEngine):
        prefix_hit_pct = 100.0 * engine.block_manager.prefix_cache_hit_rate

    return {
        "wall_time_s": wall_s,
        "output_tok_s": total_out_tokens / wall_s,
        "total_tok_s": (total_in_tokens + total_out_tokens) / wall_s,
        "ttft_p50_ms": _percentile(ttfts_ms, 50),
        "ttft_p99_ms": _percentile(ttfts_ms, 99),
        "tpot_p50_ms": _percentile(tpots_ms, 50),
        "itl_p99_ms": _percentile(itls_ms, 99),
        "kv_mb": engine.kv_cache.memory_bytes() / 1e6,
        "prefix_hit_pct": prefix_hit_pct,
        "preemptions": preemptions,
        "steps": len(engine.step_history),
        "slo_goodput_pct": 100.0 * slo_met / max(len(submitted), 1),
        "sample_outputs": [s.output_ids for s in submitted[:2]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Milestone 3 benchmark: Triton verification + M2 Slot vs M3 Paged/Radix."
    )
    parser.add_argument("--model", default=None, help="HF model ID/dir; omit to use tiny CPU model")
    parser.add_argument("--num-requests", type=int, default=16)
    parser.add_argument("--arrival-rate", type=float, default=20.0)
    parser.add_argument("--prefix-len", type=int, default=256)
    parser.add_argument("--output-len", type=int, default=48)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--chunk-budget", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--num-blocks", type=int, default=256)
    parser.add_argument("--max-model-len", type=int, default=512)
    parser.add_argument("--ttft-slo-ms", type=float, default=500.0)
    parser.add_argument("--tpot-slo-ms", type=float, default=50.0)
    parser.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    triton_res = verify_triton_kernels(device)
    if not triton_res.get("skipped", True):
        mb = triton_res["microbench_b16_ctx1024"]
        print(
            f"Triton parity: {triton_res['num_checks']} checks passed "
            f"(max_diff f32={triton_res['max_diff_f32']:.2e}, "
            f"bf16={triton_res['max_diff_bf16']:.2e})"
        )
        print(
            f"Paged decode attn microbench (B=16, ctx=1024, bf16): "
            f"Triton={mb['triton_ms']:.3f} ms vs PyTorch ref={mb['pytorch_ref_ms']:.3f} ms "
            f"({mb['speedup']:.2f}x)\n"
        )
    else:
        print(f"Triton checks skipped ({triton_res['reason']}); running PyTorch CPU fallback.\n")

    if args.model is None:
        torch.manual_seed(0)
        cfg = ModelConfig.tiny(qwen3=False)
        cfg = ModelConfig(**{**cfg.__dict__, "eos_token_id": None})
        model = QwenForCausalLM(cfg).to(device=device, dtype=torch.float32).eval()
        label = "tiny-2L-cpu"
    else:
        dtype = getattr(torch, args.dtype)
        model = QwenForCausalLM.from_pretrained(args.model, dtype=dtype, device=device)
        label = args.model

    workload = generate_shared_prefix_workload(
        num_requests=args.num_requests,
        arrival_rate_rps=args.arrival_rate,
        vocab_size=model.config.vocab_size,
        prefix_len=args.prefix_len,
        output_len=args.output_len,
    )

    m2_engine = ContinuousEngine(
        model,
        scheduler_config=SchedulerConfig(
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.chunk_budget,
            max_model_len=args.max_model_len,
            enable_chunked_prefill=True,
        ),
    )
    m3_no_prefix = PagedEngine(
        model,
        scheduler_config=PagedSchedulerConfig(
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.chunk_budget,
            max_model_len=args.max_model_len,
            block_size=args.block_size,
            num_blocks=args.num_blocks,
            enable_chunked_prefill=True,
            enable_prefix_caching=False,
            use_triton=True,
        ),
    )
    m3_radix = PagedEngine(
        model,
        scheduler_config=PagedSchedulerConfig(
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.chunk_budget,
            max_model_len=args.max_model_len,
            block_size=args.block_size,
            num_blocks=args.num_blocks,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,
            use_triton=True,
        ),
    )

    engines: list[tuple[str, ContinuousEngine | PagedEngine]] = [
        ("M2 Slot + Chunked", m2_engine),
        ("M3 Paged + Triton", m3_no_prefix),
        ("M3 Paged + Radix", m3_radix),
    ]

    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(
        f"Model: {label} | Device: {dev_name} | Requests: {args.num_requests} "
        f"(shared prefix={args.prefix_len} tok) @ {args.arrival_rate:.1f} req/s\n"
    )
    header = (
        f"{'Policy':<20} | {'Out tok/s':>9} | {'TTFT p50':>8} | {'TTFT p99':>8} | "
        f"{'TPOT p50':>8} | {'ITL p99':>8} | {'Hit%':>5} | {'KV MB':>6}"
    )
    print(header)
    print("-" * len(header))

    results: dict[str, dict] = {}
    for name, eng in engines:
        res = _run_serving_policy(eng, workload, args.ttft_slo_ms, args.tpot_slo_ms)
        results[name] = res
        print(
            f"{name:<20} | {res['output_tok_s']:>9.1f} | "
            f"{res['ttft_p50_ms']:>7.1f}m | {res['ttft_p99_ms']:>7.1f}m | "
            f"{res['tpot_p50_ms']:>7.1f}m | {res['itl_p99_ms']:>7.1f}m | "
            f"{res['prefix_hit_pct']:>4.1f}% | {res['kv_mb']:>6.1f}"
        )

    out_m2 = results["M2 Slot + Chunked"]["sample_outputs"]
    out_m3 = results["M3 Paged + Triton"]["sample_outputs"]
    out_radix = results["M3 Paged + Radix"]["sample_outputs"]
    parity_m2_m3 = out_m2 == out_m3
    parity_prefix = out_m3 == out_radix
    print(
        f"\nGreedy sample parity: M2==M3={parity_m2_m3} | M3(no-prefix)==M3(radix)={parity_prefix}"
    )

    payload = {
        "model": label,
        "device": dev_name,
        "triton": triton_res,
        "parity_m2_m3": parity_m2_m3,
        "parity_prefix_on_off": parity_prefix,
        "policies": {
            k: {pk: pv for pk, pv in v.items() if pk != "sample_outputs"}
            for k, v in results.items()
        },
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
