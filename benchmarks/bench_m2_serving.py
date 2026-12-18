from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from minserve.config import ModelConfig
from minserve.engine import ContinuousEngine
from minserve.model import QwenForCausalLM
from minserve.sampler import SamplingParams
from minserve.scheduler import SchedulerConfig
from minserve.sequence import Sequence


@dataclass(frozen=True)
class WorkloadItem:
    arrival_offset_s: float
    prompt_ids: list[int]
    max_new_tokens: int


def generate_poisson_workload(
    num_requests: int,
    arrival_rate_rps: float,
    vocab_size: int,
    short_prompt_range: tuple[int, int] = (24, 48),
    long_prompt_range: tuple[int, int] = (192, 320),
    long_prompt_prob: float = 0.25,
    output_len_range: tuple[int, int] = (24, 48),
    seed: int = 42,
) -> list[WorkloadItem]:
    """Generate bimodal prompt workload with Poisson arrivals to stress TTFT & TPOT."""
    rng = random.Random(seed)
    items: list[WorkloadItem] = []
    t = 0.0
    for i in range(num_requests):
        if i > 0 and arrival_rate_rps > 0:
            t += rng.expovariate(arrival_rate_rps)
        is_long = rng.random() < long_prompt_prob
        lo, hi = long_prompt_range if is_long else short_prompt_range
        p_len = rng.randint(lo, hi)
        # Avoid low token IDs (0..10) that often map to special/EOS tokens
        prompt_ids = [rng.randint(16, vocab_size - 1) for _ in range(p_len)]
        max_new = rng.randint(*output_len_range)
        items.append(
            WorkloadItem(arrival_offset_s=t, prompt_ids=prompt_ids, max_new_tokens=max_new)
        )
    return items


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil((p / 100.0) * len(s)) - 1))
    return s[idx]


def run_policy(
    model: QwenForCausalLM,
    workload: list[WorkloadItem],
    sched_cfg: SchedulerConfig,
    ttft_slo_ms: float,
    tpot_slo_ms: float,
) -> dict:
    engine = ContinuousEngine(model=model, scheduler_config=sched_cfg)
    # Warmup step so kernels/allocators are hot before timing
    warm_seq = engine.add_request(
        workload[0].prompt_ids[:16], SamplingParams(max_new_tokens=2, temperature=0.0)
    )
    engine.run_to_completion()
    engine.scheduler.finished.remove(warm_seq)
    engine.step_history.clear()

    pending = list(workload)
    submitted: list[Sequence] = []
    t_start = time.perf_counter()

    while pending or engine.has_unfinished_requests():
        now = time.perf_counter() - t_start
        while pending and pending[0].arrival_offset_s <= now:
            w = pending.pop(0)
            # Ignore EOS so every request generates its exact budgeted output tokens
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
    max_step_tokens = max((st.total_tokens for st in engine.step_history), default=0)

    slo_met = sum(
        1
        for s in submitted
        if (s.ttft_s is not None and s.ttft_s * 1e3 <= ttft_slo_ms)
        and (s.tpot_s is None or s.tpot_s * 1e3 <= tpot_slo_ms)
    )

    return {
        "wall_time_s": wall_s,
        "output_tok_s": total_out_tokens / wall_s,
        "total_tok_s": (total_in_tokens + total_out_tokens) / wall_s,
        "ttft_p50_ms": _percentile(ttfts_ms, 50),
        "ttft_p99_ms": _percentile(ttfts_ms, 99),
        "tpot_p50_ms": _percentile(tpots_ms, 50),
        "itl_p99_ms": _percentile(itls_ms, 99),
        "max_step_tokens": max_step_tokens,
        "steps": len(engine.step_history),
        "slo_goodput_pct": 100.0 * slo_met / max(len(submitted), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Milestone 2 serving benchmark: sequential vs continuous vs chunked prefill."
    )
    parser.add_argument("--model", default=None, help="HF model ID/dir; omit to use tiny CPU model")
    parser.add_argument("--num-requests", type=int, default=16)
    parser.add_argument("--arrival-rate", type=float, default=20.0, help="Poisson req/s")
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--chunk-budget", type=int, default=64)
    parser.add_argument("--max-model-len", type=int, default=512)
    parser.add_argument("--ttft-slo-ms", type=float, default=500.0)
    parser.add_argument("--tpot-slo-ms", type=float, default=50.0)
    parser.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    if args.model is None:
        torch.manual_seed(0)
        cfg = ModelConfig.tiny(qwen3=False)
        # Disable eos stopping during synthetic random-weight benchmark
        cfg = ModelConfig(**{**cfg.__dict__, "eos_token_id": None})
        model = QwenForCausalLM(cfg).to(device=device, dtype=torch.float32).eval()
        label = "tiny-2L-cpu"
    else:
        dtype = getattr(torch, args.dtype)
        model = QwenForCausalLM.from_pretrained(args.model, dtype=dtype, device=device)
        label = args.model

    workload = generate_poisson_workload(
        num_requests=args.num_requests,
        arrival_rate_rps=args.arrival_rate,
        vocab_size=model.config.vocab_size,
    )

    policies: list[tuple[str, SchedulerConfig]] = [
        (
            "sequential (B=1)",
            SchedulerConfig(
                max_num_seqs=1,
                max_num_batched_tokens=args.max_model_len,
                max_model_len=args.max_model_len,
                enable_chunked_prefill=False,
            ),
        ),
        (
            f"continuous (B={args.max_num_seqs})",
            SchedulerConfig(
                max_num_seqs=args.max_num_seqs,
                max_num_batched_tokens=args.chunk_budget,
                max_model_len=args.max_model_len,
                enable_chunked_prefill=False,
            ),
        ),
        (
            f"chunked (B={args.max_num_seqs}, T={args.chunk_budget})",
            SchedulerConfig(
                max_num_seqs=args.max_num_seqs,
                max_num_batched_tokens=args.chunk_budget,
                max_model_len=args.max_model_len,
                enable_chunked_prefill=True,
            ),
        ),
    ]

    print(
        f"Model: {label} | Device: {device} | Requests: {args.num_requests} "
        f"@ {args.arrival_rate:.1f} req/s\n"
    )
    header = (
        f"{'Policy':<24} | {'Out tok/s':>9} | {'TTFT p50':>8} | {'TTFT p99':>8} | "
        f"{'TPOT p50':>8} | {'ITL p99':>8} | {'MaxTok':>6} | {'SLO%':>5}"
    )
    print(header)
    print("-" * len(header))

    results: dict[str, dict] = {}
    for name, cfg in policies:
        res = run_policy(model, workload, cfg, args.ttft_slo_ms, args.tpot_slo_ms)
        results[name] = res
        print(
            f"{name:<24} | {res['output_tok_s']:>9.1f} | "
            f"{res['ttft_p50_ms']:>7.1f}m | {res['ttft_p99_ms']:>7.1f}m | "
            f"{res['tpot_p50_ms']:>7.1f}m | {res['itl_p99_ms']:>7.1f}m | "
            f"{res['max_step_tokens']:>6d} | {res['slo_goodput_pct']:>4.0f}%"
        )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved results to {args.output}")


if __name__ == "__main__":
    main()
