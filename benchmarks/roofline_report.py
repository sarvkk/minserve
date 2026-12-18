from __future__ import annotations

import argparse

from minserve.config import PRESET_CONFIGS, ModelConfig
from minserve.roofline import (
    HARDWARE_SPECS,
    crossover_batch_size,
    decode_step_analysis,
    kv_bytes_per_token,
    parameter_counts,
    prefill_analysis,
    weight_bytes,
)


def _format_report(
    model_name: str,
    cfg: ModelConfig,
    gpu_key: str,
    context_len: int,
    weight_bytes_per_param: float,
    kv_bytes_per_elem: float,
    batches: list[int],
    measured_tok_s: float | None,
) -> str:
    hw = HARDWARE_SPECS[gpu_key]
    params = parameter_counts(cfg)
    w_gb = weight_bytes(cfg, weight_bytes_per_param) / 1e9
    kv_kb_tok = kv_bytes_per_token(cfg, kv_bytes_per_elem) / 1024.0
    crossover = crossover_batch_size(
        cfg,
        hw,
        context_len=context_len,
        weight_dtype_bytes=weight_bytes_per_param,
        kv_dtype_bytes=kv_bytes_per_elem,
    )
    prefill_b1 = prefill_analysis(
        cfg,
        hw,
        batch_size=1,
        prompt_len=context_len,
        weight_dtype_bytes=weight_bytes_per_param,
        kv_dtype_bytes=kv_bytes_per_elem,
    )

    header = (
        f"{'Batch':>5} | {'AI (F/B)':>8} | {'Regime':<13} | {'TPOT (ms)':>9} | "
        f"{'User tok/s':>10} | {'Total tok/s':>11} | {'VRAM (GB)':>9} | {'Fits':>4}"
    )
    lines = [
        f"Model: {model_name} ({params.total_resident / 1e9:.2f}B params, {w_gb:.2f} GB weights)",
        (
            f"KV cache: {kv_kb_tok:.1f} KiB/token "
            f"({cfg.num_hidden_layers}L x {cfg.num_key_value_heads} KV heads x "
            f"{cfg.resolved_head_dim}D)"
        ),
        (
            f"GPU: {hw.name} | {hw.peak_tflops_fp16:.0f} TFLOP/s | "
            f"{hw.hbm_bw_gb_s:.0f} GB/s HBM | {hw.vram_gb:.0f} GB VRAM | "
            f"Ridge: {hw.ridge_point:.1f} FLOPs/B"
        ),
        (
            f"Prefill (B=1, S={context_len}): {prefill_b1.step_time_ms:.1f} ms | "
            f"{prefill_b1.total_tok_per_s:,.0f} tok/s | "
            f"AI={prefill_b1.arithmetic_intensity:.1f} ({prefill_b1.regime})"
        ),
        f"Decode compute-bound crossover @ ctx={context_len}: "
        + (f"B={crossover}" if crossover is not None else "OOM before compute-bound"),
        "",
        f"Decode roofline @ context_len={context_len}:",
        header,
        "-" * 88,
    ]

    for b in batches:
        pt = decode_step_analysis(
            cfg,
            hw,
            batch_size=b,
            context_len=context_len,
            weight_dtype_bytes=weight_bytes_per_param,
            kv_dtype_bytes=kv_bytes_per_elem,
        )
        lines.append(
            f"{b:>5} | {pt.arithmetic_intensity:>8.1f} | {pt.regime:<13} | "
            f"{pt.step_time_ms:>9.2f} | {pt.per_user_tok_per_s:>10.1f} | "
            f"{pt.total_tok_per_s:>11.1f} | {pt.resident_vram_gb:>9.2f} | "
            f"{'yes' if pt.fits_vram else 'NO':>4}"
        )

    if measured_tok_s is not None:
        b1 = decode_step_analysis(
            cfg,
            hw,
            batch_size=1,
            context_len=context_len,
            weight_dtype_bytes=weight_bytes_per_param,
            kv_dtype_bytes=kv_bytes_per_elem,
        )
        pct = 100.0 * measured_tok_s / b1.per_user_tok_per_s
        lines.extend(
            [
                "",
                (
                    f"Measured B=1 decode: {measured_tok_s:.2f} tok/s vs roofline "
                    f"{b1.per_user_tok_per_s:.2f} tok/s ({pct:.1f}% of HBM ceiling)"
                ),
            ]
        )

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analytical LLM inference roofline calculator.")
    parser.add_argument(
        "--model",
        default="qwen2.5-3b",
        choices=sorted(PRESET_CONFIGS.keys()),
        help="Preset model architecture.",
    )
    parser.add_argument(
        "--gpu",
        default="L4",
        choices=sorted(HARDWARE_SPECS.keys()),
        help="Target GPU spec.",
    )
    parser.add_argument("--context-len", type=int, default=2048, help="Context length in tokens.")
    parser.add_argument(
        "--weight-bytes",
        type=float,
        default=2.0,
        help="Bytes per weight parameter (2.0=FP16/BF16, 1.0=FP8/INT8, 0.5=INT4).",
    )
    parser.add_argument(
        "--kv-bytes",
        type=float,
        default=2.0,
        help="Bytes per KV cache element (2.0=FP16/BF16, 1.0=FP8/INT8).",
    )
    parser.add_argument(
        "--measured-tok-s",
        type=float,
        default=None,
        help="Optional measured B=1 decode tok/s to compare against HBM roofline.",
    )
    args = parser.parse_args()

    print(
        _format_report(
            model_name=args.model,
            cfg=PRESET_CONFIGS[args.model],
            gpu_key=args.gpu,
            context_len=args.context_len,
            weight_bytes_per_param=args.weight_bytes,
            kv_bytes_per_elem=args.kv_bytes,
            batches=[1, 2, 4, 8, 16, 32, 64, 128],
            measured_tok_s=args.measured_tok_s,
        )
    )


if __name__ == "__main__":
    main()
