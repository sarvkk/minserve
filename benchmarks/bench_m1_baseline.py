from __future__ import annotations

import argparse
import inspect
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from minserve.engine import MinimalEngine
from minserve.roofline import HARDWARE_SPECS, decode_step_analysis, prefill_analysis
from minserve.sampler import SamplingParams


def _detect_gpu_spec_key() -> str | None:
    if not torch.cuda.is_available():
        return None
    name = torch.cuda.get_device_name(0).upper()
    if "H100" in name:
        return "H100-PCIe" if "PCIE" in name else "H100-80GB"
    if "A100" in name:
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        return "A100-80GB" if vram_gb > 60 else "A100-40GB"
    if "L4" in name:
        return "L4"
    if "T4" in name:
        return "T4"
    return None


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _load_hf_model(model_id: str, dtype: torch.dtype) -> AutoModelForCausalLM:
    sig = inspect.signature(AutoModelForCausalLM.from_pretrained)
    dtype_kw = "dtype" if "dtype" in sig.parameters else "torch_dtype"
    return AutoModelForCausalLM.from_pretrained(model_id, **{dtype_kw: dtype})


@torch.inference_mode()
def benchmark_hf(
    model_id: str,
    prompt_ids: list[int],
    max_new_tokens: int,
    eos_token_id: int | None,
    dtype: torch.dtype,
    device: torch.device,
    runs: int,
) -> dict:
    hf_model = _load_hf_model(model_id, dtype=dtype).to(device).eval()
    input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    gen_kwargs: dict = {
        "do_sample": False,
        "use_cache": True,
        "temperature": None,
        "top_p": None,
        "top_k": None,
    }
    if eos_token_id is not None:
        gen_kwargs["eos_token_id"] = eos_token_id
        gen_kwargs["pad_token_id"] = eos_token_id

    # Warmup
    _ = hf_model.generate(input_tensor, max_new_tokens=8, **gen_kwargs)
    _sync(device)

    total_times: list[float] = []
    out_ids: list[int] = []
    for _ in range(runs):
        _sync(device)
        t0 = time.perf_counter()
        full_out = hf_model.generate(input_tensor, max_new_tokens=max_new_tokens, **gen_kwargs)
        _sync(device)
        total_times.append(time.perf_counter() - t0)
        out_ids = full_out[0, len(prompt_ids) :].tolist()

    # Measure prefill-only latency separately to isolate decode tok/s
    _sync(device)
    t0 = time.perf_counter()
    _ = hf_model(input_ids=input_tensor, use_cache=True)
    _sync(device)
    prefill_s = time.perf_counter() - t0

    median_total_s = sorted(total_times)[len(total_times) // 2]
    decode_steps = max(len(out_ids) - 1, 1)
    decode_s = max(median_total_s - prefill_s, 1e-6)

    del hf_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "output_ids": out_ids,
        "completion_tokens": len(out_ids),
        "prefill_time_s": prefill_s,
        "total_time_s": median_total_s,
        "decode_tok_s": decode_steps / decode_s,
        "end_to_end_tok_s": len(out_ids) / median_total_s,
    }


def benchmark_minserve(
    model_id: str,
    prompt_ids: list[int],
    max_new_tokens: int,
    dtype: torch.dtype,
    device: torch.device,
    runs: int,
) -> dict:
    engine = MinimalEngine.from_pretrained(model_id, dtype=dtype, device=device)
    params = SamplingParams(max_new_tokens=max_new_tokens, temperature=0.0)

    # Warmup
    _ = engine.generate_ids(prompt_ids, SamplingParams(max_new_tokens=8, temperature=0.0))

    outputs = [engine.generate_ids(prompt_ids, params) for _ in range(runs)]
    outputs_sorted = sorted(outputs, key=lambda o: o.metrics.decode_time_s)
    med = outputs_sorted[len(outputs_sorted) // 2]

    res = {
        "output_ids": med.output_ids,
        "completion_tokens": med.metrics.completion_tokens,
        "prefill_time_s": med.metrics.prefill_time_s,
        "decode_time_s": med.metrics.decode_time_s,
        "ttft_ms": med.metrics.ttft_s * 1e3,
        "tpot_ms": med.metrics.tpot_s * 1e3,
        "prefill_tok_s": med.metrics.prefill_tok_s,
        "decode_tok_s": med.metrics.decode_tok_s,
        "config": engine.model.config,
    }
    del engine
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Milestone 1 real-weight parity + decode roofline benchmark."
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-3B-Instruct",
        help="HuggingFace repo ID or local model directory.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["float32", "float16", "bfloat16"],
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    if device.type == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        print("GPU does not support bf16 natively; falling back to float16.")
        dtype = torch.float16

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompt = (
        "Explain how PagedAttention eliminates external KV-cache fragmentation in LLM serving, "
        "in three concise technical bullet points."
    )
    prompt_ids = tokenizer.encode(prompt)
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Model:   {args.model}")
    print(f"Device:  {dev_name} ({dtype})")
    print(f"Prompt:  {len(prompt_ids)} tokens | Generating up to {args.max_new_tokens} tokens\n")

    minserve_res = benchmark_minserve(
        args.model, prompt_ids, args.max_new_tokens, dtype, device, args.runs
    )
    cfg = minserve_res.pop("config")

    hf_res = benchmark_hf(
        args.model,
        prompt_ids,
        args.max_new_tokens,
        cfg.eos_token_id,
        dtype,
        device,
        args.runs,
    )

    exact_match = minserve_res["output_ids"] == hf_res["output_ids"]
    first_diff = next(
        (
            i
            for i, (a, b) in enumerate(
                zip(minserve_res["output_ids"], hf_res["output_ids"], strict=False)
            )
            if a != b
        ),
        None,
    )

    status = "EXACT MATCH" if exact_match else f"DIFF at step {first_diff}"
    print(f"Greedy token parity vs HF: {status}")
    print(
        f"  minserve: TTFT={minserve_res['ttft_ms']:.1f} ms | "
        f"TPOT={minserve_res['tpot_ms']:.2f} ms | "
        f"decode={minserve_res['decode_tok_s']:.2f} tok/s "
        f"({minserve_res['completion_tokens']} tokens)"
    )
    print(
        f"  HF gen:   prefill={hf_res['prefill_time_s'] * 1e3:.1f} ms | "
        f"decode={hf_res['decode_tok_s']:.2f} tok/s | "
        f"e2e={hf_res['end_to_end_tok_s']:.2f} tok/s "
        f"({hf_res['completion_tokens']} tokens)"
    )

    gpu_key = _detect_gpu_spec_key()
    roofline_summary = None
    if gpu_key is not None:
        hw = HARDWARE_SPECS[gpu_key]
        ctx = len(prompt_ids) + minserve_res["completion_tokens"] // 2
        elem_bytes = float(torch.empty((), dtype=dtype).element_size())
        dec_roof = decode_step_analysis(
            cfg,
            hw,
            batch_size=1,
            context_len=ctx,
            weight_dtype_bytes=elem_bytes,
            kv_dtype_bytes=elem_bytes,
        )
        pre_roof = prefill_analysis(
            cfg,
            hw,
            batch_size=1,
            prompt_len=len(prompt_ids),
            weight_dtype_bytes=elem_bytes,
            kv_dtype_bytes=elem_bytes,
        )
        pct_minserve = 100.0 * minserve_res["decode_tok_s"] / dec_roof.per_user_tok_per_s
        pct_hf = 100.0 * hf_res["decode_tok_s"] / dec_roof.per_user_tok_per_s
        print(
            f"\nRoofline ({hw.name}, ctx={ctx}): "
            f"decode ceiling={dec_roof.per_user_tok_per_s:.2f} tok/s "
            f"({dec_roof.step_time_ms:.2f} ms/tok)"
        )
        print(f"  minserve efficiency: {pct_minserve:.1f}% of HBM ceiling")
        print(f"  HF gen efficiency:   {pct_hf:.1f}% of HBM ceiling")
        print(
            f"  Prefill ceiling (S={len(prompt_ids)}): "
            f"{pre_roof.step_time_ms:.2f} ms ({pre_roof.regime})"
        )
        roofline_summary = {
            "gpu": hw.name,
            "context_len": ctx,
            "decode_ceiling_tok_s": dec_roof.per_user_tok_per_s,
            "minserve_hbm_pct": pct_minserve,
            "hf_hbm_pct": pct_hf,
        }

    sample_text = tokenizer.decode(minserve_res["output_ids"], skip_special_tokens=True)
    print(f"\nSample output (first 300 chars):\n{sample_text[:300]}")

    payload = {
        "model": args.model,
        "device": dev_name,
        "dtype": str(dtype),
        "prompt_tokens": len(prompt_ids),
        "exact_greedy_parity": exact_match,
        "first_diff_step": first_diff,
        "minserve": {k: v for k, v in minserve_res.items() if k != "output_ids"},
        "hf": {k: v for k, v in hf_res.items() if k != "output_ids"},
        "roofline": roofline_summary,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved results to {args.output}")


if __name__ == "__main__":
    main()
