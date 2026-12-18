from __future__ import annotations

from minserve.config import PRESET_CONFIGS
from minserve.roofline import (
    HARDWARE_SPECS,
    crossover_batch_size,
    decode_step_analysis,
    kv_bytes_per_token,
    parameter_counts,
    prefill_analysis,
)


def test_qwen25_3b_parameter_and_kv_math() -> None:
    cfg = PRESET_CONFIGS["qwen2.5-3b"]
    params = parameter_counts(cfg)
    # Qwen2.5-3B has ~3.09B resident parameters
    assert 3.0e9 < params.total_resident < 3.2e9
    # 2 (K+V) * 36 layers * 2 KV heads * 128 head_dim * 2 bytes = 36,864 bytes/token (36 KiB)
    assert kv_bytes_per_token(cfg, kv_dtype_bytes=2.0) == 36_864.0


def test_decode_memory_bound_at_b1_and_prefill_compute_bound() -> None:
    cfg = PRESET_CONFIGS["qwen2.5-3b"]
    l4 = HARDWARE_SPECS["L4"]

    decode_b1 = decode_step_analysis(cfg, l4, batch_size=1, context_len=2048)
    assert decode_b1.regime == "memory-bound"
    assert decode_b1.fits_vram
    # ~6.2 GB weights + ~75 MB KV at 300 GB/s -> ~48 tok/s theoretical ceiling
    assert 40.0 < decode_b1.per_user_tok_per_s < 55.0

    prefill_b1 = prefill_analysis(cfg, l4, batch_size=1, prompt_len=2048)
    assert prefill_b1.regime == "compute-bound"


def test_weight_quantization_speeds_up_memory_bound_decode() -> None:
    cfg = PRESET_CONFIGS["qwen2.5-3b"]
    l4 = HARDWARE_SPECS["L4"]

    fp16 = decode_step_analysis(cfg, l4, batch_size=1, context_len=512, weight_dtype_bytes=2.0)
    int4 = decode_step_analysis(cfg, l4, batch_size=1, context_len=512, weight_dtype_bytes=0.5)
    assert int4.per_user_tok_per_s > 3.5 * fp16.per_user_tok_per_s


def test_crossover_batch_size_scales_with_context_on_a100() -> None:
    cfg = PRESET_CONFIGS["qwen2.5-3b"]
    a100 = HARDWARE_SPECS["A100-80GB"]

    # At short context, KV reads are small so crossover sits near the GPU ridge point (~153)
    b_short = crossover_batch_size(cfg, a100, context_len=128)
    assert b_short is not None
    assert 150 < b_short < 250

    # Longer context increases per-sequence KV reads, pushing compute-bound crossover much higher
    b_medium = crossover_batch_size(cfg, a100, context_len=1024)
    assert b_medium is not None
    assert b_medium > b_short

    # At ctx=2048, FP16 KV bandwidth caps asymptotic AI below A100's ridge point -> always mem-bound
    assert crossover_batch_size(cfg, a100, context_len=2048) is None
