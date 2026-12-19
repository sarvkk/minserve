from __future__ import annotations

from dataclasses import dataclass

from minserve.config import ModelConfig


@dataclass(frozen=True)
class HardwareSpec:
    """Dense FP16/BF16 Tensor Core peak compute and HBM bandwidth (no 2:4 sparsity)."""

    name: str
    peak_tflops_fp16: float
    hbm_bw_gb_s: float
    vram_gb: float

    @property
    def peak_flops(self) -> float:
        return self.peak_tflops_fp16 * 1e12

    @property
    def hbm_bw_bytes_s(self) -> float:
        return self.hbm_bw_gb_s * 1e9

    @property
    def ridge_point(self) -> float:
        """FLOPs/byte threshold separating memory-bound from compute-bound execution."""
        return self.peak_flops / self.hbm_bw_bytes_s


HARDWARE_SPECS: dict[str, HardwareSpec] = {
    "T4": HardwareSpec(name="NVIDIA T4", peak_tflops_fp16=65.0, hbm_bw_gb_s=300.0, vram_gb=16.0),
    "L4": HardwareSpec(name="NVIDIA L4", peak_tflops_fp16=121.0, hbm_bw_gb_s=300.0, vram_gb=24.0),
    "A100-40GB": HardwareSpec(
        name="NVIDIA A100 40GB", peak_tflops_fp16=312.0, hbm_bw_gb_s=1555.0, vram_gb=40.0
    ),
    "A100-80GB": HardwareSpec(
        name="NVIDIA A100 80GB", peak_tflops_fp16=312.0, hbm_bw_gb_s=2039.0, vram_gb=80.0
    ),
    "H100-PCIe": HardwareSpec(
        name="NVIDIA H100 PCIe 80GB", peak_tflops_fp16=756.0, hbm_bw_gb_s=2000.0, vram_gb=80.0
    ),
    "H100-80GB": HardwareSpec(
        name="NVIDIA H100 SXM 80GB", peak_tflops_fp16=989.0, hbm_bw_gb_s=3350.0, vram_gb=80.0
    ),
}


@dataclass(frozen=True)
class ParamBreakdown:
    embedding: int
    attention: int
    mlp: int
    norms: int
    lm_head: int
    total_resident: int
    active_linear_per_token: int


@dataclass(frozen=True)
class RooflinePoint:
    phase: str
    batch_size: int
    seq_len: int
    flops: float
    bytes_moved: float
    arithmetic_intensity: float
    ridge_point: float
    regime: str
    step_time_ms: float
    total_tok_per_s: float
    per_user_tok_per_s: float
    resident_vram_gb: float
    fits_vram: bool


def parameter_counts(cfg: ModelConfig) -> ParamBreakdown:
    d = cfg.hidden_size
    d_ff = cfg.intermediate_size
    h_q = cfg.num_attention_heads
    h_kv = cfg.num_key_value_heads
    d_head = cfg.resolved_head_dim
    layers = cfg.num_hidden_layers

    emb = cfg.vocab_size * d
    q_w = d * (h_q * d_head)
    k_w = d * (h_kv * d_head)
    v_w = d * (h_kv * d_head)
    o_w = (h_q * d_head) * d
    attn_bias = (h_q + 2 * h_kv) * d_head if cfg.attention_bias else 0
    qk_norm_params = 2 * d_head if cfg.qk_norm else 0
    attn = layers * (q_w + k_w + v_w + o_w + attn_bias)

    mlp = layers * (3 * d * d_ff)
    norms = layers * (2 * d + qk_norm_params) + d
    lm_head = cfg.vocab_size * d

    # Tied embeddings share storage with embed_tokens
    total_resident = emb + attn + mlp + norms + (0 if cfg.tie_word_embeddings else lm_head)
    # Linear projections executed per decoded token (embed is a table lookup, not a matmul)
    active_linear = layers * (q_w + k_w + v_w + o_w + 3 * d * d_ff) + lm_head

    return ParamBreakdown(
        embedding=emb,
        attention=attn,
        mlp=mlp,
        norms=norms,
        lm_head=lm_head,
        total_resident=total_resident,
        active_linear_per_token=active_linear,
    )


def weight_bytes(cfg: ModelConfig, weight_dtype_bytes: float = 2.0) -> float:
    return parameter_counts(cfg).total_resident * weight_dtype_bytes


def w4a16_weight_bytes(
    cfg: ModelConfig,
    group_size: int = 128,
    base_dtype_bytes: float = 2.0,
) -> float:
    """Resident weight bytes when body linears use W4A16 (embeddings/lm_head/norms stay float)."""
    params = parameter_counts(cfg)
    attn_bias = (
        cfg.num_hidden_layers
        * (cfg.num_attention_heads + 2 * cfg.num_key_value_heads)
        * cfg.resolved_head_dim
        if cfg.attention_bias
        else 0
    )
    quantized_params = (params.attention - attn_bias) + params.mlp
    float_params = params.total_resident - quantized_params
    bytes_per_q4_param = 0.5 + base_dtype_bytes / group_size
    return float_params * base_dtype_bytes + quantized_params * bytes_per_q4_param


def kv_bytes_per_token(cfg: ModelConfig, kv_dtype_bytes: float = 2.0) -> float:
    return (
        2.0
        * cfg.num_hidden_layers
        * cfg.num_key_value_heads
        * cfg.resolved_head_dim
        * kv_dtype_bytes
    )


def decode_step_analysis(
    cfg: ModelConfig,
    hw: HardwareSpec,
    batch_size: int,
    context_len: int,
    weight_dtype_bytes: float = 2.0,
    kv_dtype_bytes: float = 2.0,
    vram_headroom_ratio: float = 0.90,
) -> RooflinePoint:
    """Analytical roofline for one decode step (generating 1 token per sequence in batch)."""
    params = parameter_counts(cfg)
    w_bytes = params.total_resident * weight_dtype_bytes
    kv_read_bytes = batch_size * context_len * kv_bytes_per_token(cfg, kv_dtype_bytes)
    bytes_moved = w_bytes + kv_read_bytes

    linear_flops = 2.0 * batch_size * params.active_linear_per_token
    attn_flops = (
        4.0
        * cfg.num_hidden_layers
        * batch_size
        * cfg.num_attention_heads
        * cfg.resolved_head_dim
        * context_len
    )
    total_flops = linear_flops + attn_flops

    ai = total_flops / bytes_moved
    ridge = hw.ridge_point
    regime = "memory-bound" if ai < ridge else "compute-bound"

    mem_time_s = bytes_moved / hw.hbm_bw_bytes_s
    compute_time_s = total_flops / hw.peak_flops
    step_time_s = max(mem_time_s, compute_time_s)

    total_tok_s = batch_size / step_time_s
    per_user_tok_s = 1.0 / step_time_s
    vram_gb = (w_bytes + kv_read_bytes) / 1e9

    return RooflinePoint(
        phase="decode",
        batch_size=batch_size,
        seq_len=context_len,
        flops=total_flops,
        bytes_moved=bytes_moved,
        arithmetic_intensity=ai,
        ridge_point=ridge,
        regime=regime,
        step_time_ms=step_time_s * 1e3,
        total_tok_per_s=total_tok_s,
        per_user_tok_per_s=per_user_tok_s,
        resident_vram_gb=vram_gb,
        fits_vram=vram_gb <= hw.vram_gb * vram_headroom_ratio,
    )


def prefill_analysis(
    cfg: ModelConfig,
    hw: HardwareSpec,
    batch_size: int,
    prompt_len: int,
    weight_dtype_bytes: float = 2.0,
    kv_dtype_bytes: float = 2.0,
    vram_headroom_ratio: float = 0.90,
) -> RooflinePoint:
    """Analytical roofline for causal prefill of batch_size prompts of length prompt_len."""
    params = parameter_counts(cfg)
    w_bytes = params.total_resident * weight_dtype_bytes
    kv_write_bytes = batch_size * prompt_len * kv_bytes_per_token(cfg, kv_dtype_bytes)
    bytes_moved = w_bytes + kv_write_bytes

    # Body projections run on all prompt tokens; lm_head runs only on last token per sequence
    body_linear = params.active_linear_per_token - params.lm_head
    linear_flops = 2.0 * batch_size * (prompt_len * body_linear + params.lm_head)
    # Causal attention computes the lower triangle (~half of dense 4*L*B*H*D*S^2)
    attn_flops = (
        2.0
        * cfg.num_hidden_layers
        * batch_size
        * cfg.num_attention_heads
        * cfg.resolved_head_dim
        * (prompt_len**2)
    )
    total_flops = linear_flops + attn_flops

    ai = total_flops / bytes_moved
    ridge = hw.ridge_point
    regime = "memory-bound" if ai < ridge else "compute-bound"

    step_time_s = max(bytes_moved / hw.hbm_bw_bytes_s, total_flops / hw.peak_flops)
    total_tok_s = (batch_size * prompt_len) / step_time_s
    vram_gb = (w_bytes + kv_write_bytes) / 1e9

    return RooflinePoint(
        phase="prefill",
        batch_size=batch_size,
        seq_len=prompt_len,
        flops=total_flops,
        bytes_moved=bytes_moved,
        arithmetic_intensity=ai,
        ridge_point=ridge,
        regime=regime,
        step_time_ms=step_time_s * 1e3,
        total_tok_per_s=total_tok_s,
        per_user_tok_per_s=prompt_len / step_time_s,
        resident_vram_gb=vram_gb,
        fits_vram=vram_gb <= hw.vram_gb * vram_headroom_ratio,
    )


def crossover_batch_size(
    cfg: ModelConfig,
    hw: HardwareSpec,
    context_len: int,
    weight_dtype_bytes: float = 2.0,
    kv_dtype_bytes: float = 2.0,
    max_batch: int = 4096,
) -> int | None:
    """Smallest decode batch size reaching the compute-bound ridge point (within VRAM)."""
    for b in range(1, max_batch + 1):
        pt = decode_step_analysis(
            cfg,
            hw,
            batch_size=b,
            context_len=context_len,
            weight_dtype_bytes=weight_dtype_bytes,
            kv_dtype_bytes=kv_dtype_bytes,
        )
        if not pt.fits_vram:
            return None
        if pt.regime == "compute-bound":
            return b
    return None
