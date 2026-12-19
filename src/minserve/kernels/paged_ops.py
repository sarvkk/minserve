from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False

FP8_MAX = 448.0
INT8_MAX = 127.0


def _kv_quant_mode(cache_dtype: torch.dtype) -> int:
    """Return 0 for unquantized float KV, 1 for float8_e4m3fn, 2 for int8."""
    if cache_dtype == torch.float8_e4m3fn:
        return 1
    if cache_dtype == torch.int8:
        return 2
    if cache_dtype in (torch.float16, torch.bfloat16, torch.float32):
        return 0
    raise ValueError(f"Unsupported KV cache dtype: {cache_dtype}")


def check_fp8_triton_support(device: torch.device) -> None:
    """Require Ada/Hopper (sm >= 8.9) for native Triton float8e4nv instructions."""
    if device.type == "cuda" and torch.cuda.get_device_capability(device) < (8, 9):
        major, minor = torch.cuda.get_device_capability(device)
        raise RuntimeError(
            f"FP8 KV cache Triton kernels require Ada/Hopper (sm >= 8.9), got sm_{major}{minor}. "
            "Use kv_cache_dtype='int8' on Ampere/A100 GPUs."
        )


_check_fp8_triton_support = check_fp8_triton_support


def _round_half_away_from_zero(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x >= 0.0, torch.floor(x + 0.5), torch.ceil(x - 0.5))


def quantize_kv_tensor(
    x: torch.Tensor, cache_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token-per-head symmetric dynamic quantization along the last dimension."""
    mode = _kv_quant_mode(cache_dtype)
    if mode == 0:
        raise ValueError(f"quantize_kv_tensor expects fp8 or int8 dtype, got {cache_dtype}")
    qmax = FP8_MAX if mode == 1 else INT8_MAX
    x_f = x.to(torch.float32)
    amax = x_f.abs().amax(dim=-1)
    scale = (amax / qmax).clamp(min=1e-12)
    scaled = (x_f / scale.unsqueeze(-1)).clamp(-qmax, qmax)
    if mode == 2:
        q = _round_half_away_from_zero(scaled).to(torch.int8)
    else:
        q = scaled.to(cache_dtype)
    return q, scale


def dequantize_kv_tensor(
    q: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    """Dequantize per-token-per-head quantized KV tensor using float32 scales."""
    return (q.to(torch.float32) * scale.unsqueeze(-1)).to(out_dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _validate_kv_scales(
    kv_mode: int,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor | None,
    v_scales: torch.Tensor | None,
) -> None:
    if kv_mode == 0:
        return
    if k_scales is None or v_scales is None:
        raise ValueError("k_scales and v_scales are required for quantized (fp8/int8) KV caches")
    if k_scales.shape != k_cache.shape[:3]:
        raise ValueError(
            f"Expected k_scales shape {tuple(k_cache.shape[:3])}, got {tuple(k_scales.shape)}"
        )
    if v_scales.shape != v_cache.shape[:3]:
        raise ValueError(
            f"Expected v_scales shape {tuple(v_cache.shape[:3])}, got {tuple(v_scales.shape)}"
        )
    if k_scales.dtype != torch.float32 or v_scales.dtype != torch.float32:
        raise ValueError(
            f"Expected float32 k_scales/v_scales, got {k_scales.dtype} and {v_scales.dtype}"
        )


def fused_rope_and_kv_write_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """PyTorch reference for fused NeoX RoPE + scatter write to PagedKVCache.

    Shapes:
      q: (T, H_q, D), k: (T, H_kv, D), v: (T, H_kv, D)
      cos, sin: (T, D)
      k_cache, v_cache: (num_blocks, H_kv, block_size, D)
      slot_mapping: (T,)
      k_scales, v_scales (optional, fp8/int8): (num_blocks, H_kv, block_size) float32
    """
    kv_mode = _kv_quant_mode(k_cache.dtype)
    if v_cache.dtype != k_cache.dtype:
        raise ValueError(f"k_cache.dtype ({k_cache.dtype}) != v_cache.dtype ({v_cache.dtype})")
    _validate_kv_scales(kv_mode, k_cache, v_cache, k_scales, v_scales)

    if q.shape[0] == 0:
        return q.clone()

    cos_f = cos.to(torch.float32).unsqueeze(1)
    sin_f = sin.to(torch.float32).unsqueeze(1)
    q_f = q.to(torch.float32)
    k_f = k.to(torch.float32)
    q_rot = ((q_f * cos_f) + (_rotate_half(q_f) * sin_f)).to(q.dtype)
    k_rot_f = (k_f * cos_f) + (_rotate_half(k_f) * sin_f)

    valid = slot_mapping >= 0
    if bool(valid.any()):
        block_size = k_cache.shape[2]
        slots = slot_mapping[valid].to(torch.long)
        block_ids = torch.div(slots, block_size, rounding_mode="floor")
        block_offs = slots % block_size
        if kv_mode == 0:
            k_cache[block_ids, :, block_offs, :] = k_rot_f[valid].to(k_cache.dtype)
            v_cache[block_ids, :, block_offs, :] = v[valid].to(v_cache.dtype)
        else:
            assert k_scales is not None and v_scales is not None
            k_q, k_s = quantize_kv_tensor(k_rot_f[valid], k_cache.dtype)
            v_q, v_s = quantize_kv_tensor(v[valid], v_cache.dtype)
            k_cache[block_ids, :, block_offs, :] = k_q
            v_cache[block_ids, :, block_offs, :] = v_q
            k_scales[block_ids, :, block_offs] = k_s.to(k_scales.dtype)
            v_scales[block_ids, :, block_offs] = v_s.to(v_scales.dtype)
    return q_rot


def paged_decode_attention_ref(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """PyTorch reference for GQA-aware paged decode attention (supports fp8/int8 KV)."""
    kv_mode = _kv_quant_mode(k_cache.dtype)
    if v_cache.dtype != k_cache.dtype:
        raise ValueError(f"k_cache.dtype ({k_cache.dtype}) != v_cache.dtype ({v_cache.dtype})")
    _validate_kv_scales(kv_mode, k_cache, v_cache, k_scales, v_scales)

    bsz, num_q_heads, head_dim = q.shape
    if bsz == 0:
        return torch.empty_like(q)

    num_kv_heads = k_cache.shape[1]
    block_size = k_cache.shape[2]
    use_gqa = num_kv_heads != num_q_heads
    out = torch.empty_like(q)

    for i in range(bsz):
        ctx_len = int(context_lens[i].item())
        if ctx_len <= 0:
            out[i].zero_()
            continue
        num_blks = (ctx_len + block_size - 1) // block_size
        blk_ids = block_tables[i, :num_blks].to(torch.long)
        k_seq = (
            k_cache.index_select(0, blk_ids)
            .permute(1, 0, 2, 3)
            .reshape(num_kv_heads, -1, head_dim)[:, :ctx_len, :]
        )
        v_seq = (
            v_cache.index_select(0, blk_ids)
            .permute(1, 0, 2, 3)
            .reshape(num_kv_heads, -1, head_dim)[:, :ctx_len, :]
        )
        if kv_mode != 0:
            assert k_scales is not None and v_scales is not None
            ks_seq = (
                k_scales.index_select(0, blk_ids)
                .permute(1, 0, 2)
                .reshape(num_kv_heads, -1)[:, :ctx_len]
            )
            vs_seq = (
                v_scales.index_select(0, blk_ids)
                .permute(1, 0, 2)
                .reshape(num_kv_heads, -1)[:, :ctx_len]
            )
            k_seq = dequantize_kv_tensor(k_seq, ks_seq, q.dtype)
            v_seq = dequantize_kv_tensor(v_seq, vs_seq, q.dtype)

        q_i = q[i].unsqueeze(0).unsqueeze(2)  # (1, H_q, 1, D)
        out_i = F.scaled_dot_product_attention(
            q_i,
            k_seq.unsqueeze(0),
            v_seq.unsqueeze(0),
            is_causal=False,
            scale=scale,
            enable_gqa=use_gqa,
        )
        out[i] = out_i[0, :, 0, :]

    return out


def paged_prefill_attention_ref(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    q_starts: torch.Tensor,
    kv_lens: torch.Tensor,
    start_positions: torch.Tensor,
    block_tables: torch.Tensor,
    max_q_len: int,
    scale: float,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """PyTorch reference for batched ragged paged prefill attention (supports fp8/int8 KV)."""
    del max_q_len
    kv_mode = _kv_quant_mode(k_cache.dtype)
    if v_cache.dtype != k_cache.dtype:
        raise ValueError(f"k_cache.dtype ({k_cache.dtype}) != v_cache.dtype ({v_cache.dtype})")
    _validate_kv_scales(kv_mode, k_cache, v_cache, k_scales, v_scales)

    if q.shape[0] == 0 or kv_lens.numel() == 0:
        return torch.empty_like(q)

    num_q_heads = q.shape[1]
    head_dim = q.shape[2]
    num_kv_heads = k_cache.shape[1]
    block_size = k_cache.shape[2]
    use_gqa = num_kv_heads != num_q_heads
    num_seqs = int(kv_lens.numel())
    out = torch.empty_like(q)

    for i in range(num_seqs):
        q_start = int(q_starts[i].item())
        q_end = int(q_starts[i + 1].item())
        q_len = q_end - q_start
        if q_len <= 0:
            continue
        kv_len = int(kv_lens[i].item())
        start_pos = int(start_positions[i].item())
        num_blks = (kv_len + block_size - 1) // block_size
        blk_ids = block_tables[i, :num_blks].to(torch.long)
        k_seq = (
            k_cache.index_select(0, blk_ids)
            .permute(1, 0, 2, 3)
            .reshape(num_kv_heads, -1, head_dim)[:, :kv_len, :]
        )
        v_seq = (
            v_cache.index_select(0, blk_ids)
            .permute(1, 0, 2, 3)
            .reshape(num_kv_heads, -1, head_dim)[:, :kv_len, :]
        )
        if kv_mode != 0:
            assert k_scales is not None and v_scales is not None
            ks_seq = (
                k_scales.index_select(0, blk_ids)
                .permute(1, 0, 2)
                .reshape(num_kv_heads, -1)[:, :kv_len]
            )
            vs_seq = (
                v_scales.index_select(0, blk_ids)
                .permute(1, 0, 2)
                .reshape(num_kv_heads, -1)[:, :kv_len]
            )
            k_seq = dequantize_kv_tensor(k_seq, ks_seq, q.dtype)
            v_seq = dequantize_kv_tensor(v_seq, vs_seq, q.dtype)

        q_i = q[q_start:q_end].transpose(0, 1).unsqueeze(0)
        if start_pos == 0 and kv_len == q_len:
            out_i = F.scaled_dot_product_attention(
                q_i,
                k_seq.unsqueeze(0),
                v_seq.unsqueeze(0),
                is_causal=True,
                scale=scale,
                enable_gqa=use_gqa,
            )
        else:
            q_pos = torch.arange(start_pos, start_pos + q_len, device=q.device).unsqueeze(1)
            k_pos = torch.arange(0, kv_len, device=q.device).unsqueeze(0)
            mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)
            out_i = F.scaled_dot_product_attention(
                q_i,
                k_seq.unsqueeze(0),
                v_seq.unsqueeze(0),
                attn_mask=mask,
                is_causal=False,
                scale=scale,
                enable_gqa=use_gqa,
            )
        out[q_start:q_end] = out_i[0].transpose(0, 1)

    return out


if TRITON_AVAILABLE:

    @triton.jit
    def _fused_rope_kv_write_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        cos_ptr,
        sin_ptr,
        q_out_ptr,
        k_cache_ptr,
        v_cache_ptr,
        k_scales_ptr,
        v_scales_ptr,
        slot_mapping_ptr,
        sq_t,
        sq_h,
        sk_t,
        sk_h,
        sv_t,
        sv_h,
        scos_t,
        ssin_t,
        sqo_t,
        sqo_h,
        skc_b,
        skc_h,
        skc_s,
        svc_b,
        svc_h,
        svc_s,
        sks_b,
        sks_h,
        sks_s,
        svs_b,
        svs_h,
        svs_s,
        sslot_t,
        NUM_KV_HEADS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_HALF_D: tl.constexpr,
        KV_QUANT_MODE: tl.constexpr,
    ) -> None:
        tok_idx = tl.program_id(0)
        head_idx = tl.program_id(1)

        offs = tl.arange(0, BLOCK_HALF_D)
        mask = offs < HALF_D

        c1 = tl.load(cos_ptr + tok_idx * scos_t + offs, mask=mask, other=0.0).to(tl.float32)
        c2 = tl.load(cos_ptr + tok_idx * scos_t + HALF_D + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        s1 = tl.load(sin_ptr + tok_idx * ssin_t + offs, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + tok_idx * ssin_t + HALF_D + offs, mask=mask, other=0.0).to(
            tl.float32
        )

        q_base = q_ptr + tok_idx * sq_t + head_idx * sq_h
        q1 = tl.load(q_base + offs, mask=mask, other=0.0).to(tl.float32)
        q2 = tl.load(q_base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
        q_rot1 = q1 * c1 - q2 * s1
        q_rot2 = q2 * c2 + q1 * s2

        qo_base = q_out_ptr + tok_idx * sqo_t + head_idx * sqo_h
        tl.store(qo_base + offs, q_rot1.to(q_out_ptr.dtype.element_ty), mask=mask)
        tl.store(qo_base + HALF_D + offs, q_rot2.to(q_out_ptr.dtype.element_ty), mask=mask)

        if head_idx < NUM_KV_HEADS:
            slot = tl.load(slot_mapping_ptr + tok_idx * sslot_t).to(tl.int64)
            if slot >= 0:
                block_id = slot // BLOCK_SIZE
                block_off = slot % BLOCK_SIZE

                k_base = k_ptr + tok_idx * sk_t + head_idx * sk_h
                k1 = tl.load(k_base + offs, mask=mask, other=0.0).to(tl.float32)
                k2 = tl.load(k_base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
                k_rot1 = k1 * c1 - k2 * s1
                k_rot2 = k2 * c2 + k1 * s2

                v_base = v_ptr + tok_idx * sv_t + head_idx * sv_h
                v1 = tl.load(v_base + offs, mask=mask, other=0.0)
                v2 = tl.load(v_base + HALF_D + offs, mask=mask, other=0.0)

                kc_base = k_cache_ptr + block_id * skc_b + head_idx * skc_h + block_off * skc_s
                vc_base = v_cache_ptr + block_id * svc_b + head_idx * svc_h + block_off * svc_s

                if KV_QUANT_MODE == 0:
                    tl.store(kc_base + offs, k_rot1.to(k_cache_ptr.dtype.element_ty), mask=mask)
                    tl.store(
                        kc_base + HALF_D + offs,
                        k_rot2.to(k_cache_ptr.dtype.element_ty),
                        mask=mask,
                    )
                    tl.store(vc_base + offs, v1.to(v_cache_ptr.dtype.element_ty), mask=mask)
                    tl.store(
                        vc_base + HALF_D + offs,
                        v2.to(v_cache_ptr.dtype.element_ty),
                        mask=mask,
                    )
                else:
                    qmax = 448.0 if KV_QUANT_MODE == 1 else 127.0
                    k_amax = tl.maximum(
                        tl.max(tl.where(mask, tl.abs(k_rot1), 0.0), axis=0),
                        tl.max(tl.where(mask, tl.abs(k_rot2), 0.0), axis=0),
                    )
                    k_scale = tl.maximum(k_amax / qmax, 1e-12)
                    k_inv = 1.0 / k_scale
                    k_s1 = tl.minimum(tl.maximum(k_rot1 * k_inv, -qmax), qmax)
                    k_s2 = tl.minimum(tl.maximum(k_rot2 * k_inv, -qmax), qmax)

                    v1_f = v1.to(tl.float32)
                    v2_f = v2.to(tl.float32)
                    v_amax = tl.maximum(
                        tl.max(tl.where(mask, tl.abs(v1_f), 0.0), axis=0),
                        tl.max(tl.where(mask, tl.abs(v2_f), 0.0), axis=0),
                    )
                    v_scale = tl.maximum(v_amax / qmax, 1e-12)
                    v_inv = 1.0 / v_scale
                    v_s1 = tl.minimum(tl.maximum(v1_f * v_inv, -qmax), qmax)
                    v_s2 = tl.minimum(tl.maximum(v2_f * v_inv, -qmax), qmax)

                    if KV_QUANT_MODE == 2:
                        k_q1 = tl.where(
                            k_s1 >= 0.0, tl.floor(k_s1 + 0.5), tl.ceil(k_s1 - 0.5)
                        ).to(tl.int8)
                        k_q2 = tl.where(
                            k_s2 >= 0.0, tl.floor(k_s2 + 0.5), tl.ceil(k_s2 - 0.5)
                        ).to(tl.int8)
                        v_q1 = tl.where(
                            v_s1 >= 0.0, tl.floor(v_s1 + 0.5), tl.ceil(v_s1 - 0.5)
                        ).to(tl.int8)
                        v_q2 = tl.where(
                            v_s2 >= 0.0, tl.floor(v_s2 + 0.5), tl.ceil(v_s2 - 0.5)
                        ).to(tl.int8)
                    else:
                        k_q1 = k_s1.to(k_cache_ptr.dtype.element_ty)
                        k_q2 = k_s2.to(k_cache_ptr.dtype.element_ty)
                        v_q1 = v_s1.to(v_cache_ptr.dtype.element_ty)
                        v_q2 = v_s2.to(v_cache_ptr.dtype.element_ty)

                    tl.store(kc_base + offs, k_q1, mask=mask)
                    tl.store(kc_base + HALF_D + offs, k_q2, mask=mask)
                    tl.store(vc_base + offs, v_q1, mask=mask)
                    tl.store(vc_base + HALF_D + offs, v_q2, mask=mask)
                    tl.store(
                        k_scales_ptr + block_id * sks_b + head_idx * sks_h + block_off * sks_s,
                        k_scale,
                    )
                    tl.store(
                        v_scales_ptr + block_id * svs_b + head_idx * svs_h + block_off * svs_s,
                        v_scale,
                    )

    @triton.jit
    def _paged_decode_attn_gqa_kernel(
        q_ptr,
        k_cache_ptr,
        v_cache_ptr,
        k_scales_ptr,
        v_scales_ptr,
        block_tables_ptr,
        context_lens_ptr,
        out_ptr,
        scale,
        sq_b,
        sq_h,
        skc_b,
        skc_h,
        skc_s,
        svc_b,
        svc_h,
        svc_s,
        sks_b,
        sks_h,
        sks_s,
        svs_b,
        svs_h,
        svs_s,
        sbt_b,
        sbt_k,
        sctx_b,
        so_b,
        so_h,
        NUM_KV_GROUPS: tl.constexpr,
        BLOCK_G: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        BLOCK_S: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        KV_QUANT_MODE: tl.constexpr,
    ) -> None:
        seq_idx = tl.program_id(0)
        kv_head_idx = tl.program_id(1)
        q_head_start = kv_head_idx * NUM_KV_GROUPS

        ctx_len = tl.load(context_lens_ptr + seq_idx * sctx_b)
        g_offs = tl.arange(0, BLOCK_G)
        g_mask = g_offs < NUM_KV_GROUPS
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < HEAD_DIM
        s_offs = tl.arange(0, BLOCK_S)

        q_ptrs = (
            q_ptr
            + seq_idx * sq_b
            + (q_head_start + g_offs[:, None]) * sq_h
            + d_offs[None, :]
        )
        q_mat = tl.load(
            q_ptrs,
            mask=g_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        if KV_QUANT_MODE == 0:
            q_mat = q_mat.to(k_cache_ptr.dtype.element_ty)

        m_i = tl.full([BLOCK_G], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_G], dtype=tl.float32)
        acc = tl.zeros([BLOCK_G, BLOCK_D], dtype=tl.float32)

        if ctx_len > 0:
            num_blocks = (ctx_len + BLOCK_SIZE - 1) // BLOCK_SIZE
            for blk_idx in range(0, num_blocks):
                phys_block = tl.load(
                    block_tables_ptr + seq_idx * sbt_b + blk_idx * sbt_k
                ).to(tl.int64)
                tok_pos = blk_idx * BLOCK_SIZE + s_offs
                tok_mask = (s_offs < BLOCK_SIZE) & (tok_pos < ctx_len)
                kv_mask = tok_mask[:, None] & d_mask[None, :]

                k_ptrs = (
                    k_cache_ptr
                    + phys_block * skc_b
                    + kv_head_idx * skc_h
                    + s_offs[:, None] * skc_s
                    + d_offs[None, :]
                )
                v_ptrs = (
                    v_cache_ptr
                    + phys_block * svc_b
                    + kv_head_idx * svc_h
                    + s_offs[:, None] * svc_s
                    + d_offs[None, :]
                )

                if KV_QUANT_MODE == 2:
                    k_blk = tl.load(k_ptrs, mask=kv_mask, other=0)
                    v_blk = tl.load(v_ptrs, mask=kv_mask, other=0)
                else:
                    k_blk = tl.load(k_ptrs, mask=kv_mask, other=0.0)
                    v_blk = tl.load(v_ptrs, mask=kv_mask, other=0.0)

                if KV_QUANT_MODE == 0:
                    scores = (
                        tl.dot(
                            q_mat,
                            tl.trans(k_blk),
                            out_dtype=tl.float32,
                            input_precision="ieee",
                        )
                        * scale
                    )
                else:
                    k_s = tl.load(
                        k_scales_ptr + phys_block * sks_b + kv_head_idx * sks_h + s_offs * sks_s,
                        mask=tok_mask,
                        other=0.0,
                    )
                    v_s = tl.load(
                        v_scales_ptr + phys_block * svs_b + kv_head_idx * svs_h + s_offs * svs_s,
                        mask=tok_mask,
                        other=0.0,
                    )
                    k_deq = k_blk.to(tl.float32).to(q_mat.dtype)
                    scores = tl.dot(
                        q_mat,
                        tl.trans(k_deq),
                        out_dtype=tl.float32,
                        input_precision="ieee",
                    ) * (scale * k_s[None, :])

                scores = tl.where(tok_mask[None, :], scores, -float("inf"))

                m_blk = tl.max(scores, axis=1)
                m_new = tl.maximum(m_i, m_blk)
                m_safe = tl.where(m_new > -float("inf"), m_new, 0.0)
                alpha = tl.where(m_new > -float("inf"), tl.exp(m_i - m_safe), 0.0)
                p = tl.where(tok_mask[None, :], tl.exp(scores - m_safe[:, None]), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                if KV_QUANT_MODE == 0:
                    acc = acc * alpha[:, None] + tl.dot(
                        p.to(v_blk.dtype),
                        v_blk,
                        out_dtype=tl.float32,
                        input_precision="ieee",
                    )
                else:
                    v_deq = (v_blk.to(tl.float32) * v_s[:, None]).to(q_mat.dtype)
                    acc = acc * alpha[:, None] + tl.dot(
                        p.to(q_mat.dtype),
                        v_deq,
                        out_dtype=tl.float32,
                        input_precision="ieee",
                    )
                m_i = m_new

        l_safe = tl.where(l_i > 0.0, l_i, 1.0)
        out_mat = (acc / l_safe[:, None]).to(out_ptr.dtype.element_ty)
        out_ptrs = (
            out_ptr
            + seq_idx * so_b
            + (q_head_start + g_offs[:, None]) * so_h
            + d_offs[None, :]
        )
        tl.store(out_ptrs, out_mat, mask=g_mask[:, None] & d_mask[None, :])

    @triton.jit
    def _paged_decode_attn_splitk_kernel(
        q_ptr,
        k_cache_ptr,
        v_cache_ptr,
        k_scales_ptr,
        v_scales_ptr,
        block_tables_ptr,
        context_lens_ptr,
        mid_acc_ptr,
        mid_m_ptr,
        mid_l_ptr,
        scale,
        sq_b,
        sq_h,
        skc_b,
        skc_h,
        skc_s,
        svc_b,
        svc_h,
        svc_s,
        sks_b,
        sks_h,
        sks_s,
        svs_b,
        svs_h,
        svs_s,
        sbt_b,
        sbt_k,
        sctx_b,
        sma_b,
        sma_h,
        sma_sp,
        smm_b,
        smm_h,
        smm_sp,
        sml_b,
        sml_h,
        sml_sp,
        NUM_KV_GROUPS: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        BLOCK_G: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        BLOCK_S: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        KV_QUANT_MODE: tl.constexpr,
    ) -> None:
        seq_idx = tl.program_id(0)
        kv_head_idx = tl.program_id(1)
        split_idx = tl.program_id(2)
        q_head_start = kv_head_idx * NUM_KV_GROUPS

        ctx_len = tl.load(context_lens_ptr + seq_idx * sctx_b)
        g_offs = tl.arange(0, BLOCK_G)
        g_mask = g_offs < NUM_KV_GROUPS
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < HEAD_DIM
        s_offs = tl.arange(0, BLOCK_S)

        m_i = tl.full([BLOCK_G], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_G], dtype=tl.float32)
        acc = tl.zeros([BLOCK_G, BLOCK_D], dtype=tl.float32)

        if ctx_len > 0:
            num_blocks = (ctx_len + BLOCK_SIZE - 1) // BLOCK_SIZE
            blks_per_split = tl.cdiv(num_blocks, NUM_SPLITS)
            start_blk = split_idx * blks_per_split
            if start_blk < num_blocks:
                end_blk = tl.minimum(start_blk + blks_per_split, num_blocks)
                q_ptrs = (
                    q_ptr
                    + seq_idx * sq_b
                    + (q_head_start + g_offs[:, None]) * sq_h
                    + d_offs[None, :]
                )
                q_mat = tl.load(
                    q_ptrs,
                    mask=g_mask[:, None] & d_mask[None, :],
                    other=0.0,
                )
                if KV_QUANT_MODE == 0:
                    q_mat = q_mat.to(k_cache_ptr.dtype.element_ty)

                for blk_idx in range(start_blk, end_blk):
                    phys_block = tl.load(
                        block_tables_ptr + seq_idx * sbt_b + blk_idx * sbt_k
                    ).to(tl.int64)
                    tok_pos = blk_idx * BLOCK_SIZE + s_offs
                    tok_mask = (s_offs < BLOCK_SIZE) & (tok_pos < ctx_len)
                    kv_mask = tok_mask[:, None] & d_mask[None, :]

                    k_ptrs = (
                        k_cache_ptr
                        + phys_block * skc_b
                        + kv_head_idx * skc_h
                        + s_offs[:, None] * skc_s
                        + d_offs[None, :]
                    )
                    v_ptrs = (
                        v_cache_ptr
                        + phys_block * svc_b
                        + kv_head_idx * svc_h
                        + s_offs[:, None] * svc_s
                        + d_offs[None, :]
                    )

                    if KV_QUANT_MODE == 2:
                        k_blk = tl.load(k_ptrs, mask=kv_mask, other=0)
                        v_blk = tl.load(v_ptrs, mask=kv_mask, other=0)
                    else:
                        k_blk = tl.load(k_ptrs, mask=kv_mask, other=0.0)
                        v_blk = tl.load(v_ptrs, mask=kv_mask, other=0.0)

                    if KV_QUANT_MODE == 0:
                        scores = (
                            tl.dot(
                                q_mat,
                                tl.trans(k_blk),
                                out_dtype=tl.float32,
                                input_precision="ieee",
                            )
                            * scale
                        )
                    else:
                        k_s = tl.load(
                            k_scales_ptr
                            + phys_block * sks_b
                            + kv_head_idx * sks_h
                            + s_offs * sks_s,
                            mask=tok_mask,
                            other=0.0,
                        )
                        v_s = tl.load(
                            v_scales_ptr
                            + phys_block * svs_b
                            + kv_head_idx * svs_h
                            + s_offs * svs_s,
                            mask=tok_mask,
                            other=0.0,
                        )
                        k_deq = k_blk.to(tl.float32).to(q_mat.dtype)
                        scores = tl.dot(
                            q_mat,
                            tl.trans(k_deq),
                            out_dtype=tl.float32,
                            input_precision="ieee",
                        ) * (scale * k_s[None, :])

                    scores = tl.where(tok_mask[None, :], scores, -float("inf"))

                    m_blk = tl.max(scores, axis=1)
                    m_new = tl.maximum(m_i, m_blk)
                    m_safe = tl.where(m_new > -float("inf"), m_new, 0.0)
                    alpha = tl.where(m_new > -float("inf"), tl.exp(m_i - m_safe), 0.0)
                    p = tl.where(tok_mask[None, :], tl.exp(scores - m_safe[:, None]), 0.0)
                    l_i = l_i * alpha + tl.sum(p, axis=1)
                    if KV_QUANT_MODE == 0:
                        acc = acc * alpha[:, None] + tl.dot(
                            p.to(v_blk.dtype),
                            v_blk,
                            out_dtype=tl.float32,
                            input_precision="ieee",
                        )
                    else:
                        v_deq = (v_blk.to(tl.float32) * v_s[:, None]).to(q_mat.dtype)
                        acc = acc * alpha[:, None] + tl.dot(
                            p.to(q_mat.dtype),
                            v_deq,
                            out_dtype=tl.float32,
                            input_precision="ieee",
                        )
                    m_i = m_new

        ma_ptrs = (
            mid_acc_ptr
            + seq_idx * sma_b
            + (q_head_start + g_offs[:, None]) * sma_h
            + split_idx * sma_sp
            + d_offs[None, :]
        )
        tl.store(ma_ptrs, acc, mask=g_mask[:, None] & d_mask[None, :])
        mm_ptrs = (
            mid_m_ptr
            + seq_idx * smm_b
            + (q_head_start + g_offs) * smm_h
            + split_idx * smm_sp
        )
        tl.store(mm_ptrs, m_i, mask=g_mask)
        ml_ptrs = (
            mid_l_ptr
            + seq_idx * sml_b
            + (q_head_start + g_offs) * sml_h
            + split_idx * sml_sp
        )
        tl.store(ml_ptrs, l_i, mask=g_mask)

    @triton.jit
    def _paged_decode_attn_reduce_kernel(
        mid_acc_ptr,
        mid_m_ptr,
        mid_l_ptr,
        out_ptr,
        sma_b,
        sma_h,
        sma_sp,
        smm_b,
        smm_h,
        smm_sp,
        sml_b,
        sml_h,
        sml_sp,
        so_b,
        so_h,
        NUM_SPLITS: tl.constexpr,
        BLOCK_SPLITS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        seq_idx = tl.program_id(0)
        q_head_idx = tl.program_id(1)

        s_offs = tl.arange(0, BLOCK_SPLITS)
        s_mask = s_offs < NUM_SPLITS
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < HEAD_DIM

        m_s = tl.load(
            mid_m_ptr + seq_idx * smm_b + q_head_idx * smm_h + s_offs * smm_sp,
            mask=s_mask,
            other=-float("inf"),
        )
        l_s = tl.load(
            mid_l_ptr + seq_idx * sml_b + q_head_idx * sml_h + s_offs * sml_sp,
            mask=s_mask,
            other=0.0,
        )
        acc_s = tl.load(
            mid_acc_ptr
            + seq_idx * sma_b
            + q_head_idx * sma_h
            + s_offs[:, None] * sma_sp
            + d_offs[None, :],
            mask=s_mask[:, None] & d_mask[None, :],
            other=0.0,
        )

        valid = s_mask & (l_s > 0.0)
        m_valid = tl.where(valid, m_s, -float("inf"))
        m_max = tl.max(m_valid, axis=0)
        m_safe = tl.where(m_max > -float("inf"), m_max, 0.0)
        w_s = tl.where(valid, tl.exp(m_valid - m_safe), 0.0)
        l_total = tl.sum(w_s * l_s, axis=0)
        l_safe = tl.where(l_total > 0.0, l_total, 1.0)
        out_vec = tl.where(
            l_total > 0.0,
            tl.sum(w_s[:, None] * acc_s, axis=0) / l_safe,
            0.0,
        )
        tl.store(
            out_ptr + seq_idx * so_b + q_head_idx * so_h + d_offs,
            out_vec.to(out_ptr.dtype.element_ty),
            mask=d_mask,
        )

    @triton.jit
    def _paged_prefill_attn_kernel(
        q_ptr,
        k_cache_ptr,
        v_cache_ptr,
        k_scales_ptr,
        v_scales_ptr,
        q_starts_ptr,
        kv_lens_ptr,
        start_pos_ptr,
        block_tables_ptr,
        out_ptr,
        scale,
        sq_t,
        sq_h,
        skc_b,
        skc_h,
        skc_s,
        svc_b,
        svc_h,
        svc_s,
        sks_b,
        sks_h,
        sks_s,
        svs_b,
        svs_h,
        svs_s,
        sqs_i,
        skvl_i,
        ssp_i,
        sbt_b,
        sbt_k,
        so_t,
        so_h,
        NUM_KV_GROUPS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        BLOCK_S: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        KV_QUANT_MODE: tl.constexpr,
    ) -> None:
        q_tile = tl.program_id(0)
        seq_idx = tl.program_id(1)
        q_head_idx = tl.program_id(2)
        kv_head_idx = q_head_idx // NUM_KV_GROUPS

        q_start = tl.load(q_starts_ptr + seq_idx * sqs_i)
        q_end = tl.load(q_starts_ptr + (seq_idx + 1) * sqs_i)
        q_len = q_end - q_start
        if q_tile * BLOCK_M >= q_len:
            return

        kv_len = tl.load(kv_lens_ptr + seq_idx * skvl_i)
        start_pos = tl.load(start_pos_ptr + seq_idx * ssp_i)

        q_offs = q_tile * BLOCK_M + tl.arange(0, BLOCK_M)
        q_mask = q_offs < q_len
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < HEAD_DIM
        s_offs = tl.arange(0, BLOCK_S)

        q_ptrs = q_ptr + (q_start + q_offs[:, None]) * sq_t + q_head_idx * sq_h + d_offs[None, :]
        q_blk = tl.load(
            q_ptrs,
            mask=q_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        if KV_QUANT_MODE == 0:
            q_blk = q_blk.to(k_cache_ptr.dtype.element_ty)

        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

        q_abs_pos = start_pos + q_offs
        max_kv_pos = tl.minimum(kv_len, start_pos + tl.minimum((q_tile + 1) * BLOCK_M, q_len))
        if max_kv_pos > 0:
            num_blks = (max_kv_pos + BLOCK_SIZE - 1) // BLOCK_SIZE
            for blk_idx in range(0, num_blks):
                phys_block = tl.load(
                    block_tables_ptr + seq_idx * sbt_b + blk_idx * sbt_k
                ).to(tl.int64)
                k_abs_pos = blk_idx * BLOCK_SIZE + s_offs
                kv_tok_mask = (s_offs < BLOCK_SIZE) & (k_abs_pos < kv_len)
                kv_mask = kv_tok_mask[:, None] & d_mask[None, :]

                k_ptrs = (
                    k_cache_ptr
                    + phys_block * skc_b
                    + kv_head_idx * skc_h
                    + s_offs[:, None] * skc_s
                    + d_offs[None, :]
                )
                v_ptrs = (
                    v_cache_ptr
                    + phys_block * svc_b
                    + kv_head_idx * svc_h
                    + s_offs[:, None] * svc_s
                    + d_offs[None, :]
                )

                if KV_QUANT_MODE == 2:
                    k_blk = tl.load(k_ptrs, mask=kv_mask, other=0)
                    v_blk = tl.load(v_ptrs, mask=kv_mask, other=0)
                else:
                    k_blk = tl.load(k_ptrs, mask=kv_mask, other=0.0)
                    v_blk = tl.load(v_ptrs, mask=kv_mask, other=0.0)

                if KV_QUANT_MODE == 0:
                    scores = (
                        tl.dot(
                            q_blk,
                            tl.trans(k_blk),
                            out_dtype=tl.float32,
                            input_precision="ieee",
                        )
                        * scale
                    )
                else:
                    k_s = tl.load(
                        k_scales_ptr + phys_block * sks_b + kv_head_idx * sks_h + s_offs * sks_s,
                        mask=kv_tok_mask,
                        other=0.0,
                    )
                    v_s = tl.load(
                        v_scales_ptr + phys_block * svs_b + kv_head_idx * svs_h + s_offs * svs_s,
                        mask=kv_tok_mask,
                        other=0.0,
                    )
                    k_deq = k_blk.to(tl.float32).to(q_blk.dtype)
                    scores = tl.dot(
                        q_blk,
                        tl.trans(k_deq),
                        out_dtype=tl.float32,
                        input_precision="ieee",
                    ) * (scale * k_s[None, :])

                causal_mask = (
                    kv_tok_mask[None, :]
                    & (k_abs_pos[None, :] <= q_abs_pos[:, None])
                    & q_mask[:, None]
                )
                scores = tl.where(causal_mask, scores, -float("inf"))

                m_blk = tl.max(scores, axis=1)
                m_new = tl.maximum(m_i, m_blk)
                m_safe = tl.where(m_new > -float("inf"), m_new, 0.0)
                alpha = tl.where(m_new > -float("inf"), tl.exp(m_i - m_safe), 0.0)
                p = tl.where(causal_mask, tl.exp(scores - m_safe[:, None]), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                if KV_QUANT_MODE == 0:
                    acc = acc * alpha[:, None] + tl.dot(
                        p.to(v_blk.dtype),
                        v_blk,
                        out_dtype=tl.float32,
                        input_precision="ieee",
                    )
                else:
                    v_deq = (v_blk.to(tl.float32) * v_s[:, None]).to(q_blk.dtype)
                    acc = acc * alpha[:, None] + tl.dot(
                        p.to(q_blk.dtype),
                        v_deq,
                        out_dtype=tl.float32,
                        input_precision="ieee",
                    )
                m_i = m_new

        l_safe = tl.where(l_i > 0.0, l_i, 1.0)
        out_blk = (acc / l_safe[:, None]).to(out_ptr.dtype.element_ty)
        out_ptrs = (
            out_ptr + (q_start + q_offs[:, None]) * so_t + q_head_idx * so_h + d_offs[None, :]
        )
        tl.store(out_ptrs, out_blk, mask=q_mask[:, None] & d_mask[None, :])


def fused_rope_and_kv_write(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    use_triton: bool = True,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply NeoX RoPE to (q, k) and write rotated k + v into PagedKVCache."""
    if not (use_triton and TRITON_AVAILABLE and q.is_cuda):
        return fused_rope_and_kv_write_ref(
            q,
            k,
            v,
            cos,
            sin,
            k_cache,
            v_cache,
            slot_mapping,
            k_scales=k_scales,
            v_scales=v_scales,
        )

    kv_mode = _kv_quant_mode(k_cache.dtype)
    if v_cache.dtype != k_cache.dtype:
        raise ValueError(f"k_cache.dtype ({k_cache.dtype}) != v_cache.dtype ({v_cache.dtype})")
    _validate_kv_scales(kv_mode, k_cache, v_cache, k_scales, v_scales)
    if kv_mode == 1:
        check_fp8_triton_support(q.device)

    if q.shape[0] == 0:
        return q.clone()

    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()
    if cos.stride(-1) != 1:
        cos = cos.contiguous()
    if sin.stride(-1) != 1:
        sin = sin.contiguous()

    total_tokens, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    block_size = k_cache.shape[2]
    half_d = head_dim // 2
    block_half_d = max(16, triton.next_power_of_2(half_d))

    ks_buf = k_scales if k_scales is not None else k_cache
    vs_buf = v_scales if v_scales is not None else v_cache

    q_out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    grid = (total_tokens, num_q_heads)
    _fused_rope_kv_write_kernel[grid](
        q,
        k,
        v,
        cos,
        sin,
        q_out,
        k_cache,
        v_cache,
        ks_buf,
        vs_buf,
        slot_mapping,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        cos.stride(0),
        sin.stride(0),
        q_out.stride(0),
        q_out.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        ks_buf.stride(0),
        ks_buf.stride(1),
        ks_buf.stride(2),
        vs_buf.stride(0),
        vs_buf.stride(1),
        vs_buf.stride(2),
        slot_mapping.stride(0),
        NUM_KV_HEADS=num_kv_heads,
        BLOCK_SIZE=block_size,
        HALF_D=half_d,
        BLOCK_HALF_D=block_half_d,
        KV_QUANT_MODE=kv_mode,
    )
    return q_out


def paged_decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float,
    use_triton: bool = True,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute GQA head-grouped Split-K FlashDecoding attention over paged KV blocks."""
    if not (use_triton and TRITON_AVAILABLE and q.is_cuda):
        return paged_decode_attention_ref(
            q,
            k_cache,
            v_cache,
            block_tables,
            context_lens,
            scale,
            k_scales=k_scales,
            v_scales=v_scales,
        )

    kv_mode = _kv_quant_mode(k_cache.dtype)
    if v_cache.dtype != k_cache.dtype:
        raise ValueError(f"k_cache.dtype ({k_cache.dtype}) != v_cache.dtype ({v_cache.dtype})")
    _validate_kv_scales(kv_mode, k_cache, v_cache, k_scales, v_scales)
    if kv_mode == 1:
        check_fp8_triton_support(q.device)

    bsz, num_q_heads, head_dim = q.shape
    if bsz == 0:
        return torch.empty_like(q)

    if q.stride(-1) != 1:
        q = q.contiguous()

    num_kv_heads = k_cache.shape[1]
    block_size = k_cache.shape[2]
    num_kv_groups = num_q_heads // num_kv_heads
    block_g = max(16, triton.next_power_of_2(num_kv_groups))
    block_s = max(16, triton.next_power_of_2(block_size))
    block_d = max(16, triton.next_power_of_2(head_dim))

    ks_buf = k_scales if k_scales is not None else k_cache
    vs_buf = v_scales if v_scales is not None else v_cache

    # Static split count keyed only on (bsz, num_kv_heads) so CUDA Graph capture stays valid
    num_splits = min(16, max(1, 64 // max(bsz * num_kv_heads, 1)))
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)

    if num_splits == 1:
        grid = (bsz, num_kv_heads)
        _paged_decode_attn_gqa_kernel[grid](
            q,
            k_cache,
            v_cache,
            ks_buf,
            vs_buf,
            block_tables,
            context_lens,
            out,
            scale,
            q.stride(0),
            q.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            ks_buf.stride(0),
            ks_buf.stride(1),
            ks_buf.stride(2),
            vs_buf.stride(0),
            vs_buf.stride(1),
            vs_buf.stride(2),
            block_tables.stride(0),
            block_tables.stride(1),
            context_lens.stride(0),
            out.stride(0),
            out.stride(1),
            NUM_KV_GROUPS=num_kv_groups,
            BLOCK_G=block_g,
            BLOCK_SIZE=block_size,
            BLOCK_S=block_s,
            HEAD_DIM=head_dim,
            BLOCK_D=block_d,
            KV_QUANT_MODE=kv_mode,
        )
        return out

    mid_acc = torch.empty(
        (bsz, num_q_heads, num_splits, head_dim), dtype=torch.float32, device=q.device
    )
    mid_m = torch.empty((bsz, num_q_heads, num_splits), dtype=torch.float32, device=q.device)
    mid_l = torch.empty((bsz, num_q_heads, num_splits), dtype=torch.float32, device=q.device)

    grid_stage1 = (bsz, num_kv_heads, num_splits)
    _paged_decode_attn_splitk_kernel[grid_stage1](
        q,
        k_cache,
        v_cache,
        ks_buf,
        vs_buf,
        block_tables,
        context_lens,
        mid_acc,
        mid_m,
        mid_l,
        scale,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        ks_buf.stride(0),
        ks_buf.stride(1),
        ks_buf.stride(2),
        vs_buf.stride(0),
        vs_buf.stride(1),
        vs_buf.stride(2),
        block_tables.stride(0),
        block_tables.stride(1),
        context_lens.stride(0),
        mid_acc.stride(0),
        mid_acc.stride(1),
        mid_acc.stride(2),
        mid_m.stride(0),
        mid_m.stride(1),
        mid_m.stride(2),
        mid_l.stride(0),
        mid_l.stride(1),
        mid_l.stride(2),
        NUM_KV_GROUPS=num_kv_groups,
        NUM_SPLITS=num_splits,
        BLOCK_G=block_g,
        BLOCK_SIZE=block_size,
        BLOCK_S=block_s,
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
        KV_QUANT_MODE=kv_mode,
    )

    block_splits = triton.next_power_of_2(num_splits)
    grid_stage2 = (bsz, num_q_heads)
    _paged_decode_attn_reduce_kernel[grid_stage2](
        mid_acc,
        mid_m,
        mid_l,
        out,
        mid_acc.stride(0),
        mid_acc.stride(1),
        mid_acc.stride(2),
        mid_m.stride(0),
        mid_m.stride(1),
        mid_m.stride(2),
        mid_l.stride(0),
        mid_l.stride(1),
        mid_l.stride(2),
        out.stride(0),
        out.stride(1),
        NUM_SPLITS=num_splits,
        BLOCK_SPLITS=block_splits,
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
    )
    return out


def paged_prefill_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    q_starts: torch.Tensor,
    kv_lens: torch.Tensor,
    start_positions: torch.Tensor,
    block_tables: torch.Tensor,
    max_q_len: int,
    scale: float,
    use_triton: bool = True,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute batched ragged causal prefill attention directly over PagedKVCache blocks."""
    if not (use_triton and TRITON_AVAILABLE and q.is_cuda):
        return paged_prefill_attention_ref(
            q,
            k_cache,
            v_cache,
            q_starts,
            kv_lens,
            start_positions,
            block_tables,
            max_q_len,
            scale,
            k_scales=k_scales,
            v_scales=v_scales,
        )

    kv_mode = _kv_quant_mode(k_cache.dtype)
    if v_cache.dtype != k_cache.dtype:
        raise ValueError(f"k_cache.dtype ({k_cache.dtype}) != v_cache.dtype ({v_cache.dtype})")
    _validate_kv_scales(kv_mode, k_cache, v_cache, k_scales, v_scales)
    if kv_mode == 1:
        check_fp8_triton_support(q.device)

    num_seqs = int(kv_lens.numel())
    if q.shape[0] == 0 or num_seqs == 0 or max_q_len <= 0:
        return torch.empty_like(q)

    if q.stride(-1) != 1:
        q = q.contiguous()

    num_q_heads = q.shape[1]
    head_dim = q.shape[2]
    num_kv_heads = k_cache.shape[1]
    block_size = k_cache.shape[2]
    num_kv_groups = num_q_heads // num_kv_heads
    block_m = 32
    block_s = max(16, triton.next_power_of_2(block_size))
    block_d = max(16, triton.next_power_of_2(head_dim))

    ks_buf = k_scales if k_scales is not None else k_cache
    vs_buf = v_scales if v_scales is not None else v_cache

    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    grid = (triton.cdiv(max_q_len, block_m), num_seqs, num_q_heads)
    _paged_prefill_attn_kernel[grid](
        q,
        k_cache,
        v_cache,
        ks_buf,
        vs_buf,
        q_starts,
        kv_lens,
        start_positions,
        block_tables,
        out,
        scale,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        ks_buf.stride(0),
        ks_buf.stride(1),
        ks_buf.stride(2),
        vs_buf.stride(0),
        vs_buf.stride(1),
        vs_buf.stride(2),
        q_starts.stride(0),
        kv_lens.stride(0),
        start_positions.stride(0),
        block_tables.stride(0),
        block_tables.stride(1),
        out.stride(0),
        out.stride(1),
        NUM_KV_GROUPS=num_kv_groups,
        BLOCK_M=block_m,
        BLOCK_SIZE=block_size,
        BLOCK_S=block_s,
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
        KV_QUANT_MODE=kv_mode,
    )
    return out
