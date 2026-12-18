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


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def fused_rope_and_kv_write_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> torch.Tensor:
    """PyTorch reference for fused NeoX RoPE + scatter write to PagedKVCache.

    Shapes:
      q: (T, H_q, D), k: (T, H_kv, D), v: (T, H_kv, D)
      cos, sin: (T, D)
      k_cache, v_cache: (num_blocks, H_kv, block_size, D)
      slot_mapping: (T,)
    """
    if q.shape[0] == 0:
        return q.clone()

    cos_f = cos.to(torch.float32).unsqueeze(1)
    sin_f = sin.to(torch.float32).unsqueeze(1)
    q_f = q.to(torch.float32)
    k_f = k.to(torch.float32)
    q_rot = ((q_f * cos_f) + (_rotate_half(q_f) * sin_f)).to(q.dtype)
    k_rot = ((k_f * cos_f) + (_rotate_half(k_f) * sin_f)).to(k_cache.dtype)

    valid = slot_mapping >= 0
    if bool(valid.any()):
        block_size = k_cache.shape[2]
        slots = slot_mapping[valid].to(torch.long)
        block_ids = torch.div(slots, block_size, rounding_mode="floor")
        block_offs = slots % block_size
        k_cache[block_ids, :, block_offs, :] = k_rot[valid]
        v_cache[block_ids, :, block_offs, :] = v[valid].to(v_cache.dtype)
    return q_rot


def paged_decode_attention_ref(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """PyTorch reference for GQA-aware paged decode attention.

    Shapes:
      q: (B_dec, H_q, D)
      k_cache, v_cache: (num_blocks, H_kv, block_size, D)
      block_tables: (B_dec, max_num_blocks_per_seq)
      context_lens: (B_dec,)
    """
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
        sslot_t,
        NUM_KV_HEADS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_HALF_D: tl.constexpr,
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

                kc_base = k_cache_ptr + block_id * skc_b + head_idx * skc_h + block_off * skc_s
                tl.store(kc_base + offs, k_rot1.to(k_cache_ptr.dtype.element_ty), mask=mask)
                tl.store(
                    kc_base + HALF_D + offs, k_rot2.to(k_cache_ptr.dtype.element_ty), mask=mask
                )

                v_base = v_ptr + tok_idx * sv_t + head_idx * sv_h
                v1 = tl.load(v_base + offs, mask=mask, other=0.0)
                v2 = tl.load(v_base + HALF_D + offs, mask=mask, other=0.0)

                vc_base = v_cache_ptr + block_id * svc_b + head_idx * svc_h + block_off * svc_s
                tl.store(vc_base + offs, v1.to(v_cache_ptr.dtype.element_ty), mask=mask)
                tl.store(vc_base + HALF_D + offs, v2.to(v_cache_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _paged_decode_attn_kernel(
        q_ptr,
        k_cache_ptr,
        v_cache_ptr,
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
        sbt_b,
        sbt_k,
        sctx_b,
        so_b,
        so_h,
        NUM_KV_GROUPS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        BLOCK_S: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        seq_idx = tl.program_id(0)
        q_head_idx = tl.program_id(1)
        kv_head_idx = q_head_idx // NUM_KV_GROUPS

        ctx_len = tl.load(context_lens_ptr + seq_idx * sctx_b)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < HEAD_DIM
        s_offs = tl.arange(0, BLOCK_S)

        q_vec = tl.load(
            q_ptr + seq_idx * sq_b + q_head_idx * sq_h + d_offs,
            mask=d_mask,
            other=0.0,
        ).to(tl.float32)

        m_i = tl.zeros([1], dtype=tl.float32) - float("inf")
        l_i = tl.zeros([1], dtype=tl.float32)
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        num_blocks = (ctx_len + BLOCK_SIZE - 1) // BLOCK_SIZE
        for blk_idx in range(0, num_blocks):
            phys_block = tl.load(block_tables_ptr + seq_idx * sbt_b + blk_idx * sbt_k).to(tl.int64)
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

            k_blk = tl.load(k_ptrs, mask=kv_mask, other=0.0).to(tl.float32)
            v_blk = tl.load(v_ptrs, mask=kv_mask, other=0.0).to(tl.float32)

            scores = tl.sum(k_blk * q_vec[None, :], axis=1) * scale
            scores = tl.where(tok_mask, scores, -float("inf"))

            m_blk = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(scores - m_new)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v_blk, axis=0)
            m_i = m_new

        l_safe = tl.where(l_i > 0.0, l_i, 1.0)
        out_vec = (acc / l_safe).to(out_ptr.dtype.element_ty)
        tl.store(
            out_ptr + seq_idx * so_b + q_head_idx * so_h + d_offs,
            out_vec,
            mask=d_mask,
        )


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
) -> torch.Tensor:
    """Apply NeoX RoPE to (q, k) and write rotated k + v into PagedKVCache."""
    if not (use_triton and TRITON_AVAILABLE and q.is_cuda):
        return fused_rope_and_kv_write_ref(q, k, v, cos, sin, k_cache, v_cache, slot_mapping)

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
        slot_mapping.stride(0),
        NUM_KV_HEADS=num_kv_heads,
        BLOCK_SIZE=block_size,
        HALF_D=half_d,
        BLOCK_HALF_D=block_half_d,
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
) -> torch.Tensor:
    """Compute GQA-aware single-query decode attention over paged KV blocks."""
    if not (use_triton and TRITON_AVAILABLE and q.is_cuda):
        return paged_decode_attention_ref(q, k_cache, v_cache, block_tables, context_lens, scale)

    bsz, num_q_heads, head_dim = q.shape
    if bsz == 0:
        return torch.empty_like(q)

    if q.stride(-1) != 1:
        q = q.contiguous()

    num_kv_heads = k_cache.shape[1]
    block_size = k_cache.shape[2]
    num_kv_groups = num_q_heads // num_kv_heads
    block_s = max(2, triton.next_power_of_2(block_size))
    block_d = max(16, triton.next_power_of_2(head_dim))

    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    grid = (bsz, num_q_heads)
    _paged_decode_attn_kernel[grid](
        q,
        k_cache,
        v_cache,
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
        block_tables.stride(0),
        block_tables.stride(1),
        context_lens.stride(0),
        out.stride(0),
        out.stride(1),
        NUM_KV_GROUPS=num_kv_groups,
        BLOCK_SIZE=block_size,
        BLOCK_S=block_s,
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
    )
    return out
