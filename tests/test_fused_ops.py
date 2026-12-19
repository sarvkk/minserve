from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from minserve.config import ModelConfig
from minserve.cudagraph import CUDAGraphRunner
from minserve.kernels import (
    fused_add_rms_norm,
    fused_add_rms_norm_ref,
    fused_silu_mul,
    fused_silu_mul_ref,
    paged_prefill_attention,
    paged_prefill_attention_ref,
    rms_norm,
    rms_norm_ref,
)
from minserve.kv_cache import PagedKVCache
from minserve.model import QwenForCausalLM, RotaryEmbedding
from minserve.sampler import SamplingParams, logits_to_probs, sample_batch


def _naive_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.to(torch.float32)
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv).to(x.dtype) * w


@pytest.mark.parametrize("shape", [(7, 64), (3, 5, 16), (0, 64)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rms_norm_and_fused_add_rms_norm_ref(
    shape: tuple[int, ...],
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(0)
    dim = shape[-1]
    x = torch.randn(shape, dtype=dtype)
    r = torch.randn(shape, dtype=dtype)
    w = torch.randn(dim, dtype=dtype)
    eps = 1e-6

    out = rms_norm_ref(x, w, eps)
    ref = _naive_rms_norm(x, w, eps)
    assert out.shape == shape
    assert out.dtype == dtype
    if x.numel() > 0:
        assert torch.equal(out, ref)

    r_copy = r.clone()
    normed, new_res = fused_add_rms_norm_ref(x, r, w, eps)
    expected_res = x + r
    expected_normed = _naive_rms_norm(expected_res, w, eps)
    assert torch.equal(r, r_copy)  # Pure (non-mutating)
    assert normed.shape == shape and new_res.shape == shape
    assert normed.dtype == dtype and new_res.dtype == dtype
    if x.numel() > 0:
        assert torch.equal(new_res, expected_res)
        assert torch.equal(normed, expected_normed)


@pytest.mark.parametrize("shape", [(1, 128), (5, 3, 64), (0, 32)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_silu_mul_ref(shape: tuple[int, ...], dtype: torch.dtype) -> None:
    torch.manual_seed(1)
    gu = torch.randn(shape, dtype=dtype)
    out = fused_silu_mul_ref(gu)
    g, u = gu.chunk(2, dim=-1)
    expected = F.silu(g) * u
    assert out.shape == (*shape[:-1], shape[-1] // 2)
    assert out.dtype == dtype
    if gu.numel() > 0:
        assert torch.equal(out, expected)


@pytest.mark.parametrize("h_q,h_kv,head_dim", [(16, 2, 128), (32, 8, 128)])
def test_paged_prefill_attention_ref_ragged_and_chunked(
    h_q: int, h_kv: int, head_dim: int
) -> None:
    torch.manual_seed(42)
    block_size = 16
    # Mix full prefill (start_pos=0), chunked prefill (start_pos > 0), and radix-prefix hit
    specs = [
        (0, 23),    # full prefill, non-multiple of block_size
        (16, 19),   # chunked/prefix hit crossing block boundary
        (32, 41),   # multi-tile query (> BLOCK_M=32) with warm prefix
    ]
    total_blks = sum((sp + ql + block_size - 1) // block_size for sp, ql in specs) + 4
    cache = PagedKVCache(
        num_layers=1,
        num_blocks=total_blks,
        num_kv_heads=h_kv,
        block_size=block_size,
        head_dim=head_dim,
        dtype=torch.float32,
        device="cpu",
    )
    perm = torch.randperm(total_blks).tolist()
    cursor = 0

    q_chunks: list[torch.Tensor] = []
    q_starts_list = [0]
    kv_lens_list: list[int] = []
    start_pos_list: list[int] = []
    bt_rows: list[list[int]] = []
    expected_chunks: list[torch.Tensor] = []
    scale = 1.0 / math.sqrt(head_dim)

    for start_pos, q_len in specs:
        kv_len = start_pos + q_len
        n_blks = (kv_len + block_size - 1) // block_size
        blks = perm[cursor : cursor + n_blks]
        cursor += n_blks

        k_seq = torch.randn((kv_len, h_kv, head_dim))
        v_seq = torch.randn((kv_len, h_kv, head_dim))
        slots = torch.tensor(
            [blks[pos // block_size] * block_size + (pos % block_size) for pos in range(kv_len)],
            dtype=torch.long,
        )
        cache.write_tokens(0, k_seq, v_seq, slots)

        q_i = torch.randn((q_len, h_q, head_dim))
        q_chunks.append(q_i)
        q_starts_list.append(q_starts_list[-1] + q_len)
        kv_lens_list.append(kv_len)
        start_pos_list.append(start_pos)
        bt_rows.append(blks)

        # Ground-truth contiguous SDPA
        q_pos = torch.arange(start_pos, start_pos + q_len).unsqueeze(1)
        k_pos = torch.arange(0, kv_len).unsqueeze(0)
        mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)
        out_i = F.scaled_dot_product_attention(
            q_i.transpose(0, 1).unsqueeze(0),
            k_seq.transpose(0, 1).unsqueeze(0),
            v_seq.transpose(0, 1).unsqueeze(0),
            attn_mask=mask,
            is_causal=False,
            scale=scale,
            enable_gqa=(h_q != h_kv),
        )
        expected_chunks.append(out_i[0].transpose(0, 1))

    max_blks = max(len(r) for r in bt_rows)
    bt_tensor = torch.tensor(
        [r + [0] * (max_blks - len(r)) for r in bt_rows], dtype=torch.int32
    )
    out = paged_prefill_attention_ref(
        q=torch.cat(q_chunks, dim=0),
        k_cache=cache.k_cache[0],
        v_cache=cache.v_cache[0],
        q_starts=torch.tensor(q_starts_list, dtype=torch.int32),
        kv_lens=torch.tensor(kv_lens_list, dtype=torch.int32),
        start_positions=torch.tensor(start_pos_list, dtype=torch.int32),
        block_tables=bt_tensor,
        max_q_len=max(ql for _, ql in specs),
        scale=scale,
    )
    expected = torch.cat(expected_chunks, dim=0)
    assert torch.allclose(out, expected, atol=1e-5, rtol=1e-5)


def test_sample_batch_modes_and_top_k_top_p() -> None:
    torch.manual_seed(9)
    logits = torch.randn((5, 128), dtype=torch.float32)

    # Empty
    assert sample_batch(logits[:0], []) == []

    # All greedy
    greedy = [SamplingParams(temperature=0.0) for _ in range(5)]
    assert sample_batch(logits, greedy) == torch.argmax(logits, dim=-1).tolist()

    # Uniform stochastic matches single batched sample_next_token
    stoch = SamplingParams(temperature=0.8, top_k=16, top_p=0.9)
    g1 = torch.Generator().manual_seed(123)
    g2 = torch.Generator().manual_seed(123)
    got_batch = sample_batch(logits, [stoch] * 5, generator=g1)
    expected_probs = logits_to_probs(logits, stoch)
    expected_ids = (
        torch.multinomial(expected_probs, num_samples=1, generator=g2).squeeze(-1).tolist()
    )
    assert got_batch == expected_ids

    # Heterogeneous params (greedy + stochastic mix)
    mixed = [
        SamplingParams(temperature=0.0),
        SamplingParams(temperature=0.7, top_k=8, top_p=0.85),
        SamplingParams(temperature=0.0),
        SamplingParams(temperature=1.0, top_p=0.9),
        SamplingParams(temperature=0.0),
    ]
    out_mixed = sample_batch(logits, mixed, generator=torch.Generator().manual_seed(7))
    assert len(out_mixed) == 5
    argm = torch.argmax(logits, dim=-1).tolist()
    for idx in (0, 2, 4):
        assert out_mixed[idx] == argm[idx]

    # Verify top_k + top_p fast path matches naive sequential top_k -> full sort top_p
    row = logits[0:1]
    fast_probs = logits_to_probs(row, SamplingParams(temperature=0.8, top_k=12, top_p=0.85))
    scaled = row.to(torch.float32) / 0.8
    top_vals, _ = torch.topk(scaled, k=12, dim=-1)
    cutoff = top_vals[..., -1:].expand_as(scaled)
    scaled = torch.where(scaled < cutoff, torch.full_like(scaled, float("-inf")), scaled)
    sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
    sorted_probs = torch.softmax(sorted_logits, dim=-1)
    cum_probs = torch.cumsum(sorted_probs, dim=-1)
    remove_mask = (cum_probs - sorted_probs) > 0.85
    sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
    naive_probs = torch.softmax(
        torch.full_like(scaled, float("-inf")).scatter(-1, sorted_idx, sorted_logits), dim=-1
    )
    assert torch.allclose(fast_probs, naive_probs, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("qwen3", [False, True])
def test_load_hf_state_dict_unpacked_and_packed(qwen3: bool) -> None:
    torch.manual_seed(5)
    cfg = ModelConfig.tiny(qwen3=qwen3)
    ref_model = QwenForCausalLM(cfg).eval()
    packed_sd = {k: v.clone() for k, v in ref_model.state_dict().items()}

    # Build equivalent unpacked HF dict
    unpacked_sd: dict[str, torch.Tensor] = {}
    q_size = cfg.num_attention_heads * cfg.resolved_head_dim
    kv_size = cfg.num_key_value_heads * cfg.resolved_head_dim
    for k, v in packed_sd.items():
        if k.endswith(".qkv_proj.weight") or k.endswith(".qkv_proj.bias"):
            prefix, suffix = k.rsplit(".qkv_proj.", 1)
            q, kk, vv = v.split([q_size, kv_size, kv_size], dim=0)
            unpacked_sd[f"{prefix}.q_proj.{suffix}"] = q.clone()
            unpacked_sd[f"{prefix}.k_proj.{suffix}"] = kk.clone()
            unpacked_sd[f"{prefix}.v_proj.{suffix}"] = vv.clone()
        elif k.endswith(".gate_up_proj.weight"):
            prefix = k.removesuffix(".gate_up_proj.weight")
            g, u = v.chunk(2, dim=0)
            unpacked_sd[f"{prefix}.gate_proj.weight"] = g.clone()
            unpacked_sd[f"{prefix}.up_proj.weight"] = u.clone()
        else:
            unpacked_sd[k] = v.clone()

    m_unpacked = QwenForCausalLM(cfg).eval()
    m_unpacked.load_hf_state_dict(unpacked_sd)
    m_packed = QwenForCausalLM(cfg).eval()
    m_packed.load_hf_state_dict(packed_sd)

    x = torch.tensor([[1, 5, 9, 13]], dtype=torch.long)
    with torch.inference_mode():
        y_ref = ref_model(x)
        y_unp = m_unpacked(x)
        y_pak = m_packed(x)
    assert torch.equal(y_ref, y_unp)
    assert torch.equal(y_ref, y_pak)

    # Partial q_proj without k_proj/v_proj must still fail strict validation
    bad_sd = dict(unpacked_sd)
    bad_sd.pop("model.layers.0.self_attn.k_proj.weight")
    with pytest.raises(ValueError, match="State dict mismatch"):
        QwenForCausalLM(cfg).load_hf_state_dict(bad_sd)


def test_public_cpu_wrappers_and_empty_dim_guards() -> None:
    torch.manual_seed(11)
    x = torch.randn((3, 16), dtype=torch.float32)
    r = torch.randn((3, 16), dtype=torch.float32)
    w = torch.randn((16,), dtype=torch.float32)
    assert torch.equal(rms_norm(x, w, 1e-6), rms_norm_ref(x, w, 1e-6))
    n1, r1 = fused_add_rms_norm(x, r, w, 1e-6)
    n2, r2 = fused_add_rms_norm_ref(x, r, w, 1e-6)
    assert torch.equal(n1, n2) and torch.equal(r1, r2)
    gu = torch.randn((3, 32), dtype=torch.float32)
    assert torch.equal(fused_silu_mul(gu), fused_silu_mul_ref(gu))
    assert fused_silu_mul(torch.empty((4, 0))).shape == (4, 0)

    cache = PagedKVCache(
        num_layers=1,
        num_blocks=2,
        num_kv_heads=2,
        block_size=4,
        head_dim=8,
        dtype=torch.float32,
        device="cpu",
    )
    q = torch.randn((3, 4, 8))
    qs = torch.tensor([0, 3], dtype=torch.int32)
    kvl = torch.tensor([3], dtype=torch.int32)
    sps = torch.tensor([0], dtype=torch.int32)
    bt = torch.tensor([[0]], dtype=torch.int32)
    out_wrap = paged_prefill_attention(
        q, cache.k_cache[0], cache.v_cache[0], qs, kvl, sps, bt, 3, 0.5
    )
    out_ref = paged_prefill_attention_ref(
        q, cache.k_cache[0], cache.v_cache[0], qs, kvl, sps, bt, 3, 0.5
    )
    assert torch.equal(out_wrap, out_ref)


def test_cudagraph_replay_from_lists_and_rotary_ensure_cache() -> None:
    torch.manual_seed(17)
    cfg = ModelConfig.tiny(qwen3=False)
    model = QwenForCausalLM(cfg).eval()
    kv = PagedKVCache.from_config(
        cfg, num_blocks=8, block_size=4, dtype=torch.float32, device="cpu"
    )
    runner = CUDAGraphRunner(model, kv, max_model_len=16, batch_sizes=(1, 2, 4), use_triton=False)

    # Active batch 2 padded to bucket 4, including ragged block tables
    inp = [5, 9]
    pos = [1, 4]
    slots = [1, 8]
    bts = [[0], [1, 2]]
    ctxs = [2, 5]
    out_lists = runner.replay_from_lists(inp, pos, slots, bts, ctxs)
    out_tensors = runner.replay(
        torch.tensor(inp, dtype=torch.long),
        torch.tensor(pos, dtype=torch.long),
        torch.tensor(slots, dtype=torch.int32),
        torch.tensor([[0, 0], [1, 2]], dtype=torch.int32),
        torch.tensor(ctxs, dtype=torch.int32),
    )
    assert out_lists.shape == (2, cfg.vocab_size)
    assert torch.equal(out_lists, out_tensors)

    # Growing RotaryEmbedding beyond initial length preserves dtype/device and avoids OOB
    rope = RotaryEmbedding(head_dim=16, rope_theta=10_000.0, max_position_embeddings=8)
    rope.ensure_cache(32)
    assert rope.cos_cache.shape == (32, 16)
    assert rope.sin_cache.shape == (32, 16)
    cos, sin = rope.forward_1d(torch.tensor([0, 31], dtype=torch.long), dtype=torch.float32)
    assert cos.shape == (2, 16) and sin.shape == (2, 16)
    assert torch.isfinite(cos).all() and torch.isfinite(sin).all()
