from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from minserve.config import ModelConfig
from minserve.kernels.fused_ops import fused_add_rms_norm, fused_silu_mul, rms_norm
from minserve.kernels.paged_ops import (
    fused_rope_and_kv_write,
    paged_decode_attention,
    paged_prefill_attention,
)
from minserve.kernels.w4a16_ops import W4A16Linear
from minserve.kv_cache import ContiguousKVCache, PagedKVCache, SlotKVCache


def _apply_linear(module: nn.Module, x: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
    if isinstance(module, W4A16Linear):
        return module(x, use_triton=use_triton)
    return module(x)


@dataclass(frozen=True)
class BatchMetadata:
    """Describes a packed ragged batch of mixed decode and (chunked) prefill tokens."""

    slot_ids: tuple[int, ...]
    query_lens: tuple[int, ...]
    start_positions: tuple[int, ...]
    sample_indices: tuple[int, ...]


@dataclass(frozen=True)
class PagedBatchMetadata:
    """Describes a packed ragged batch backed by PagedKVCache (decodes first, then prefills)."""

    slot_mapping: torch.Tensor
    num_decode_seqs: int
    decode_block_tables: torch.Tensor | None
    decode_context_lens: torch.Tensor | None
    prefill_query_lens: tuple[int, ...]
    prefill_start_positions: tuple[int, ...]
    prefill_block_tables: tuple[tuple[int, ...], ...]
    sample_indices: tuple[int, ...]
    use_triton: bool = True
    sample_all_tokens: bool = False
    prefill_q_starts: torch.Tensor | None = None
    prefill_kv_lens: torch.Tensor | None = None
    prefill_start_pos_tensor: torch.Tensor | None = None
    prefill_block_tables_tensor: torch.Tensor | None = None
    prefill_max_q_len: int = 0
    sample_indices_tensor: torch.Tensor | None = None


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
        return rms_norm(x, self.weight, self.eps, use_triton=use_triton)


class RotaryEmbedding(nn.Module):
    def __init__(
        self,
        head_dim: int,
        rope_theta: float = 1_000_000.0,
        max_position_embeddings: int = 32_768,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self._build_cache(max_position_embeddings, device=torch.device("cpu"), dtype=torch.float32)

    def _build_cache(self, max_pos: int, device: torch.device, dtype: torch.dtype) -> None:
        dim_idx = torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (self.rope_theta ** (dim_idx / self.head_dim))
        positions = torch.arange(max_pos, dtype=torch.float32, device=device)
        freqs = positions.unsqueeze(-1) * inv_freq.view(1, -1)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cache", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_cache", emb.sin().to(dtype), persistent=False)

    def ensure_cache(self, max_pos: int) -> None:
        """Grow cos/sin cache if max_pos exceeds current length, keeping device and dtype."""
        cos_cache: torch.Tensor = self.cos_cache  # type: ignore[assignment]
        if max_pos > cos_cache.shape[0]:
            self._build_cache(max_pos, device=cos_cache.device, dtype=cos_cache.dtype)

    def _ensure_cache(self, max_pos: int, device: torch.device, dtype: torch.dtype) -> None:
        cos_cache: torch.Tensor = self.cos_cache  # type: ignore[assignment]
        if max_pos > cos_cache.shape[0] or cos_cache.device != device:
            new_len = max(max_pos, int(cos_cache.shape[0]))
            self._build_cache(new_len, device=device, dtype=dtype)

    def forward(
        self, position_ids: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: (B, S)
        max_pos = int(position_ids.max().item()) + 1 if position_ids.numel() > 0 else 0
        self._ensure_cache(max_pos, position_ids.device, dtype)
        cos_cache: torch.Tensor = self.cos_cache  # type: ignore[assignment]
        sin_cache: torch.Tensor = self.sin_cache  # type: ignore[assignment]
        cos = F.embedding(position_ids, cos_cache)
        sin = F.embedding(position_ids, sin_cache)
        if cos.dtype != dtype:
            cos = cos.to(dtype)
            sin = sin.to(dtype)
        return cos, sin

    def forward_1d(
        self, position_ids: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: (T,); zero host sync so CUDA Graph capture stays valid
        cos_cache: torch.Tensor = self.cos_cache  # type: ignore[assignment]
        sin_cache: torch.Tensor = self.sin_cache  # type: ignore[assignment]
        cos = cos_cache.index_select(0, position_ids)
        sin = sin_cache.index_select(0, position_ids)
        if cos.dtype != dtype:
            cos = cos.to(dtype)
            sin = sin.to(dtype)
        return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: (B, H, S, D); cos, sin: (B, S, D) -> broadcast across heads
    cos_b = cos.unsqueeze(1)
    sin_b = sin.unsqueeze(1)
    q_rot = (q * cos_b) + (_rotate_half(q) * sin_b)
    k_rot = (k * cos_b) + (_rotate_half(k) * sin_b)
    return q_rot, k_rot


def apply_rope_1d(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: (T, H, D); cos, sin: (T, D) -> broadcast across heads
    cos_b = cos.unsqueeze(1)
    sin_b = sin.unsqueeze(1)
    q_rot = (q * cos_b) + (_rotate_half(q) * sin_b)
    k_rot = (k * cos_b) + (_rotate_half(k) * sin_b)
    return q_rot, k_rot


def _build_chunked_causal_mask(
    q_len: int,
    kv_len: int,
    start_pos: int,
    device: torch.device,
) -> torch.Tensor:
    """Boolean causal mask of shape (1, 1, q_len, kv_len) where True means attend."""
    q_pos = torch.arange(start_pos, start_pos + q_len, device=device).unsqueeze(1)
    k_pos = torch.arange(0, kv_len, device=device).unsqueeze(0)
    return (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)


class QwenAttention(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = config.num_kv_groups
        self.head_dim = config.resolved_head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        self.qkv_proj = nn.Linear(
            config.hidden_size,
            self.q_size + 2 * self.kv_size,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            self.q_size,
            config.hidden_size,
            bias=False,
        )

        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.qk_norm else None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: ContiguousKVCache | None = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        q, k, v = _apply_linear(self.qkv_proj, x).split(
            [self.q_size, self.kv_size, self.kv_size], dim=-1
        )
        q = q.view(bsz, seq_len, self.num_heads, self.head_dim)
        k = k.view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        v = v.view(bsz, seq_len, self.num_kv_heads, self.head_dim)

        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)

        q = q.transpose(1, 2)  # (B, H, S, D)
        k = k.transpose(1, 2)  # (B, H_kv, S, D)
        v = v.transpose(1, 2)  # (B, H_kv, S, D)

        q, k = apply_rope(q, k, cos, sin)

        if kv_cache is not None:
            k, v = kv_cache.update(self.layer_idx, k, v, start_pos=start_pos)

        kv_len = k.shape[2]
        use_gqa = self.num_kv_heads != self.num_heads

        if seq_len == 1:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, is_causal=False, enable_gqa=use_gqa
            )
        elif start_pos == 0 and kv_len == seq_len:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, enable_gqa=use_gqa
            )
        else:
            attn_mask = _build_chunked_causal_mask(seq_len, kv_len, start_pos, q.device)
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=False, enable_gqa=use_gqa
            )

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return _apply_linear(self.o_proj, attn_out)

    def forward_batch(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: SlotKVCache,
        meta: BatchMetadata,
    ) -> torch.Tensor:
        """Packed ragged attention for mixed decode + chunked prefill sequences.

        x: (total_tokens, hidden_size); cos, sin: (total_tokens, head_dim)
        """
        total_tokens = x.shape[0]
        q, k, v = _apply_linear(self.qkv_proj, x).split(
            [self.q_size, self.kv_size, self.kv_size], dim=-1
        )
        q = q.view(total_tokens, self.num_heads, self.head_dim)
        k = k.view(total_tokens, self.num_kv_heads, self.head_dim)
        v = v.view(total_tokens, self.num_kv_heads, self.head_dim)

        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)

        q, k = apply_rope_1d(q, k, cos, sin)

        attn_packed = torch.empty(
            (total_tokens, self.q_size), dtype=q.dtype, device=q.device
        )
        use_gqa = self.num_kv_heads != self.num_heads

        offset = 0
        for slot_id, q_len, start_pos in zip(
            meta.slot_ids, meta.query_lens, meta.start_positions, strict=True
        ):
            end = offset + q_len
            q_i = q[offset:end].transpose(0, 1).unsqueeze(0)  # (1, H_q, q_len, D)
            k_i = k[offset:end].transpose(0, 1)  # (H_kv, q_len, D)
            v_i = v[offset:end].transpose(0, 1)  # (H_kv, q_len, D)

            k_full, v_full = kv_cache.write_and_read(
                self.layer_idx, slot_id=slot_id, k=k_i, v=v_i, start_pos=start_pos
            )
            k_full = k_full.unsqueeze(0)  # (1, H_kv, kv_len, D)
            v_full = v_full.unsqueeze(0)
            kv_len = k_full.shape[2]

            if q_len == 1:
                out_i = F.scaled_dot_product_attention(
                    q_i, k_full, v_full, is_causal=False, enable_gqa=use_gqa
                )
            elif start_pos == 0 and kv_len == q_len:
                out_i = F.scaled_dot_product_attention(
                    q_i, k_full, v_full, is_causal=True, enable_gqa=use_gqa
                )
            else:
                mask = _build_chunked_causal_mask(q_len, kv_len, start_pos, q.device)
                out_i = F.scaled_dot_product_attention(
                    q_i, k_full, v_full, attn_mask=mask, is_causal=False, enable_gqa=use_gqa
                )

            attn_packed[offset:end] = out_i[0].transpose(0, 1).contiguous().view(q_len, -1)
            offset = end

        return _apply_linear(self.o_proj, attn_packed)

    def _run_prefill_attention(
        self,
        q_prefill: torch.Tensor,
        kv_cache: PagedKVCache,
        meta: PagedBatchMetadata,
        scale: float,
    ) -> torch.Tensor:
        if (
            meta.prefill_q_starts is not None
            and meta.prefill_kv_lens is not None
            and meta.prefill_start_pos_tensor is not None
            and meta.prefill_block_tables_tensor is not None
        ):
            q_starts = meta.prefill_q_starts
            kv_lens = meta.prefill_kv_lens
            start_positions = meta.prefill_start_pos_tensor
            block_tables_t = meta.prefill_block_tables_tensor
            max_q_len = meta.prefill_max_q_len
        else:
            q_starts_list = [0]
            kv_lens_list: list[int] = []
            for ql, sp in zip(
                meta.prefill_query_lens, meta.prefill_start_positions, strict=True
            ):
                q_starts_list.append(q_starts_list[-1] + ql)
                kv_lens_list.append(sp + ql)
            max_blks = max(len(bt) for bt in meta.prefill_block_tables)
            padded_bt = [list(bt) + [0] * (max_blks - len(bt)) for bt in meta.prefill_block_tables]
            q_starts = torch.tensor(q_starts_list, dtype=torch.int32, device=q_prefill.device)
            kv_lens = torch.tensor(kv_lens_list, dtype=torch.int32, device=q_prefill.device)
            start_positions = torch.tensor(
                list(meta.prefill_start_positions), dtype=torch.int32, device=q_prefill.device
            )
            block_tables_t = torch.tensor(padded_bt, dtype=torch.int32, device=q_prefill.device)
            max_q_len = max(meta.prefill_query_lens)

        k_scales = kv_cache.k_scales[self.layer_idx] if kv_cache.k_scales is not None else None
        v_scales = kv_cache.v_scales[self.layer_idx] if kv_cache.v_scales is not None else None
        return paged_prefill_attention(
            q=q_prefill,
            k_cache=kv_cache.k_cache[self.layer_idx],
            v_cache=kv_cache.v_cache[self.layer_idx],
            q_starts=q_starts,
            kv_lens=kv_lens,
            start_positions=start_positions,
            block_tables=block_tables_t,
            max_q_len=max_q_len,
            scale=scale,
            use_triton=meta.use_triton,
            k_scales=k_scales,
            v_scales=v_scales,
        )

    def forward_paged(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: PagedKVCache,
        meta: PagedBatchMetadata,
    ) -> torch.Tensor:
        """Packed paged attention: fused RoPE+KV write, batched paged decode & prefill."""
        total_tokens = x.shape[0]
        q, k, v = _apply_linear(self.qkv_proj, x, use_triton=meta.use_triton).split(
            [self.q_size, self.kv_size, self.kv_size], dim=-1
        )
        q = q.view(total_tokens, self.num_heads, self.head_dim)
        k = k.view(total_tokens, self.num_kv_heads, self.head_dim)
        v = v.view(total_tokens, self.num_kv_heads, self.head_dim)

        if self.q_norm is not None:
            q = self.q_norm(q, use_triton=meta.use_triton)
        if self.k_norm is not None:
            k = self.k_norm(k, use_triton=meta.use_triton)

        k_scales = kv_cache.k_scales[self.layer_idx] if kv_cache.k_scales is not None else None
        v_scales = kv_cache.v_scales[self.layer_idx] if kv_cache.v_scales is not None else None

        q = fused_rope_and_kv_write(
            q=q,
            k=k,
            v=v,
            cos=cos,
            sin=sin,
            k_cache=kv_cache.k_cache[self.layer_idx],
            v_cache=kv_cache.v_cache[self.layer_idx],
            slot_mapping=meta.slot_mapping,
            use_triton=meta.use_triton,
            k_scales=k_scales,
            v_scales=v_scales,
        )

        scale = 1.0 / math.sqrt(self.head_dim)
        n_dec = meta.num_decode_seqs
        has_prefill = bool(meta.prefill_query_lens)

        if n_dec > 0 and not has_prefill:
            assert meta.decode_block_tables is not None and meta.decode_context_lens is not None
            dec_out = paged_decode_attention(
                q=q,
                k_cache=kv_cache.k_cache[self.layer_idx],
                v_cache=kv_cache.v_cache[self.layer_idx],
                block_tables=meta.decode_block_tables,
                context_lens=meta.decode_context_lens,
                scale=scale,
                use_triton=meta.use_triton,
                k_scales=k_scales,
                v_scales=v_scales,
            )
            return _apply_linear(
                self.o_proj, dec_out.reshape(total_tokens, -1), use_triton=meta.use_triton
            )

        if n_dec == 0 and has_prefill:
            prefill_out = self._run_prefill_attention(q, kv_cache, meta, scale)
            return _apply_linear(
                self.o_proj, prefill_out.reshape(total_tokens, -1), use_triton=meta.use_triton
            )

        if n_dec == 0 and not has_prefill:
            return _apply_linear(
                self.o_proj, x.new_empty((0, self.q_size)), use_triton=meta.use_triton
            )

        assert meta.decode_block_tables is not None and meta.decode_context_lens is not None
        attn_packed = torch.empty((total_tokens, self.q_size), dtype=q.dtype, device=q.device)
        dec_out = paged_decode_attention(
            q=q[:n_dec],
            k_cache=kv_cache.k_cache[self.layer_idx],
            v_cache=kv_cache.v_cache[self.layer_idx],
            block_tables=meta.decode_block_tables,
            context_lens=meta.decode_context_lens,
            scale=scale,
            use_triton=meta.use_triton,
            k_scales=k_scales,
            v_scales=v_scales,
        )
        attn_packed[:n_dec] = dec_out.reshape(n_dec, -1)
        prefill_out = self._run_prefill_attention(q[n_dec:], kv_cache, meta, scale)
        attn_packed[n_dec:] = prefill_out.reshape(total_tokens - n_dec, -1)
        return _apply_linear(self.o_proj, attn_packed, use_triton=meta.use_triton)


class SwiGLUMLP(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate_up_proj = nn.Linear(
            config.hidden_size, 2 * config.intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
        gu = _apply_linear(self.gate_up_proj, x, use_triton=use_triton)
        act = fused_silu_mul(gu, use_triton=use_triton)
        return _apply_linear(self.down_proj, act, use_triton=use_triton)


class QwenDecoderLayer(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = QwenAttention(config, layer_idx=layer_idx)
        self.mlp = SwiGLUMLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden: torch.Tensor,
        residual: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: ContiguousKVCache | None = None,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden
            normed = self.input_layernorm(hidden)
        else:
            normed, residual = fused_add_rms_norm(
                hidden, residual, self.input_layernorm.weight, self.input_layernorm.eps
            )
        attn_out = self.self_attn(normed, cos=cos, sin=sin, kv_cache=kv_cache, start_pos=start_pos)
        normed_mlp, residual = fused_add_rms_norm(
            attn_out,
            residual,
            self.post_attention_layernorm.weight,
            self.post_attention_layernorm.eps,
        )
        hidden = self.mlp(normed_mlp)
        return hidden, residual

    def forward_batch(
        self,
        hidden: torch.Tensor,
        residual: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: SlotKVCache,
        meta: BatchMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden
            normed = self.input_layernorm(hidden)
        else:
            normed, residual = fused_add_rms_norm(
                hidden, residual, self.input_layernorm.weight, self.input_layernorm.eps
            )
        attn_out = self.self_attn.forward_batch(
            normed, cos=cos, sin=sin, kv_cache=kv_cache, meta=meta
        )
        normed_mlp, residual = fused_add_rms_norm(
            attn_out,
            residual,
            self.post_attention_layernorm.weight,
            self.post_attention_layernorm.eps,
        )
        hidden = self.mlp(normed_mlp)
        return hidden, residual

    def forward_paged(
        self,
        hidden: torch.Tensor,
        residual: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: PagedKVCache,
        meta: PagedBatchMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        use_triton = meta.use_triton
        if residual is None:
            residual = hidden
            normed = self.input_layernorm(hidden, use_triton=use_triton)
        else:
            normed, residual = fused_add_rms_norm(
                hidden,
                residual,
                self.input_layernorm.weight,
                self.input_layernorm.eps,
                use_triton=use_triton,
            )
        attn_out = self.self_attn.forward_paged(
            normed, cos=cos, sin=sin, kv_cache=kv_cache, meta=meta
        )
        normed_mlp, residual = fused_add_rms_norm(
            attn_out,
            residual,
            self.post_attention_layernorm.weight,
            self.post_attention_layernorm.eps,
            use_triton=use_triton,
        )
        hidden = self.mlp(normed_mlp, use_triton=use_triton)
        return hidden, residual


class QwenModel(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [QwenDecoderLayer(config, layer_idx=i) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(
            config.resolved_head_dim,
            rope_theta=config.rope_theta,
            max_position_embeddings=config.max_position_embeddings,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        kv_cache: ContiguousKVCache | None = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        if position_ids is None:
            position_ids = (
                torch.arange(start_pos, start_pos + seq_len, device=input_ids.device)
                .unsqueeze(0)
                .expand(bsz, -1)
            )

        hidden = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(position_ids, dtype=hidden.dtype)
        residual: torch.Tensor | None = None

        for layer in self.layers:
            hidden, residual = layer(
                hidden, residual, cos=cos, sin=sin, kv_cache=kv_cache, start_pos=start_pos
            )

        if residual is None:
            return self.norm(hidden)
        hidden, _ = fused_add_rms_norm(hidden, residual, self.norm.weight, self.norm.eps)
        return hidden

    def forward_batch(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        kv_cache: SlotKVCache,
        meta: BatchMetadata,
    ) -> torch.Tensor:
        hidden = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb.forward_1d(position_ids, dtype=hidden.dtype)
        residual: torch.Tensor | None = None
        for layer in self.layers:
            hidden, residual = layer.forward_batch(
                hidden, residual, cos=cos, sin=sin, kv_cache=kv_cache, meta=meta
            )
        if residual is None:
            return self.norm(hidden)
        hidden, _ = fused_add_rms_norm(hidden, residual, self.norm.weight, self.norm.eps)
        return hidden

    def forward_paged(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        kv_cache: PagedKVCache,
        meta: PagedBatchMetadata,
    ) -> torch.Tensor:
        hidden = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb.forward_1d(position_ids, dtype=hidden.dtype)
        residual: torch.Tensor | None = None
        for layer in self.layers:
            hidden, residual = layer.forward_paged(
                hidden, residual, cos=cos, sin=sin, kv_cache=kv_cache, meta=meta
            )
        if residual is None:
            return self.norm(hidden, use_triton=meta.use_triton)
        hidden, _ = fused_add_rms_norm(
            hidden,
            residual,
            self.norm.weight,
            self.norm.eps,
            use_triton=meta.use_triton,
        )
        return hidden


class QwenForCausalLM(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.model = QwenModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        kv_cache: ContiguousKVCache | None = None,
        start_pos: int = 0,
        last_token_only: bool = False,
    ) -> torch.Tensor:
        hidden = self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            kv_cache=kv_cache,
            start_pos=start_pos,
        )
        if last_token_only:
            hidden = hidden[:, -1:, :]
        return self.lm_head(hidden)

    def forward_batch(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        kv_cache: SlotKVCache,
        meta: BatchMetadata,
    ) -> torch.Tensor:
        """Packed forward returning logits of shape (len(meta.sample_indices), vocab_size)."""
        hidden = self.model.forward_batch(
            input_ids=input_ids,
            position_ids=position_ids,
            kv_cache=kv_cache,
            meta=meta,
        )
        if not meta.sample_indices:
            return hidden.new_empty((0, self.config.vocab_size))
        idx = torch.tensor(meta.sample_indices, dtype=torch.long, device=hidden.device)
        return self.lm_head(hidden.index_select(0, idx))

    def forward_paged(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        kv_cache: PagedKVCache,
        meta: PagedBatchMetadata,
    ) -> torch.Tensor:
        """Packed paged forward returning logits of shape (len(meta.sample_indices), vocab_size)."""
        hidden = self.model.forward_paged(
            input_ids=input_ids,
            position_ids=position_ids,
            kv_cache=kv_cache,
            meta=meta,
        )
        if meta.sample_all_tokens:
            return self.lm_head(hidden)
        if meta.sample_indices_tensor is not None:
            if meta.sample_indices_tensor.numel() == 0:
                return hidden.new_empty((0, self.config.vocab_size))
            return self.lm_head(hidden.index_select(0, meta.sample_indices_tensor))
        if not meta.sample_indices:
            return hidden.new_empty((0, self.config.vocab_size))
        idx = torch.tensor(meta.sample_indices, dtype=torch.long, device=hidden.device)
        return self.lm_head(hidden.index_select(0, idx))

    def _pack_state_dict(self, state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        packed = dict(state_dict)
        for i in range(self.config.num_hidden_layers):
            attn_prefix = f"model.layers.{i}.self_attn"
            for suffix in ("weight", "bias"):
                q_key = f"{attn_prefix}.q_proj.{suffix}"
                k_key = f"{attn_prefix}.k_proj.{suffix}"
                v_key = f"{attn_prefix}.v_proj.{suffix}"
                if q_key in packed and k_key in packed and v_key in packed:
                    packed[f"{attn_prefix}.qkv_proj.{suffix}"] = torch.cat(
                        [packed.pop(q_key), packed.pop(k_key), packed.pop(v_key)],
                        dim=0,
                    )

            mlp_prefix = f"model.layers.{i}.mlp"
            gate_key = f"{mlp_prefix}.gate_proj.weight"
            up_key = f"{mlp_prefix}.up_proj.weight"
            if gate_key in packed and up_key in packed:
                packed[f"{mlp_prefix}.gate_up_proj.weight"] = torch.cat(
                    [packed.pop(gate_key), packed.pop(up_key)],
                    dim=0,
                )
        return packed

    def load_hf_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Load a HuggingFace or already-packed state dict with strict key checking."""
        packed = self._pack_state_dict(state_dict)
        missing, unexpected = self.load_state_dict(packed, strict=False)
        if self.config.tie_word_embeddings:
            missing = [k for k in missing if k != "lm_head.weight"]
            self.lm_head.weight = self.model.embed_tokens.weight
        if missing or unexpected:
            raise ValueError(
                f"State dict mismatch — missing={missing}, unexpected={unexpected}"
            )

    def load_safetensors(self, model_dir: str | Path) -> None:
        """Load single-file or sharded HuggingFace safetensors directly into weights."""
        root = Path(model_dir)
        index_path = root / "model.safetensors.index.json"
        if index_path.exists():
            with index_path.open("r", encoding="utf-8") as f:
                weight_map: dict[str, str] = json.load(f)["weight_map"]
            shard_files = sorted({root / fname for fname in weight_map.values()})
        else:
            single = root / "model.safetensors"
            if not single.exists():
                raise FileNotFoundError(f"No safetensors weights found in {root}")
            shard_files = [single]

        loaded: dict[str, torch.Tensor] = {}
        for shard in shard_files:
            with safe_open(shard, framework="pt", device="cpu") as f:
                for key in f.keys():
                    loaded[key] = f.get_tensor(key)

        self.load_hf_state_dict(loaded)

    def quantize_w4a16(self, group_size: int = 128) -> QwenForCausalLM:
        """Replace transformer body linears with packed W4A16Linear (embeddings/lm_head float)."""
        has_cuda = False
        for layer in self.model.layers:
            assert isinstance(layer, QwenDecoderLayer)
            for parent, attr in (
                (layer.self_attn, "qkv_proj"),
                (layer.self_attn, "o_proj"),
                (layer.mlp, "gate_up_proj"),
                (layer.mlp, "down_proj"),
            ):
                mod = getattr(parent, attr)
                if isinstance(mod, nn.Linear):
                    if mod.weight.is_cuda:
                        has_cuda = True
                    setattr(parent, attr, W4A16Linear.from_linear(mod, group_size=group_size))
        if has_cuda:
            torch.cuda.empty_cache()
        return self

    def weight_memory_bytes(self) -> int:
        """Total resident weight bytes (deduped tied parameters + W4A16 packed buffers)."""
        seen: set[int] = set()
        total = 0
        for param in self.parameters():
            ptr = param.data_ptr()
            if ptr not in seen:
                seen.add(ptr)
                total += param.numel() * param.element_size()
        for mod in self.modules():
            if isinstance(mod, W4A16Linear):
                total += mod.weight_bytes()
        return total

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_dir: str | Path,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
        quantize: str | None = None,
        w4a16_group_size: int = 128,
    ) -> QwenForCausalLM:
        if quantize not in (None, "w4a16"):
            raise ValueError(f"Unsupported quantize={quantize!r}; expected None or 'w4a16'")

        local_path = Path(model_id_or_dir)
        if local_path.is_dir():
            model_dir = local_path
        else:
            from huggingface_hub import snapshot_download

            model_dir = Path(
                snapshot_download(
                    repo_id=str(model_id_or_dir),
                    allow_patterns=["*.json", "*.safetensors", "tokenizer*"],
                )
            )

        config = ModelConfig.from_json(model_dir / "config.json")
        model = cls(config)
        model.load_safetensors(model_dir)
        model = model.to(device=device, dtype=dtype).eval()
        if quantize == "w4a16":
            model.quantize_w4a16(group_size=w4a16_group_size)
        return model
