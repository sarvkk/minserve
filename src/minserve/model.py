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
from minserve.kernels.paged_ops import fused_rope_and_kv_write, paged_decode_attention
from minserve.kv_cache import ContiguousKVCache, PagedKVCache, SlotKVCache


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


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_f32 = x.to(torch.float32)
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * inv_rms).to(input_dtype) * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, rope_theta: float = 1_000_000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (
            rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self, position_ids: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: (B, S)
        # inv_freq: (D/2,)
        inv_freq: torch.Tensor = self.inv_freq  # type: ignore[assignment]
        freqs = position_ids.to(torch.float32).unsqueeze(-1) * inv_freq.view(1, 1, -1)
        emb = torch.cat((freqs, freqs), dim=-1)  # (B, S, D)
        return emb.cos().to(dtype), emb.sin().to(dtype)

    def forward_1d(
        self, position_ids: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: (T,)
        inv_freq: torch.Tensor = self.inv_freq  # type: ignore[assignment]
        freqs = position_ids.to(torch.float32).unsqueeze(-1) * inv_freq.view(1, -1)
        emb = torch.cat((freqs, freqs), dim=-1)  # (T, D)
        return emb.cos().to(dtype), emb.sin().to(dtype)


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

        self.q_proj = nn.Linear(
            config.hidden_size,
            self.num_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim,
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

        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)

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
        return self.o_proj(attn_out)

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
        q = self.q_proj(x).view(total_tokens, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(total_tokens, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(total_tokens, self.num_kv_heads, self.head_dim)

        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)

        q, k = apply_rope_1d(q, k, cos, sin)

        attn_packed = torch.empty(
            (total_tokens, self.num_heads * self.head_dim), dtype=q.dtype, device=q.device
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

        return self.o_proj(attn_packed)

    def forward_paged(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: PagedKVCache,
        meta: PagedBatchMetadata,
    ) -> torch.Tensor:
        """Packed paged attention: fused RoPE+KV write, batched paged decode, chunked prefill."""
        total_tokens = x.shape[0]
        q = self.q_proj(x).view(total_tokens, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(total_tokens, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(total_tokens, self.num_kv_heads, self.head_dim)

        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)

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
        )

        attn_packed = torch.empty(
            (total_tokens, self.num_heads * self.head_dim), dtype=q.dtype, device=q.device
        )
        use_gqa = self.num_kv_heads != self.num_heads

        n_dec = meta.num_decode_seqs
        if n_dec > 0:
            assert meta.decode_block_tables is not None and meta.decode_context_lens is not None
            dec_out = paged_decode_attention(
                q=q[:n_dec],
                k_cache=kv_cache.k_cache[self.layer_idx],
                v_cache=kv_cache.v_cache[self.layer_idx],
                block_tables=meta.decode_block_tables,
                context_lens=meta.decode_context_lens,
                scale=1.0 / math.sqrt(self.head_dim),
                use_triton=meta.use_triton,
            )
            attn_packed[:n_dec] = dec_out.reshape(n_dec, -1)

        offset = n_dec
        for block_ids, q_len, start_pos in zip(
            meta.prefill_block_tables,
            meta.prefill_query_lens,
            meta.prefill_start_positions,
            strict=True,
        ):
            end = offset + q_len
            kv_len = start_pos + q_len
            q_i = q[offset:end].transpose(0, 1).unsqueeze(0)
            k_full, v_full = kv_cache.gather_sequence_kv(self.layer_idx, block_ids, kv_len)
            k_i = k_full.unsqueeze(0)
            v_i = v_full.unsqueeze(0)

            if start_pos == 0 and kv_len == q_len:
                out_i = F.scaled_dot_product_attention(
                    q_i, k_i, v_i, is_causal=True, enable_gqa=use_gqa
                )
            else:
                mask = _build_chunked_causal_mask(q_len, kv_len, start_pos, q.device)
                out_i = F.scaled_dot_product_attention(
                    q_i, k_i, v_i, attn_mask=mask, is_causal=False, enable_gqa=use_gqa
                )

            attn_packed[offset:end] = out_i[0].transpose(0, 1).contiguous().view(q_len, -1)
            offset = end

        return self.o_proj(attn_packed)


class SwiGLUMLP(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class QwenDecoderLayer(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = QwenAttention(config, layer_idx=layer_idx)
        self.mlp = SwiGLUMLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: ContiguousKVCache | None = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        x = x + self.self_attn(
            self.input_layernorm(x),
            cos=cos,
            sin=sin,
            kv_cache=kv_cache,
            start_pos=start_pos,
        )
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x

    def forward_batch(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: SlotKVCache,
        meta: BatchMetadata,
    ) -> torch.Tensor:
        x = x + self.self_attn.forward_batch(
            self.input_layernorm(x),
            cos=cos,
            sin=sin,
            kv_cache=kv_cache,
            meta=meta,
        )
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x

    def forward_paged(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: PagedKVCache,
        meta: PagedBatchMetadata,
    ) -> torch.Tensor:
        x = x + self.self_attn.forward_paged(
            self.input_layernorm(x),
            cos=cos,
            sin=sin,
            kv_cache=kv_cache,
            meta=meta,
        )
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class QwenModel(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [QwenDecoderLayer(config, layer_idx=i) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(config.resolved_head_dim, rope_theta=config.rope_theta)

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

        for layer in self.layers:
            hidden = layer(hidden, cos=cos, sin=sin, kv_cache=kv_cache, start_pos=start_pos)

        return self.norm(hidden)

    def forward_batch(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        kv_cache: SlotKVCache,
        meta: BatchMetadata,
    ) -> torch.Tensor:
        hidden = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb.forward_1d(position_ids, dtype=hidden.dtype)
        for layer in self.layers:
            hidden = layer.forward_batch(
                hidden, cos=cos, sin=sin, kv_cache=kv_cache, meta=meta
            )
        return self.norm(hidden)

    def forward_paged(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        kv_cache: PagedKVCache,
        meta: PagedBatchMetadata,
    ) -> torch.Tensor:
        hidden = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb.forward_1d(position_ids, dtype=hidden.dtype)
        for layer in self.layers:
            hidden = layer.forward_paged(
                hidden, cos=cos, sin=sin, kv_cache=kv_cache, meta=meta
            )
        return self.norm(hidden)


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
        if not meta.sample_indices:
            return hidden.new_empty((0, self.config.vocab_size))
        idx = torch.tensor(meta.sample_indices, dtype=torch.long, device=hidden.device)
        return self.lm_head(hidden.index_select(0, idx))

    def load_hf_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Load a HuggingFace-formatted state dict with strict key checking."""
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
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

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_dir: str | Path,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ) -> QwenForCausalLM:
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
        return model.to(device=device, dtype=dtype).eval()
