from __future__ import annotations

import pytest
import torch

from minserve.config import ModelConfig
from minserve.kv_cache import ContiguousKVCache
from minserve.model import QwenForCausalLM


def test_kv_cache_matches_uncached_step_by_step() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig.tiny(qwen3=False)
    model = QwenForCausalLM(cfg).eval()

    tokens = torch.tensor([[5, 11, 23, 47, 89, 13, 29, 61]], dtype=torch.long)
    with torch.inference_mode():
        full_logits = model(tokens)

        cache = ContiguousKVCache.from_config(
            cfg, batch_size=1, max_seq_len=32, dtype=torch.float32, device="cpu"
        )
        # Prefill first 4 tokens, then decode remaining 4 one by one
        prefill_logits = model(tokens[:, :4], kv_cache=cache, start_pos=0)
        cache.advance(4)
        step_logits = [prefill_logits]
        for pos in range(4, tokens.shape[1]):
            logit = model(tokens[:, pos : pos + 1], kv_cache=cache, start_pos=pos)
            cache.advance(1)
            step_logits.append(logit)
        cached_logits = torch.cat(step_logits, dim=1)

    max_diff = (full_logits - cached_logits).abs().max().item()
    assert max_diff < 1e-4, f"KV-cached decode diverged from full forward: max_diff={max_diff}"


def test_chunked_prefill_matches_single_prefill() -> None:
    torch.manual_seed(1)
    cfg = ModelConfig.tiny(qwen3=True)
    model = QwenForCausalLM(cfg).eval()

    tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]], dtype=torch.long)
    with torch.inference_mode():
        full_logits = model(tokens)

        cache = ContiguousKVCache.from_config(
            cfg, batch_size=1, max_seq_len=32, dtype=torch.float32, device="cpu"
        )
        chunks = [tokens[:, 0:4], tokens[:, 4:9], tokens[:, 9:12]]
        outs = []
        pos = 0
        for chunk in chunks:
            outs.append(model(chunk, kv_cache=cache, start_pos=pos))
            pos += chunk.shape[1]
            cache.advance(chunk.shape[1])
        chunked_logits = torch.cat(outs, dim=1)

    max_diff = (full_logits - chunked_logits).abs().max().item()
    assert max_diff < 1e-4, f"Chunked prefill mismatch: max_diff={max_diff}"


def test_kv_cache_overflow_raises() -> None:
    cfg = ModelConfig.tiny()
    cache = ContiguousKVCache.from_config(
        cfg, batch_size=1, max_seq_len=4, dtype=torch.float32, device="cpu"
    )
    k = torch.zeros((1, cfg.num_key_value_heads, 5, cfg.resolved_head_dim))
    v = torch.zeros_like(k)
    with pytest.raises(ValueError, match="KV cache overflow"):
        cache.update(0, k, v, start_pos=0)
