from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SamplingParams:
    max_new_tokens: int = 64
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    stop_token_ids: tuple[int, ...] = ()
    ignore_eos: bool = False


def logits_to_probs(logits: torch.Tensor, params: SamplingParams) -> torch.Tensor:
    """Convert raw logits of shape (..., V) to float32 sampling probabilities."""
    if params.temperature <= 0.0:
        probs = torch.zeros_like(logits, dtype=torch.float32)
        idx = torch.argmax(logits, dim=-1, keepdim=True)
        return probs.scatter_(-1, idx, 1.0)

    scaled = logits.to(torch.float32) / params.temperature

    if params.top_k > 0 and params.top_k < scaled.shape[-1]:
        top_vals, _ = torch.topk(scaled, k=params.top_k, dim=-1)
        cutoff = top_vals[..., -1:].expand_as(scaled)
        scaled = torch.where(scaled < cutoff, torch.full_like(scaled, float("-inf")), scaled)

    if 0.0 < params.top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        # Keep the first token that pushes cumulative probability over top_p
        remove_mask = (cum_probs - sorted_probs) > params.top_p
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        scaled = torch.full_like(scaled, float("-inf")).scatter(-1, sorted_idx, sorted_logits)

    return torch.softmax(scaled, dim=-1)


def sample_next_token(
    logits: torch.Tensor,
    params: SamplingParams,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample next token IDs from logits of shape (B, vocab_size). Returns (B, 1)."""
    if params.temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    probs = logits_to_probs(logits, params)
    return torch.multinomial(probs, num_samples=1, generator=generator)
