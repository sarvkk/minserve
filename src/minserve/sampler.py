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


def _apply_top_p_sorted(
    sorted_logits: torch.Tensor,
    sorted_idx: torch.Tensor,
    template: torch.Tensor,
    top_p: float,
) -> torch.Tensor:
    sorted_probs = torch.softmax(sorted_logits, dim=-1)
    cum_probs = torch.cumsum(sorted_probs, dim=-1)
    # Keep the first token that pushes cumulative probability over top_p
    remove_mask = (cum_probs - sorted_probs) > top_p
    masked_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
    return torch.full_like(template, float("-inf")).scatter(-1, sorted_idx, masked_logits)


def logits_to_probs(logits: torch.Tensor, params: SamplingParams) -> torch.Tensor:
    """Convert raw logits of shape (..., V) to float32 sampling probabilities."""
    if params.temperature <= 0.0:
        probs = torch.zeros_like(logits, dtype=torch.float32)
        idx = torch.argmax(logits, dim=-1, keepdim=True)
        return probs.scatter_(-1, idx, 1.0)

    scaled = logits.to(torch.float32) / params.temperature
    has_top_k = params.top_k > 0 and params.top_k < scaled.shape[-1]
    has_top_p = 0.0 < params.top_p < 1.0

    if has_top_k and has_top_p:
        top_vals, top_idx = torch.topk(scaled, k=params.top_k, dim=-1, sorted=True)
        scaled = _apply_top_p_sorted(top_vals, top_idx, scaled, params.top_p)
        return torch.softmax(scaled, dim=-1)

    if has_top_k:
        top_vals, _ = torch.topk(scaled, k=params.top_k, dim=-1)
        cutoff = top_vals[..., -1:].expand_as(scaled)
        scaled = torch.where(scaled < cutoff, torch.full_like(scaled, float("-inf")), scaled)

    if has_top_p:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        scaled = _apply_top_p_sorted(sorted_logits, sorted_idx, scaled, params.top_p)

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


def sample_batch(
    logits: torch.Tensor,
    params_list: list[SamplingParams],
    generator: torch.Generator | None = None,
) -> list[int]:
    """Sample a batch of logits with a single bulk D2H transfer per step."""
    if not params_list:
        return []
    if len(params_list) != logits.shape[0]:
        raise ValueError(
            f"Expected {logits.shape[0]} SamplingParams entries, got {len(params_list)}"
        )

    if all(p.temperature <= 0.0 for p in params_list):
        return torch.argmax(logits, dim=-1).tolist()

    first = params_list[0]
    if all(
        p.temperature == first.temperature and p.top_k == first.top_k and p.top_p == first.top_p
        for p in params_list
    ):
        return sample_next_token(logits, first, generator=generator).squeeze(-1).tolist()

    sampled = [
        sample_next_token(logits[i : i + 1], params, generator=generator).squeeze(0)
        for i, params in enumerate(params_list)
    ]
    return torch.cat(sampled, dim=0).tolist()
