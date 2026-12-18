from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum

from minserve.sampler import SamplingParams


class SequenceStatus(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass
class Sequence:
    """Tracks a single request across waiting, chunked prefill, decode, and completion."""

    seq_id: int
    prompt_ids: list[int]
    sampling_params: SamplingParams
    arrival_time_s: float = field(default_factory=time.perf_counter)

    status: SequenceStatus = SequenceStatus.WAITING
    slot_id: int | None = None
    num_prefilled_tokens: int = 0
    output_ids: list[int] = field(default_factory=list)

    block_table: list[int] = field(default_factory=list)
    num_computed_tokens: int = 0
    num_cached_prefix_tokens: int = 0
    num_preemptions: int = 0

    first_token_time_s: float | None = None
    finish_time_s: float | None = None
    token_timestamps_s: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.prompt_ids:
            raise ValueError("Sequence prompt_ids must be non-empty")

    @property
    def all_tokens(self) -> list[int]:
        return self.prompt_ids + self.output_ids

    @property
    def num_uncomputed_tokens(self) -> int:
        return len(self.prompt_ids) + len(self.output_ids) - self.num_computed_tokens

    @property
    def is_decoding(self) -> bool:
        return (
            len(self.output_ids) > 0
            and self.num_computed_tokens == len(self.prompt_ids) + len(self.output_ids) - 1
        )

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_ids)

    @property
    def remaining_prefill_tokens(self) -> int:
        return self.prompt_len - self.num_prefilled_tokens

    @property
    def is_prefill_done(self) -> bool:
        return self.num_prefilled_tokens >= self.prompt_len

    @property
    def cached_len(self) -> int:
        """Number of tokens already written into KV cache for this sequence."""
        if not self.is_prefill_done:
            return self.num_prefilled_tokens
        # After prefill finishes, output_ids[0] was sampled from the last prompt token
        # and has not been fed into the KV cache until the next decode step.
        return self.prompt_len + max(len(self.output_ids) - 1, 0)

    @property
    def total_len(self) -> int:
        return self.prompt_len + len(self.output_ids)

    @property
    def ttft_s(self) -> float | None:
        if self.first_token_time_s is None:
            return None
        return self.first_token_time_s - self.arrival_time_s

    @property
    def tpot_s(self) -> float | None:
        if len(self.token_timestamps_s) < 2:
            return None
        decode_span = self.token_timestamps_s[-1] - self.token_timestamps_s[0]
        return decode_span / (len(self.token_timestamps_s) - 1)

    @property
    def inter_token_latencies_s(self) -> list[float]:
        return [
            self.token_timestamps_s[i] - self.token_timestamps_s[i - 1]
            for i in range(1, len(self.token_timestamps_s))
        ]

    @property
    def e2e_latency_s(self) -> float | None:
        if self.finish_time_s is None:
            return None
        return self.finish_time_s - self.arrival_time_s
