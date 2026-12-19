from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from minserve.block_manager import BlockManager
from minserve.kv_cache import SUPPORTED_KV_CACHE_DTYPES, SlotKVCache
from minserve.sequence import Sequence, SequenceStatus


@dataclass(frozen=True)
class SchedulerConfig:
    """Configuration for iteration-level continuous batching and chunked prefill."""

    max_num_seqs: int = 16
    max_num_batched_tokens: int = 512
    max_model_len: int = 2048
    enable_chunked_prefill: bool = True

    def __post_init__(self) -> None:
        if self.max_num_seqs < 1:
            raise ValueError("max_num_seqs must be >= 1")
        if self.max_num_batched_tokens < 1:
            raise ValueError("max_num_batched_tokens must be >= 1")
        if self.max_model_len < 1:
            raise ValueError("max_model_len must be >= 1")


@dataclass(frozen=True)
class ScheduledItem:
    seq: Sequence
    num_tokens: int
    is_prefill: bool
    is_last_chunk: bool


@dataclass(frozen=True)
class ScheduledBatch:
    items: list[ScheduledItem]

    @property
    def is_empty(self) -> bool:
        return not self.items

    @property
    def total_tokens(self) -> int:
        return sum(item.num_tokens for item in self.items)

    @property
    def num_decode_seqs(self) -> int:
        return sum(1 for item in self.items if not item.is_prefill)

    @property
    def num_prefill_seqs(self) -> int:
        return sum(1 for item in self.items if item.is_prefill)


class Scheduler:
    """Decode-prioritizing continuous batching scheduler with optional chunked prefill.

    Each call to schedule() constructs one packed iteration batch:
      1. Running decode sequences (1 token each, prioritized for low TPOT).
      2. Running sequences mid-prefill (continuing chunked prefill).
      3. Waiting sequences admitted FCFS while KV cache slots and token budget allow.
    """

    def __init__(self, config: SchedulerConfig, kv_cache: SlotKVCache) -> None:
        if config.max_num_seqs > kv_cache.max_num_seqs:
            raise ValueError(
                f"Scheduler max_num_seqs ({config.max_num_seqs}) exceeds "
                f"kv_cache.max_num_seqs ({kv_cache.max_num_seqs})"
            )
        if config.max_model_len > kv_cache.max_seq_len:
            raise ValueError(
                f"Scheduler max_model_len ({config.max_model_len}) exceeds "
                f"kv_cache.max_seq_len ({kv_cache.max_seq_len})"
            )
        self.config = config
        self.kv_cache = kv_cache
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.finished: list[Sequence] = []

    def add_sequence(self, seq: Sequence) -> None:
        if seq.prompt_len > self.config.max_model_len:
            raise ValueError(
                f"Prompt length {seq.prompt_len} exceeds max_model_len={self.config.max_model_len}"
            )
        self.waiting.append(seq)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    def schedule(self) -> ScheduledBatch:
        items: list[ScheduledItem] = []
        budget = self.config.max_num_batched_tokens

        # 1. Running decode sequences (1 token each)
        for seq in self.running:
            if seq.is_prefill_done and budget > 0:
                items.append(
                    ScheduledItem(seq=seq, num_tokens=1, is_prefill=False, is_last_chunk=True)
                )
                budget -= 1

        # 2. Running sequences still completing a chunked prefill
        for seq in self.running:
            if not seq.is_prefill_done and budget > 0:
                rem = seq.remaining_prefill_tokens
                chunk = min(rem, budget) if self.config.enable_chunked_prefill else rem
                items.append(
                    ScheduledItem(
                        seq=seq,
                        num_tokens=chunk,
                        is_prefill=True,
                        is_last_chunk=(chunk == rem),
                    )
                )
                budget -= chunk

        # 3. Admit new sequences from waiting queue (FCFS)
        prefill_admitted = any(item.is_prefill for item in items)
        while (
            self.waiting
            and len(self.running) < self.config.max_num_seqs
            and self.kv_cache.num_free_slots > 0
            and budget > 0
        ):
            seq = self.waiting[0]
            rem = seq.remaining_prefill_tokens

            if self.config.enable_chunked_prefill:
                chunk = min(rem, budget)
            else:
                if rem <= budget:
                    chunk = rem
                elif not prefill_admitted:
                    # Non-chunked mode: admit full prompt once so long prompts never starve,
                    # reproducing the real-world non-chunked TPOT stall on concurrent decodes.
                    chunk = rem
                else:
                    break

            slot_id = self.kv_cache.allocate()
            assert slot_id is not None
            self.waiting.popleft()
            seq.slot_id = slot_id
            seq.status = SequenceStatus.RUNNING
            self.running.append(seq)
            prefill_admitted = True

            items.append(
                ScheduledItem(
                    seq=seq,
                    num_tokens=chunk,
                    is_prefill=True,
                    is_last_chunk=(chunk == rem),
                )
            )
            budget = max(budget - chunk, 0)

        return ScheduledBatch(items=items)

    def finish_sequence(self, seq: Sequence, finish_time_s: float) -> None:
        if seq.slot_id is not None:
            self.kv_cache.free(seq.slot_id)
            seq.slot_id = None
        seq.status = SequenceStatus.FINISHED
        seq.finish_time_s = finish_time_s
        self.running.remove(seq)
        self.finished.append(seq)


@dataclass(frozen=True)
class PagedSchedulerConfig:
    """Configuration for paged KV continuous batching, chunked prefill & prefix caching."""

    max_num_seqs: int = 16
    max_num_batched_tokens: int = 512
    max_model_len: int = 2048
    block_size: int = 16
    num_blocks: int = 256
    enable_chunked_prefill: bool = True
    enable_prefix_caching: bool = True
    use_triton: bool = True
    use_cudagraph: bool = False
    cudagraph_batch_sizes: tuple[int, ...] | None = None
    kv_cache_dtype: str = "auto"

    def __post_init__(self) -> None:
        if self.max_num_seqs < 1:
            raise ValueError("max_num_seqs must be >= 1")
        if self.max_num_batched_tokens < 1:
            raise ValueError("max_num_batched_tokens must be >= 1")
        if self.max_model_len < 1:
            raise ValueError("max_model_len must be >= 1")
        if self.block_size < 1:
            raise ValueError("block_size must be >= 1")
        if self.num_blocks < 1:
            raise ValueError("num_blocks must be >= 1")
        if self.kv_cache_dtype not in SUPPORTED_KV_CACHE_DTYPES:
            raise ValueError(
                f"Unsupported kv_cache_dtype={self.kv_cache_dtype!r}; "
                f"expected one of {SUPPORTED_KV_CACHE_DTYPES}"
            )


class PagedScheduler:
    """Continuous-batching scheduler backed by BlockManager (Paged KV + Radix + Preemption).

    Scheduled batches always emit decode items before prefill items so the model's
    batched paged-decode attention kernel can operate on a contiguous slice q[:n_dec].
    """

    def __init__(self, config: PagedSchedulerConfig, block_manager: BlockManager) -> None:
        if config.block_size != block_manager.block_size:
            raise ValueError(
                f"Scheduler block_size ({config.block_size}) != "
                f"block_manager.block_size ({block_manager.block_size})"
            )
        if config.num_blocks != block_manager.num_blocks:
            raise ValueError(
                f"Scheduler num_blocks ({config.num_blocks}) != "
                f"block_manager.num_blocks ({block_manager.num_blocks})"
            )
        self.config = config
        self.block_manager = block_manager
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.finished: list[Sequence] = []

    def add_sequence(self, seq: Sequence) -> None:
        if seq.prompt_len > self.config.max_model_len:
            raise ValueError(
                f"Prompt length {seq.prompt_len} exceeds max_model_len={self.config.max_model_len}"
            )
        self.waiting.append(seq)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    def _preempt_sequence(self, victim: Sequence) -> None:
        self.block_manager.free_sequence(victim.block_table)
        victim.num_computed_tokens = 0
        victim.status = SequenceStatus.WAITING
        victim.num_preemptions += 1
        self.waiting.appendleft(victim)

    def schedule(self) -> ScheduledBatch:
        items: list[ScheduledItem] = []
        budget = self.config.max_num_batched_tokens
        block_size = self.config.block_size

        # 1. Running decode sequences (1 token each, prioritized for low TPOT)
        for seq in list(self.running):
            if seq.status != SequenceStatus.RUNNING or not seq.is_decoding:
                continue
            if budget <= 0:
                break

            pos = seq.num_computed_tokens
            needed_total = (pos // block_size) + 1
            blocks_needed = needed_total - len(seq.block_table)
            if blocks_needed > 0:
                preempted_self = False
                while not self.block_manager.can_allocate(blocks_needed):
                    if len(self.running) == 1 and self.running[0] is seq:
                        raise RuntimeError(
                            f"Sequence {seq.seq_id} exceeds total KV pool "
                            f"({self.block_manager.num_blocks} blocks)"
                        )
                    victim = self.running.pop()
                    self._preempt_sequence(victim)
                    if victim is seq:
                        preempted_self = True
                        break
                if preempted_self:
                    continue
                seq.block_table.extend(self.block_manager.allocate_blocks(blocks_needed))

            items.append(ScheduledItem(seq=seq, num_tokens=1, is_prefill=False, is_last_chunk=True))
            budget -= 1

        # 2. Running sequences mid-prefill (or recomputing after preemption)
        for seq in list(self.running):
            if seq.status != SequenceStatus.RUNNING or seq.is_decoding:
                continue
            if budget <= 0:
                break

            rem = seq.num_uncomputed_tokens
            if rem <= 0:
                continue
            chunk = min(rem, budget) if self.config.enable_chunked_prefill else rem
            new_end = seq.num_computed_tokens + chunk
            blocks_needed = math.ceil(new_end / block_size) - len(seq.block_table)

            if blocks_needed > 0 and not self.block_manager.can_allocate(blocks_needed):
                while (
                    not self.block_manager.can_allocate(blocks_needed)
                    and len(self.running) > 1
                    and self.running[-1] is not seq
                ):
                    victim = self.running.pop()
                    self._preempt_sequence(victim)

                if not self.block_manager.can_allocate(blocks_needed):
                    if self.config.enable_chunked_prefill:
                        max_end = (
                            len(seq.block_table) + self.block_manager.num_available_blocks
                        ) * block_size
                        chunk = min(chunk, max_end - seq.num_computed_tokens)
                        if chunk <= 0:
                            if len(self.running) > 1:
                                self.running.remove(seq)
                                self._preempt_sequence(seq)
                                continue
                            raise RuntimeError(
                                f"Sequence {seq.seq_id} exceeds total KV pool "
                                f"({self.block_manager.num_blocks} blocks)"
                            )
                        blocks_needed = (
                            math.ceil((seq.num_computed_tokens + chunk) / block_size)
                            - len(seq.block_table)
                        )
                    else:
                        if len(self.running) > 1:
                            self.running.remove(seq)
                            self._preempt_sequence(seq)
                            continue
                        raise RuntimeError(
                            f"Sequence {seq.seq_id} exceeds total KV pool "
                            f"({self.block_manager.num_blocks} blocks)"
                        )

            if blocks_needed > 0:
                seq.block_table.extend(self.block_manager.allocate_blocks(blocks_needed))

            items.append(
                ScheduledItem(
                    seq=seq,
                    num_tokens=chunk,
                    is_prefill=True,
                    is_last_chunk=(chunk == rem),
                )
            )
            budget -= chunk

        # 3. Admit new sequences from waiting queue (FCFS) with Radix prefix matching
        prefill_admitted = any(item.is_prefill for item in items)
        while (
            self.waiting
            and len(self.running) < self.config.max_num_seqs
            and budget > 0
        ):
            seq = self.waiting[0]
            all_toks = seq.all_tokens

            prev_hits = self.block_manager.prefix_cache_hits_tokens
            prev_queries = self.block_manager.prefix_cache_queries_tokens
            matched_blocks, matched_tokens = self.block_manager.match_prefix(all_toks)
            rem = len(all_toks) - matched_tokens

            if self.config.enable_chunked_prefill:
                chunk = min(rem, budget)
            else:
                if rem <= budget:
                    chunk = rem
                elif not prefill_admitted:
                    chunk = rem
                else:
                    self.block_manager.free_sequence(matched_blocks)
                    self.block_manager.prefix_cache_hits_tokens = prev_hits
                    self.block_manager.prefix_cache_queries_tokens = prev_queries
                    break

            new_end = matched_tokens + chunk
            new_blocks_needed = math.ceil(new_end / block_size) - len(matched_blocks)
            if not self.block_manager.can_allocate(new_blocks_needed):
                self.block_manager.free_sequence(matched_blocks)
                self.block_manager.prefix_cache_hits_tokens = prev_hits
                self.block_manager.prefix_cache_queries_tokens = prev_queries
                break

            self.waiting.popleft()
            new_blocks = self.block_manager.allocate_blocks(new_blocks_needed)
            seq.block_table = matched_blocks + new_blocks
            seq.num_computed_tokens = matched_tokens
            seq.num_cached_prefix_tokens = matched_tokens
            seq.status = SequenceStatus.RUNNING
            self.running.append(seq)
            prefill_admitted = True

            items.append(
                ScheduledItem(
                    seq=seq,
                    num_tokens=chunk,
                    is_prefill=True,
                    is_last_chunk=(chunk == rem),
                )
            )
            budget = max(budget - chunk, 0)

        return ScheduledBatch(items=items)

    def post_step_register_blocks(self, seq: Sequence) -> None:
        self.block_manager.register_full_blocks(
            seq.all_tokens, seq.block_table, seq.num_computed_tokens
        )

    def finish_sequence(self, seq: Sequence, finish_time_s: float) -> None:
        self.post_step_register_blocks(seq)
        self.block_manager.free_sequence(seq.block_table)
        seq.status = SequenceStatus.FINISHED
        seq.finish_time_s = finish_time_s
        self.running.remove(seq)
        self.finished.append(seq)
