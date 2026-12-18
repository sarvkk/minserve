from __future__ import annotations

import math

import torch

from minserve.kv_cache import PagedKVCache
from minserve.model import PagedBatchMetadata, QwenForCausalLM


def default_graph_batch_sizes(max_num_seqs: int) -> tuple[int, ...]:
    """Return power-of-2 batch buckets up to max_num_seqs (always including max_num_seqs)."""
    if max_num_seqs < 1:
        raise ValueError("max_num_seqs must be >= 1")
    buckets: list[int] = []
    b = 1
    while b <= max_num_seqs:
        buckets.append(b)
        b *= 2
    if buckets[-1] != max_num_seqs:
        buckets.append(max_num_seqs)
    return tuple(buckets)


def select_graph_batch_size(actual_bsz: int, buckets: tuple[int, ...]) -> int | None:
    """Return smallest captured bucket >= actual_bsz, or None if actual_bsz exceeds all."""
    for b in buckets:
        if b >= actual_bsz:
            return b
    return None


class CUDAGraphRunner:
    """Captures and replays pure-decode steps across fixed batch-size buckets.

    Prefill and mixed prefill+decode steps fall back to eager execution; pure-decode
    steps pad up to the nearest captured bucket using slot_mapping=-1 and context_lens=0
    so padded slots never mutate live KV blocks.
    """

    def __init__(
        self,
        model: QwenForCausalLM,
        kv_cache: PagedKVCache,
        max_model_len: int,
        batch_sizes: tuple[int, ...],
        use_triton: bool = True,
    ) -> None:
        cleaned = tuple(sorted(set(batch_sizes)))
        if not cleaned or cleaned[0] < 1:
            raise ValueError(f"batch_sizes must contain positive ints, got {batch_sizes}")

        self.model = model
        self.kv_cache = kv_cache
        self.max_model_len = max_model_len
        self.batch_sizes = cleaned
        self.use_triton = use_triton

        self.device = next(model.parameters()).device
        self.max_bsz = self.batch_sizes[-1]
        self.max_blocks_per_seq = math.ceil(max_model_len / kv_cache.block_size)

        self.input_ids = torch.zeros((self.max_bsz,), dtype=torch.long, device=self.device)
        self.position_ids = torch.zeros((self.max_bsz,), dtype=torch.long, device=self.device)
        self.slot_mapping = torch.full((self.max_bsz,), -1, dtype=torch.int32, device=self.device)
        self.block_tables = torch.zeros(
            (self.max_bsz, self.max_blocks_per_seq), dtype=torch.int32, device=self.device
        )
        self.context_lens = torch.zeros((self.max_bsz,), dtype=torch.int32, device=self.device)

        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.outputs: dict[int, torch.Tensor] = {}
        self.is_captured: bool = False

    def _make_meta(self, bsz: int) -> PagedBatchMetadata:
        return PagedBatchMetadata(
            slot_mapping=self.slot_mapping[:bsz],
            num_decode_seqs=bsz,
            decode_block_tables=self.block_tables[:bsz],
            decode_context_lens=self.context_lens[:bsz],
            prefill_query_lens=(),
            prefill_start_positions=(),
            prefill_block_tables=(),
            sample_indices=(),
            use_triton=self.use_triton,
            sample_all_tokens=True,
        )

    @torch.inference_mode()
    def capture(self) -> None:
        """Capture CUDA graphs from largest to smallest bucket sharing a single pool."""
        if self.device.type != "cuda":
            return

        self.input_ids.zero_()
        self.position_ids.zero_()
        self.slot_mapping.fill_(-1)
        self.block_tables.zero_()
        self.context_lens.zero_()

        graph_pool = torch.cuda.graph_pool_handle()
        capture_stream = torch.cuda.Stream(device=self.device)

        max_meta = self._make_meta(self.max_bsz)
        with torch.cuda.stream(capture_stream):
            for _ in range(3):
                _ = self.model.forward_paged(
                    self.input_ids[: self.max_bsz],
                    self.position_ids[: self.max_bsz],
                    self.kv_cache,
                    max_meta,
                )
        torch.cuda.synchronize(self.device)

        for bsz in reversed(self.batch_sizes):
            meta = self._make_meta(bsz)
            with torch.cuda.stream(capture_stream):
                _ = self.model.forward_paged(
                    self.input_ids[:bsz],
                    self.position_ids[:bsz],
                    self.kv_cache,
                    meta,
                )
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=graph_pool, stream=capture_stream):
                out = self.model.forward_paged(
                    self.input_ids[:bsz],
                    self.position_ids[:bsz],
                    self.kv_cache,
                    meta,
                )
            self.graphs[bsz] = graph
            self.outputs[bsz] = out

        torch.cuda.synchronize(self.device)
        self.is_captured = True

    def prepare_buffers(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
        graph_bsz: int,
    ) -> int:
        actual_bsz = int(input_ids.shape[0])
        num_block_cols = int(block_tables.shape[1])
        if num_block_cols > self.max_blocks_per_seq:
            raise ValueError(
                f"block_tables width {num_block_cols} exceeds "
                f"max_blocks_per_seq={self.max_blocks_per_seq}"
            )

        self.input_ids[:actual_bsz].copy_(input_ids)
        self.position_ids[:actual_bsz].copy_(position_ids)
        self.slot_mapping[:actual_bsz].copy_(slot_mapping)
        self.block_tables[:actual_bsz, :num_block_cols].copy_(block_tables)
        self.context_lens[:actual_bsz].copy_(context_lens)

        if graph_bsz > actual_bsz:
            self.input_ids[actual_bsz:graph_bsz].zero_()
            self.position_ids[actual_bsz:graph_bsz].zero_()
            self.slot_mapping[actual_bsz:graph_bsz].fill_(-1)
            self.context_lens[actual_bsz:graph_bsz].zero_()
        return actual_bsz

    @torch.inference_mode()
    def replay(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
    ) -> torch.Tensor:
        actual_bsz = int(input_ids.shape[0])
        graph_bsz = select_graph_batch_size(actual_bsz, self.batch_sizes)
        if graph_bsz is None:
            raise ValueError(
                f"Decode batch size {actual_bsz} exceeds max bucket {self.batch_sizes[-1]}"
            )

        self.prepare_buffers(
            input_ids, position_ids, slot_mapping, block_tables, context_lens, graph_bsz
        )
        if self.is_captured:
            self.graphs[graph_bsz].replay()
            return self.outputs[graph_bsz][:actual_bsz]

        meta = self._make_meta(graph_bsz)
        out = self.model.forward_paged(
            self.input_ids[:graph_bsz],
            self.position_ids[:graph_bsz],
            self.kv_cache,
            meta,
        )
        return out[:actual_bsz]
