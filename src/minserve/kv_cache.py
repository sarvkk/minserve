from __future__ import annotations

from collections import deque

import torch

from minserve.config import ModelConfig


class ContiguousKVCache:
    """Static contiguous KV cache for Milestone 1 single-request execution.

    Layout per layer: (batch_size, num_kv_heads, max_seq_len, head_dim)
    Matching SDPA's (B, H, S, D) convention avoids per-step transposes during decode.
    """

    def __init__(
        self,
        num_layers: int,
        batch_size: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> None:
        self.num_layers = num_layers
        self.batch_size = batch_size
        self.num_kv_heads = num_kv_heads
        self.max_seq_len = max_seq_len
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = torch.device(device)

        shape = (batch_size, num_kv_heads, max_seq_len, head_dim)
        self.k_cache: list[torch.Tensor] = [
            torch.empty(shape, dtype=dtype, device=self.device) for _ in range(num_layers)
        ]
        self.v_cache: list[torch.Tensor] = [
            torch.empty(shape, dtype=dtype, device=self.device) for _ in range(num_layers)
        ]
        self.seq_len: int = 0

    @classmethod
    def from_config(
        cls,
        config: ModelConfig,
        batch_size: int,
        max_seq_len: int,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> ContiguousKVCache:
        return cls(
            num_layers=config.num_hidden_layers,
            batch_size=batch_size,
            num_kv_heads=config.num_key_value_heads,
            max_seq_len=max_seq_len,
            head_dim=config.resolved_head_dim,
            dtype=dtype,
            device=device,
        )

    def update(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write k, v of shape (B, H_kv, S, D) at start_pos and return cached prefix views."""
        seq_len = k.shape[2]
        end_pos = start_pos + seq_len
        if end_pos > self.max_seq_len:
            raise ValueError(
                f"KV cache overflow: end_pos={end_pos} exceeds max_seq_len={self.max_seq_len}"
            )
        self.k_cache[layer_idx][:, :, start_pos:end_pos, :] = k
        self.v_cache[layer_idx][:, :, start_pos:end_pos, :] = v
        return (
            self.k_cache[layer_idx][:, :, :end_pos, :],
            self.v_cache[layer_idx][:, :, :end_pos, :],
        )

    def advance(self, num_tokens: int) -> None:
        self.seq_len += num_tokens

    def reset(self) -> None:
        self.seq_len = 0

    def memory_bytes(self) -> int:
        elem_bytes = torch.empty((), dtype=self.dtype).element_size()
        return (
            2
            * self.num_layers
            * self.batch_size
            * self.num_kv_heads
            * self.max_seq_len
            * self.head_dim
            * elem_bytes
        )


class SlotKVCache:
    """Slot-pooled KV cache for Milestone 2 continuous batching.

    Each active sequence owns one slot_id in [0, max_num_seqs). Replaced by a
    block-table PagedKVCache in Milestone 3 to eliminate internal fragmentation.

    Layout per layer: (max_num_seqs, num_kv_heads, max_seq_len, head_dim)
    """

    def __init__(
        self,
        num_layers: int,
        max_num_seqs: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> None:
        self.num_layers = num_layers
        self.max_num_seqs = max_num_seqs
        self.num_kv_heads = num_kv_heads
        self.max_seq_len = max_seq_len
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = torch.device(device)

        shape = (max_num_seqs, num_kv_heads, max_seq_len, head_dim)
        self.k_cache: list[torch.Tensor] = [
            torch.empty(shape, dtype=dtype, device=self.device) for _ in range(num_layers)
        ]
        self.v_cache: list[torch.Tensor] = [
            torch.empty(shape, dtype=dtype, device=self.device) for _ in range(num_layers)
        ]
        self._free_slots: deque[int] = deque(range(max_num_seqs))
        self._allocated_slots: set[int] = set()

    @classmethod
    def from_config(
        cls,
        config: ModelConfig,
        max_num_seqs: int,
        max_seq_len: int,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> SlotKVCache:
        return cls(
            num_layers=config.num_hidden_layers,
            max_num_seqs=max_num_seqs,
            num_kv_heads=config.num_key_value_heads,
            max_seq_len=max_seq_len,
            head_dim=config.resolved_head_dim,
            dtype=dtype,
            device=device,
        )

    @property
    def num_free_slots(self) -> int:
        return len(self._free_slots)

    @property
    def num_used_slots(self) -> int:
        return len(self._allocated_slots)

    def allocate(self) -> int | None:
        if not self._free_slots:
            return None
        slot_id = self._free_slots.popleft()
        self._allocated_slots.add(slot_id)
        return slot_id

    def free(self, slot_id: int) -> None:
        if slot_id not in self._allocated_slots:
            raise ValueError(f"Attempted to free unallocated KV cache slot {slot_id}")
        self._allocated_slots.remove(slot_id)
        self._free_slots.append(slot_id)

    def write_and_read(
        self,
        layer_idx: int,
        slot_id: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write k, v of shape (H_kv, S, D) into slot_id and return (H_kv, start_pos+S, D)."""
        q_len = k.shape[1]
        end_pos = start_pos + q_len
        if end_pos > self.max_seq_len:
            raise ValueError(
                f"KV cache overflow for slot {slot_id}: "
                f"end_pos={end_pos} exceeds max_seq_len={self.max_seq_len}"
            )
        self.k_cache[layer_idx][slot_id, :, start_pos:end_pos, :] = k
        self.v_cache[layer_idx][slot_id, :, start_pos:end_pos, :] = v
        return (
            self.k_cache[layer_idx][slot_id, :, :end_pos, :],
            self.v_cache[layer_idx][slot_id, :, :end_pos, :],
        )

    def memory_bytes(self) -> int:
        elem_bytes = torch.empty((), dtype=self.dtype).element_size()
        return (
            2
            * self.num_layers
            * self.max_num_seqs
            * self.num_kv_heads
            * self.max_seq_len
            * self.head_dim
            * elem_bytes
        )


class PagedKVCache:
    """Block-paged KV cache for Milestone 3 (shared with BlockManager & Triton kernels).

    Layout per layer: (num_blocks, num_kv_heads, block_size, head_dim)
    """

    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        num_kv_heads: int,
        block_size: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> None:
        self.num_layers = num_layers
        self.num_blocks = num_blocks
        self.num_kv_heads = num_kv_heads
        self.block_size = block_size
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = torch.device(device)

        shape = (num_blocks, num_kv_heads, block_size, head_dim)
        self.k_cache: list[torch.Tensor] = [
            torch.empty(shape, dtype=dtype, device=self.device) for _ in range(num_layers)
        ]
        self.v_cache: list[torch.Tensor] = [
            torch.empty(shape, dtype=dtype, device=self.device) for _ in range(num_layers)
        ]

    @classmethod
    def from_config(
        cls,
        config: ModelConfig,
        num_blocks: int,
        block_size: int,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> PagedKVCache:
        return cls(
            num_layers=config.num_hidden_layers,
            num_blocks=num_blocks,
            num_kv_heads=config.num_key_value_heads,
            block_size=block_size,
            head_dim=config.resolved_head_dim,
            dtype=dtype,
            device=device,
        )

    def write_tokens(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """Scatter-write k, v of shape (T, H_kv, D) into flat physical slots."""
        if slot_mapping.numel() == 0:
            return
        slots = slot_mapping.to(torch.long)
        block_ids = torch.div(slots, self.block_size, rounding_mode="floor")
        block_offs = slots % self.block_size
        self.k_cache[layer_idx][block_ids, :, block_offs, :] = k
        self.v_cache[layer_idx][block_ids, :, block_offs, :] = v

    def gather_sequence_kv(
        self,
        layer_idx: int,
        block_ids: list[int] | tuple[int, ...] | torch.Tensor,
        kv_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather contiguous (H_kv, kv_len, D) views for a sequence from its block table."""
        idx = torch.as_tensor(block_ids, dtype=torch.long, device=self.device)
        k_blks = self.k_cache[layer_idx].index_select(0, idx)
        v_blks = self.v_cache[layer_idx].index_select(0, idx)
        k_seq = k_blks.permute(1, 0, 2, 3).reshape(self.num_kv_heads, -1, self.head_dim)
        v_seq = v_blks.permute(1, 0, 2, 3).reshape(self.num_kv_heads, -1, self.head_dim)
        return k_seq[:, :kv_len, :], v_seq[:, :kv_len, :]

    def memory_bytes(self) -> int:
        elem_bytes = torch.empty((), dtype=self.dtype).element_size()
        return (
            2
            * self.num_layers
            * self.num_blocks
            * self.num_kv_heads
            * self.block_size
            * self.head_dim
            * elem_bytes
        )
