from __future__ import annotations

from collections import deque

import torch

from minserve.config import ModelConfig
from minserve.kernels.paged_ops import dequantize_kv_tensor, quantize_kv_tensor

SUPPORTED_KV_CACHE_DTYPES = ("auto", "fp8", "int8")


def resolve_kv_cache_dtype(kv_cache_dtype: str, compute_dtype: torch.dtype) -> torch.dtype:
    """Resolve kv_cache_dtype string ('auto' | 'fp8' | 'int8') to a torch.dtype."""
    if kv_cache_dtype == "auto":
        return compute_dtype
    if kv_cache_dtype == "fp8":
        return torch.float8_e4m3fn
    if kv_cache_dtype == "int8":
        return torch.int8
    raise ValueError(
        f"Unsupported kv_cache_dtype={kv_cache_dtype!r}; "
        f"expected one of {SUPPORTED_KV_CACHE_DTYPES}"
    )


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
        kv_cache_dtype: str = "auto",
    ) -> None:
        self.num_layers = num_layers
        self.num_blocks = num_blocks
        self.num_kv_heads = num_kv_heads
        self.block_size = block_size
        self.head_dim = head_dim
        self.kv_cache_dtype = kv_cache_dtype
        self.compute_dtype = dtype
        self.dtype = resolve_kv_cache_dtype(kv_cache_dtype, dtype)
        self.is_quantized = kv_cache_dtype != "auto"
        self.device = torch.device(device)

        shape = (num_blocks, num_kv_heads, block_size, head_dim)
        self.k_cache: list[torch.Tensor] = [
            torch.empty(shape, dtype=self.dtype, device=self.device) for _ in range(num_layers)
        ]
        self.v_cache: list[torch.Tensor] = [
            torch.empty(shape, dtype=self.dtype, device=self.device) for _ in range(num_layers)
        ]
        if self.is_quantized:
            scale_shape = (num_blocks, num_kv_heads, block_size)
            self.k_scales: list[torch.Tensor] | None = [
                torch.ones(scale_shape, dtype=torch.float32, device=self.device)
                for _ in range(num_layers)
            ]
            self.v_scales: list[torch.Tensor] | None = [
                torch.ones(scale_shape, dtype=torch.float32, device=self.device)
                for _ in range(num_layers)
            ]
        else:
            self.k_scales = None
            self.v_scales = None

    @classmethod
    def from_config(
        cls,
        config: ModelConfig,
        num_blocks: int,
        block_size: int,
        dtype: torch.dtype,
        device: torch.device | str,
        kv_cache_dtype: str = "auto",
    ) -> PagedKVCache:
        return cls(
            num_layers=config.num_hidden_layers,
            num_blocks=num_blocks,
            num_kv_heads=config.num_key_value_heads,
            block_size=block_size,
            head_dim=config.resolved_head_dim,
            dtype=dtype,
            device=device,
            kv_cache_dtype=kv_cache_dtype,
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
        valid = slot_mapping >= 0
        if not bool(valid.any()):
            return
        slots = slot_mapping[valid].to(torch.long)
        block_ids = torch.div(slots, self.block_size, rounding_mode="floor")
        block_offs = slots % self.block_size
        if self.is_quantized:
            assert self.k_scales is not None and self.v_scales is not None
            k_q, k_s = quantize_kv_tensor(k[valid], self.dtype)
            v_q, v_s = quantize_kv_tensor(v[valid], self.dtype)
            self.k_cache[layer_idx][block_ids, :, block_offs, :] = k_q
            self.v_cache[layer_idx][block_ids, :, block_offs, :] = v_q
            self.k_scales[layer_idx][block_ids, :, block_offs] = k_s
            self.v_scales[layer_idx][block_ids, :, block_offs] = v_s
        else:
            self.k_cache[layer_idx][block_ids, :, block_offs, :] = k[valid].to(self.dtype)
            self.v_cache[layer_idx][block_ids, :, block_offs, :] = v[valid].to(self.dtype)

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
        k_seq = k_blks.permute(1, 0, 2, 3).reshape(self.num_kv_heads, -1, self.head_dim)[
            :, :kv_len, :
        ]
        v_seq = v_blks.permute(1, 0, 2, 3).reshape(self.num_kv_heads, -1, self.head_dim)[
            :, :kv_len, :
        ]
        if self.is_quantized:
            assert self.k_scales is not None and self.v_scales is not None
            ks_seq = (
                self.k_scales[layer_idx]
                .index_select(0, idx)
                .permute(1, 0, 2)
                .reshape(self.num_kv_heads, -1)[:, :kv_len]
            )
            vs_seq = (
                self.v_scales[layer_idx]
                .index_select(0, idx)
                .permute(1, 0, 2)
                .reshape(self.num_kv_heads, -1)[:, :kv_len]
            )
            k_seq = dequantize_kv_tensor(k_seq, ks_seq, self.compute_dtype)
            v_seq = dequantize_kv_tensor(v_seq, vs_seq, self.compute_dtype)
        return k_seq, v_seq

    def memory_bytes(self) -> int:
        elem_bytes = torch.empty((), dtype=self.dtype).element_size()
        total = (
            2
            * self.num_layers
            * self.num_blocks
            * self.num_kv_heads
            * self.block_size
            * self.head_dim
            * elem_bytes
        )
        if self.is_quantized:
            total += (
                2
                * self.num_layers
                * self.num_blocks
                * self.num_kv_heads
                * self.block_size
                * torch.empty((), dtype=torch.float32).element_size()
            )
        return total
