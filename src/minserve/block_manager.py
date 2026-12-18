from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field


@dataclass
class RadixNode:
    """Single fixed-size block node in the prefix-sharing radix tree."""

    block_id: int | None
    token_ids: tuple[int, ...]
    parent: RadixNode | None = None
    children: dict[tuple[int, ...], RadixNode] = field(default_factory=dict)
    ref_count: int = 0


class BlockManager:
    """Physical KV-cache block allocator with block-aligned Radix prefix caching & LRU eviction."""

    def __init__(
        self,
        num_blocks: int,
        block_size: int = 16,
        enable_prefix_caching: bool = True,
    ) -> None:
        if num_blocks < 1:
            raise ValueError("num_blocks must be >= 1")
        if block_size < 1:
            raise ValueError("block_size must be >= 1")

        self.num_blocks = num_blocks
        self.block_size = block_size
        self.enable_prefix_caching = enable_prefix_caching

        self._free_blocks: deque[int] = deque(range(num_blocks))
        self._root = RadixNode(block_id=None, token_ids=(), parent=None)
        self._block_to_node: dict[int, RadixNode] = {}
        # Only leaf nodes with ref_count == 0 live here; oldest leaf is evicted first.
        self._evictable_lru: OrderedDict[int, RadixNode] = OrderedDict()
        # All radix nodes (leaf + internal) currently at ref_count == 0.
        self._unreferenced_radix_blocks: int = 0

        self.prefix_cache_hits_tokens: int = 0
        self.prefix_cache_queries_tokens: int = 0
        self.evictions: int = 0

    @property
    def num_free_blocks(self) -> int:
        return len(self._free_blocks)

    @property
    def num_available_blocks(self) -> int:
        """Total blocks allocatable immediately or via LRU eviction of unreferenced blocks."""
        return len(self._free_blocks) + self._unreferenced_radix_blocks

    @property
    def num_cached_blocks(self) -> int:
        return len(self._block_to_node)

    @property
    def num_active_blocks(self) -> int:
        return self.num_blocks - self.num_available_blocks

    @property
    def prefix_cache_hit_rate(self) -> float:
        if self.prefix_cache_queries_tokens == 0:
            return 0.0
        return self.prefix_cache_hits_tokens / self.prefix_cache_queries_tokens

    def _inc_ref(self, node: RadixNode) -> None:
        if node.ref_count == 0:
            self._unreferenced_radix_blocks -= 1
            assert node.block_id is not None
            self._evictable_lru.pop(node.block_id, None)
        node.ref_count += 1

    def _dec_ref(self, node: RadixNode) -> None:
        if node.ref_count <= 0:
            raise AssertionError(f"Cannot decrement ref_count={node.ref_count} on {node.block_id}")
        node.ref_count -= 1
        if node.ref_count == 0:
            self._unreferenced_radix_blocks += 1
            if not node.children:
                assert node.block_id is not None
                self._evictable_lru[node.block_id] = node
                self._evictable_lru.move_to_end(node.block_id)

    def _evict_one(self) -> int:
        _, victim = self._evictable_lru.popitem(last=False)
        assert victim.ref_count == 0
        assert not victim.children
        assert victim.block_id is not None
        assert victim.parent is not None

        del victim.parent.children[victim.token_ids]
        del self._block_to_node[victim.block_id]
        self._unreferenced_radix_blocks -= 1
        self.evictions += 1

        parent = victim.parent
        if parent is not self._root and parent.ref_count == 0 and not parent.children:
            assert parent.block_id is not None
            self._evictable_lru[parent.block_id] = parent
            self._evictable_lru.move_to_end(parent.block_id)

        return victim.block_id

    def allocate_block(self) -> int | None:
        if self._free_blocks:
            return self._free_blocks.popleft()
        if self._evictable_lru:
            return self._evict_one()
        return None

    def can_allocate(self, num_needed_blocks: int) -> bool:
        return self.num_available_blocks >= num_needed_blocks

    def allocate_blocks(self, num_needed_blocks: int) -> list[int]:
        if num_needed_blocks < 0:
            raise ValueError("num_needed_blocks must be >= 0")
        if num_needed_blocks == 0:
            return []
        if not self.can_allocate(num_needed_blocks):
            raise RuntimeError(
                f"Cannot allocate {num_needed_blocks} blocks; "
                f"only {self.num_available_blocks} available"
            )
        blocks: list[int] = []
        for _ in range(num_needed_blocks):
            blk = self.allocate_block()
            assert blk is not None
            blocks.append(blk)
        return blocks

    def match_prefix(self, token_ids: list[int]) -> tuple[list[int], int]:
        """Match full cached prefix blocks, always leaving >= 1 trailing token uncached."""
        if not self.enable_prefix_caching:
            return [], 0
        self.prefix_cache_queries_tokens += len(token_ids)
        if len(token_ids) <= self.block_size:
            return [], 0

        max_full_blocks = (len(token_ids) - 1) // self.block_size
        matched: list[int] = []
        node = self._root

        for b in range(max_full_blocks):
            start = b * self.block_size
            chunk = tuple(token_ids[start : start + self.block_size])
            child = node.children.get(chunk)
            if child is None:
                break
            self._inc_ref(child)
            assert child.block_id is not None
            matched.append(child.block_id)
            node = child

        matched_tokens = len(matched) * self.block_size
        self.prefix_cache_hits_tokens += matched_tokens
        return matched, matched_tokens

    def register_full_blocks(
        self,
        token_ids: list[int],
        block_table: list[int],
        num_computed_tokens: int,
    ) -> None:
        """Insert newly computed full blocks into the radix tree (deduplicating if needed)."""
        if not self.enable_prefix_caching:
            return
        num_full_blocks = num_computed_tokens // self.block_size
        parent = self._root

        for b in range(num_full_blocks):
            start = b * self.block_size
            chunk = tuple(token_ids[start : start + self.block_size])
            phys_id = block_table[b]

            existing = parent.children.get(chunk)
            if existing is not None:
                if existing.block_id != phys_id:
                    assert phys_id not in self._block_to_node
                    assert existing.block_id is not None
                    self._inc_ref(existing)
                    block_table[b] = existing.block_id
                    self._free_blocks.append(phys_id)
                parent = existing
                continue

            if phys_id in self._block_to_node:
                break

            child = RadixNode(
                block_id=phys_id,
                token_ids=chunk,
                parent=parent,
                children={},
                ref_count=1,
            )
            if parent is not self._root:
                assert parent.block_id is not None
                self._evictable_lru.pop(parent.block_id, None)
            parent.children[chunk] = child
            self._block_to_node[phys_id] = child
            parent = child

    def free_sequence(self, block_table: list[int]) -> None:
        """Release sequence's blocks in reverse order so radix leaves expose cleanly."""
        for block_id in reversed(block_table):
            node = self._block_to_node.get(block_id)
            if node is not None:
                self._dec_ref(node)
            else:
                self._free_blocks.append(block_id)
        block_table.clear()

    def assert_invariants(self) -> None:
        """Verify allocator & radix-tree invariants (for tests)."""
        free_set = set(self._free_blocks)
        assert len(free_set) == len(self._free_blocks), "Duplicate block in free pool"

        radix_ids = set(self._block_to_node.keys())
        assert free_set.isdisjoint(radix_ids), "Block appears in both free pool and radix tree"

        # Walk entire radix tree and verify parent/child, ref_count, and LRU links
        visited: set[int] = set()
        unref_count = 0
        stack = list(self._root.children.values())
        while stack:
            node = stack.pop()
            assert node.block_id is not None
            assert node.block_id not in visited
            visited.add(node.block_id)
            assert self._block_to_node.get(node.block_id) is node
            assert len(node.token_ids) == self.block_size
            if node.parent is not self._root and node.ref_count > 0:
                assert node.parent is not None and node.parent.ref_count > 0
            if node.ref_count == 0:
                unref_count += 1
            if node.block_id in self._evictable_lru:
                assert node.ref_count == 0 and not node.children
            elif node.ref_count == 0 and not node.children:
                raise AssertionError(f"Unreferenced leaf block {node.block_id} missing from LRU")
            stack.extend(node.children.values())

        assert visited == radix_ids
        assert unref_count == self._unreferenced_radix_blocks
        assert len(free_set) + len(radix_ids) <= self.num_blocks
