"""Paged KV-Cache Block Allocator with Prefix Hash Reuse (PagedAttention + Radix Hybrid).

Provides deterministic physical block allocation, copy-on-write prefix sharing across
multi-turn/agentic requests, reference counting, and zero-fragmentation slot mapping
for Day-0 lowered attention modules.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import torch


@dataclass
class PhysicalBlock:
    block_id: int
    ref_count: int = 0
    prefix_hash: bytes | None = None
    tokens: tuple[int, ...] = ()


@dataclass
class PrefixBlockTable:
    """Per-sequence logical-to-physical block table."""

    seq_id: str
    block_ids: list[int] = field(default_factory=list)
    num_tokens: int = 0


class PagedKVCache:
    """Fixed-size paged KV-cache pool with automatic content-addressed prefix caching.

    Memory layout per layer:
      k_cache: [num_blocks, num_kv_heads, block_size, head_dim]
      v_cache: [num_blocks, num_kv_heads, block_size, head_dim]
    """

    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        num_kv_heads: int,
        head_dim: int,
        block_size: int = 16,
        dtype: torch.dtype = torch.float16,
        device: str | torch.device = "cpu",
    ) -> None:
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError("num_blocks and block_size must be positive")
        self.num_layers = num_layers
        self.num_blocks = num_blocks
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.dtype = dtype
        self.device = torch.device(device)

        self.blocks: list[PhysicalBlock] = [PhysicalBlock(block_id=i) for i in range(num_blocks)]
        self.free_blocks: list[int] = list(reversed(range(num_blocks)))
        # prefix_hash -> block_id (only full blocks are eligible for cross-request sharing)
        self.prefix_index: dict[bytes, int] = {}
        self.sequences: dict[str, PrefixBlockTable] = {}

        # Metrics for observability & Pareto reports
        self.prefix_hits: int = 0
        self.prefix_misses: int = 0

        self.k_cache = [
            torch.zeros((num_blocks, num_kv_heads, block_size, head_dim), dtype=dtype, device=self.device)
            for _ in range(num_layers)
        ]
        self.v_cache = [
            torch.zeros((num_blocks, num_kv_heads, block_size, head_dim), dtype=dtype, device=self.device)
            for _ in range(num_layers)
        ]

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_blocks)

    @property
    def utilization(self) -> float:
        return (self.num_blocks - len(self.free_blocks)) / self.num_blocks

    @property
    def prefix_hit_rate(self) -> float:
        total = self.prefix_hits + self.prefix_misses
        return (self.prefix_hits / total) if total > 0 else 0.0

    @staticmethod
    def _hash_block(parent_hash: bytes, block_tokens: tuple[int, ...]) -> bytes:
        h = hashlib.blake2b(digest_size=16)
        h.update(parent_hash)
        h.update(bytes(str(block_tokens), "ascii"))
        return h.digest()

    def _allocate_block(self) -> int:
        if not self.free_blocks:
            raise MemoryError("PagedKVCache exhausted: no free physical blocks available")
        bid = self.free_blocks.pop()
        blk = self.blocks[bid]
        if blk.prefix_hash is not None and self.prefix_index.get(blk.prefix_hash) == bid:
            del self.prefix_index[blk.prefix_hash]
        blk.ref_count = 1
        blk.prefix_hash = None
        blk.tokens = ()
        return bid

    def allocate_sequence(self, seq_id: str, prompt_tokens: list[int]) -> tuple[PrefixBlockTable, int]:
        """Allocate block table for a prompt, reusing any full-block prefix hits.

        Returns `(block_table, num_cached_prefix_tokens)`.
        """
        if seq_id in self.sequences:
            raise ValueError(f"Sequence '{seq_id}' is already allocated")

        table = PrefixBlockTable(seq_id=seq_id, num_tokens=len(prompt_tokens))
        parent_hash = b"\x00" * 16
        cached_tokens = 0
        prefix_still_matching = True

        for start in range(0, len(prompt_tokens), self.block_size):
            chunk = tuple(prompt_tokens[start : start + self.block_size])
            is_full = len(chunk) == self.block_size
            block_hash = self._hash_block(parent_hash, chunk) if is_full else None

            if prefix_still_matching and block_hash is not None and block_hash in self.prefix_index:
                bid = self.prefix_index[block_hash]
                blk = self.blocks[bid]
                if blk.ref_count == 0 and bid in self.free_blocks:
                    self.free_blocks.remove(bid)
                blk.ref_count += 1
                table.block_ids.append(bid)
                cached_tokens += self.block_size
                self.prefix_hits += 1
                parent_hash = block_hash
            else:
                prefix_still_matching = False
                bid = self._allocate_block()
                blk = self.blocks[bid]
                blk.tokens = chunk
                if is_full and block_hash is not None:
                    blk.prefix_hash = block_hash
                    self.prefix_index[block_hash] = bid
                    self.prefix_misses += 1
                    parent_hash = block_hash
                table.block_ids.append(bid)

        self.sequences[seq_id] = table
        return table, cached_tokens

    def append_token(self, seq_id: str) -> tuple[int, int]:
        """Reserve a KV slot for 1 newly decoded token; returns `(block_id, block_offset)`."""
        table = self.sequences[seq_id]
        slot = table.num_tokens
        offset = slot % self.block_size
        if offset == 0:
            bid = self._allocate_block()
            table.block_ids.append(bid)
        else:
            bid = table.block_ids[-1]
        table.num_tokens += 1
        return bid, offset

    def write_kv(
        self,
        layer_idx: int,
        block_id: int,
        offset: int,
        k_vec: torch.Tensor,
        v_vec: torch.Tensor,
    ) -> None:
        """Write `[num_kv_heads, head_dim]` K/V slice into a physical block slot."""
        self.k_cache[layer_idx][block_id, :, offset, :].copy_(k_vec)
        self.v_cache[layer_idx][block_id, :, offset, :].copy_(v_vec)

    def gather_kv(self, layer_idx: int, seq_id: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather contiguous `[num_kv_heads, seq_len, head_dim]` K and V for attention."""
        table = self.sequences[seq_id]
        if table.num_tokens == 0:
            empty = torch.empty((self.num_kv_heads, 0, self.head_dim), dtype=self.dtype, device=self.device)
            return empty, empty

        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        remaining = table.num_tokens
        for bid in table.block_ids:
            take = min(self.block_size, remaining)
            k_parts.append(self.k_cache[layer_idx][bid, :, :take, :])
            v_parts.append(self.v_cache[layer_idx][bid, :, :take, :])
            remaining -= take
        return torch.cat(k_parts, dim=1), torch.cat(v_parts, dim=1)

    def free_sequence(self, seq_id: str) -> None:
        """Decrement refcounts; blocks with ref_count==0 return to free list (retaining prefix hash for reuse until evicted)."""
        table = self.sequences.pop(seq_id, None)
        if table is None:
            return
        for bid in table.block_ids:
            blk = self.blocks[bid]
            blk.ref_count = max(0, blk.ref_count - 1)
            if blk.ref_count == 0:
                # Insert at front so LRU / eviction prefers non-hashed blocks first; pop() takes from tail
                if blk.prefix_hash is not None:
                    self.free_blocks.insert(0, bid)
                else:
                    self.free_blocks.append(bid)
