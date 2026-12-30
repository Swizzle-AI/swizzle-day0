"""Tests for PagedKVCache and content-addressed prefix caching."""

from __future__ import annotations

import pytest
import torch

from swizzle_day0.kv_cache import PagedKVCache


def test_paged_kv_cache_prefix_reuse_and_free() -> None:
    cache = PagedKVCache(
        num_layers=2,
        num_blocks=8,
        num_kv_heads=2,
        head_dim=8,
        block_size=4,
        dtype=torch.float32,
        device="cpu",
    )
    system_prompt = [10, 20, 30, 40, 50, 60, 70, 80]  # 2 full blocks

    t1, cached1 = cache.allocate_sequence("req-1", system_prompt + [91, 92])
    assert len(t1.block_ids) == 3  # 2 full blocks + 1 partial block
    assert cached1 == 0
    assert cache.prefix_hits == 0
    assert cache.num_free_blocks == 5

    # Second request with identical 8-token system prompt should hit both full blocks!
    t2, cached2 = cache.allocate_sequence("req-2", system_prompt + [99])
    assert len(t2.block_ids) == 3
    assert cached2 == 8
    assert t2.block_ids[0] == t1.block_ids[0]
    assert t2.block_ids[1] == t1.block_ids[1]
    assert t2.block_ids[2] != t1.block_ids[2]
    assert cache.prefix_hits == 2
    assert cache.prefix_hit_rate > 0.0
    assert cache.num_free_blocks == 4

    # Free req-1: shared prefix blocks stay alive (refcount 2 -> 1), partial block freed
    cache.free_sequence("req-1")
    assert cache.num_free_blocks == 5

    # Free req-2: all blocks return to free pool
    cache.free_sequence("req-2")
    assert cache.num_free_blocks == 8
    assert cache.utilization == 0.0


def test_paged_kv_write_gather_and_append() -> None:
    cache = PagedKVCache(
        num_layers=1,
        num_blocks=4,
        num_kv_heads=2,
        head_dim=4,
        block_size=2,
        dtype=torch.float32,
        device="cpu",
    )
    table, _ = cache.allocate_sequence("s1", [1, 2, 3])  # uses 2 blocks (positions 0,1,2)
    # K/V shape per gather: [num_kv_heads, seq_len, head_dim]
    k_in = torch.arange(2 * 3 * 4, dtype=torch.float32).view(2, 3, 4)
    v_in = k_in * 10.0
    for pos in range(3):
        bid = table.block_ids[pos // cache.block_size]
        off = pos % cache.block_size
        cache.write_kv(0, bid, off, k_in[:, pos, :], v_in[:, pos, :])

    k_out, v_out = cache.gather_kv(0, "s1")
    assert torch.allclose(k_out, k_in)
    assert torch.allclose(v_out, v_in)

    # Append 2 more tokens -> crosses block boundary and allocates 3rd block
    bid3, off3 = cache.append_token("s1")
    bid4, off4 = cache.append_token("s1")
    assert off3 == 1
    assert off4 == 0
    assert bid4 != bid3
    assert len(cache.sequences["s1"].block_ids) == 3


def test_paged_kv_oom_raises_cleanly() -> None:
    cache = PagedKVCache(
        num_layers=1,
        num_blocks=1,
        num_kv_heads=1,
        head_dim=4,
        block_size=4,
        dtype=torch.float32,
        device="cpu",
    )
    with pytest.raises(MemoryError, match="exhausted"):
        cache.allocate_sequence("big", [1, 2, 3, 4, 5])
