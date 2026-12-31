"""Fused Triton Paged Decode Attention (PagedAttention with GQA/MQA/MHA online softmax).

Reads non-contiguous physical KV blocks directly from `PagedKVCache` tensors of shape
`[num_blocks, num_kv_heads, block_size, head_dim]` using per-sequence `block_tables`
without ever materializing a `[batch, heads, seq_len]` attention matrix in HBM.
"""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False


def reference_paged_decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Exact FP32-accumulated PagedAttention decode reference supporting MHA/GQA/MQA.

    Args:
        q: Query tensor `[batch, num_q_heads, head_dim]`.
        k_cache: Physical key blocks `[num_blocks, num_kv_heads, block_size, head_dim]`.
        v_cache: Physical value blocks `[num_blocks, num_kv_heads, block_size, head_dim]`.
        block_tables: Int32/Int64 logical->physical block map `[batch, max_num_blocks]`.
        seq_lens: Int32/Int64 valid token count per sequence `[batch]`.
        scale: Attention scale factor (defaults to `1 / sqrt(head_dim)`).
    """
    batch, num_q_heads, head_dim = q.shape
    _, num_kv_heads, block_size, _ = k_cache.shape
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})")
    gqa_group = num_q_heads // num_kv_heads
    inv_sqrt_d = float(scale if scale is not None else (1.0 / math.sqrt(head_dim)))

    out = torch.zeros_like(q, dtype=torch.float32)
    for b in range(batch):
        slen = int(seq_lens[b].item())
        if slen <= 0:
            continue
        num_blks = (slen + block_size - 1) // block_size
        bids = block_tables[b, :num_blks].to(torch.long)
        # Gather `[num_kv_heads, num_blks * block_size, head_dim]` -> slice `[:slen]`
        k_seq = k_cache[bids].permute(1, 0, 2, 3).reshape(num_kv_heads, num_blks * block_size, head_dim)[:, :slen, :]
        v_seq = v_cache[bids].permute(1, 0, 2, 3).reshape(num_kv_heads, num_blks * block_size, head_dim)[:, :slen, :]

        if gqa_group > 1:
            k_seq = k_seq.repeat_interleave(gqa_group, dim=0)
            v_seq = v_seq.repeat_interleave(gqa_group, dim=0)

        qb = q[b].to(torch.float32)  # [num_q_heads, head_dim]
        scores = torch.einsum("hd,hsd->hs", qb, k_seq.to(torch.float32)) * inv_sqrt_d
        probs = torch.softmax(scores, dim=-1)
        out[b] = torch.einsum("hs,hsd->hd", probs, v_seq.to(torch.float32))

    return out.to(q.dtype)


if _HAS_TRITON:

    @triton.jit
    def _paged_decode_attn_kernel(
        Q_ptr,
        K_cache_ptr,
        V_cache_ptr,
        Block_table_ptr,
        Seq_lens_ptr,
        Out_ptr,
        stride_qb,
        stride_qh,
        stride_kb,
        stride_kh,
        stride_ks,
        stride_bt_b,
        stride_ob,
        stride_oh,
        scale,
        GQA_GROUP: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        b_idx = tl.program_id(0)
        qh_idx = tl.program_id(1)
        kvh_idx = qh_idx // GQA_GROUP

        seq_len = tl.load(Seq_lens_ptr + b_idx)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < HEAD_DIM

        q_ptrs = Q_ptr + b_idx * stride_qb + qh_idx * stride_qh + d_offs
        q_vec = tl.load(q_ptrs, mask=d_mask, other=0.0).to(tl.float32)

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        num_blocks = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
        s_offs = tl.arange(0, BLOCK_SIZE)

        for logical_blk in range(0, num_blocks):
            phys_blk = tl.load(Block_table_ptr + b_idx * stride_bt_b + logical_blk)
            token_pos = logical_blk * BLOCK_SIZE + s_offs
            s_mask = token_pos < seq_len

            k_ptrs = (
                K_cache_ptr
                + phys_blk * stride_kb
                + kvh_idx * stride_kh
                + s_offs[:, None] * stride_ks
                + d_offs[None, :]
            )
            v_ptrs = (
                V_cache_ptr
                + phys_blk * stride_kb
                + kvh_idx * stride_kh
                + s_offs[:, None] * stride_ks
                + d_offs[None, :]
            )
            kv_mask = s_mask[:, None] & d_mask[None, :]
            k_blk = tl.load(k_ptrs, mask=kv_mask, other=0.0).to(tl.float32)
            v_blk = tl.load(v_ptrs, mask=kv_mask, other=0.0).to(tl.float32)

            scores = tl.sum(k_blk * q_vec[None, :], axis=1) * scale
            scores = tl.where(s_mask, scores, -float("inf"))

            blk_max = tl.max(scores, axis=0)
            new_m = tl.maximum(m_i, blk_max)
            alpha = tl.exp(m_i - new_m)
            p = tl.exp(scores - new_m)

            acc = acc * alpha + tl.sum(p[:, None] * v_blk, axis=0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            m_i = new_m

        out_vec = acc / tl.maximum(l_i, 1e-12)
        out_ptrs = Out_ptr + b_idx * stride_ob + qh_idx * stride_oh + d_offs
        tl.store(out_ptrs, out_vec.to(Out_ptr.dtype.element_ty), mask=d_mask)


def fused_paged_decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float | None = None,
    num_warps: int = 4,
) -> torch.Tensor:
    """Run Triton online-softmax PagedAttention decode on CUDA, with exact PyTorch fallback on CPU."""
    if not (_HAS_TRITON and q.is_cuda and k_cache.is_cuda and v_cache.is_cuda):
        return reference_paged_decode_attention(q, k_cache, v_cache, block_tables, seq_lens, scale=scale)

    q_c = q.contiguous()
    k_c = k_cache.contiguous()
    v_c = v_cache.contiguous()
    bt_c = block_tables.to(torch.int32).contiguous()
    sl_c = seq_lens.to(torch.int32).contiguous()

    batch, num_q_heads, head_dim = q_c.shape
    _, num_kv_heads, block_size, _ = k_c.shape
    gqa_group = num_q_heads // num_kv_heads
    inv_sqrt_d = float(scale if scale is not None else (1.0 / math.sqrt(head_dim)))

    out = torch.empty_like(q_c)
    block_d = triton.next_power_of_2(head_dim)
    _paged_decode_attn_kernel[(batch, num_q_heads)](
        q_c,
        k_c,
        v_c,
        bt_c,
        sl_c,
        out,
        q_c.stride(0),
        q_c.stride(1),
        k_c.stride(0),
        k_c.stride(1),
        k_c.stride(2),
        bt_c.stride(0),
        out.stride(0),
        out.stride(1),
        inv_sqrt_d,
        GQA_GROUP=gqa_group,
        BLOCK_SIZE=block_size,
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return out
