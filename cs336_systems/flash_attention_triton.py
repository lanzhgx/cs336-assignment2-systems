"""Triton FlashAttention-2 forward pass and optional tiled backward pass."""

import math

import torch
import triton
import triton.language as tl

from cs336_systems.flash_attention import _backward_from_context


@triton.jit
def _flash_forward(
    Q, K, V, output, L, NQ: tl.constexpr, NK: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr, BD: tl.constexpr, CAUSAL: tl.constexpr
):
    q_start = tl.program_id(0) * BQ
    batch = tl.program_id(1)
    q_block = tl.make_block_ptr(Q + batch * NQ * D, (NQ, D), (D, 1), (q_start, 0), (BQ, BD), (1, 0))
    k_block = tl.make_block_ptr(K + batch * NK * D, (NK, D), (D, 1), (0, 0), (BK, BD), (1, 0))
    v_block = tl.make_block_ptr(V + batch * NK * D, (NK, D), (D, 1), (0, 0), (BK, BD), (1, 0))
    o_block = tl.make_block_ptr(output + batch * NQ * D, (NQ, D), (D, 1), (q_start, 0), (BQ, BD), (1, 0))

    q = tl.load(q_block, boundary_check=(0, 1), padding_option="zero")
    q_idx = q_start + tl.arange(0, BQ)
    k_offsets = tl.arange(0, BK)
    row_max = tl.full((BQ,), -float("inf"), tl.float32)
    row_sum = tl.full((BQ,), 0, tl.float32)
    acc = tl.full((BQ, BD), 0, tl.float32)

    k_end = NK
    if CAUSAL:
        k_end = tl.minimum(NK, q_start + BQ)
    for k_start in range(0, k_end, BK):
        k = tl.load(k_block, boundary_check=(0, 1), padding_option="zero")
        v = tl.load(v_block, boundary_check=(0, 1), padding_option="zero")
        k_idx = k_start + k_offsets
        scores = tl.dot(q, tl.trans(k), input_precision="tf32x3") * SCALE
        valid = k_idx[None, :] < NK
        if CAUSAL:
            valid = valid & (q_idx[:, None] >= k_idx[None, :])
        scores = tl.where(valid, scores, -float("inf"))

        new_max = tl.maximum(row_max, tl.max(scores, 1))
        rescale = tl.exp(row_max - new_max)
        weights = tl.exp(scores - new_max[:, None])
        row_sum = rescale * row_sum + tl.sum(weights, 1)
        acc = tl.dot(weights.to(v.dtype), v, acc=acc * rescale[:, None], input_precision="tf32x3")
        row_max = new_max

        k_block = tl.advance(k_block, (BK, 0))
        v_block = tl.advance(v_block, (BK, 0))

    tl.store(o_block, (acc / row_sum[:, None]).to(output.dtype.element_ty), boundary_check=(0, 1))
    tl.store(L + batch * NQ + q_idx, row_max + tl.log(row_sum), q_idx < NQ)


@triton.jit
def _load_rows(ptr, rows, cols, N: tl.constexpr, D: tl.constexpr):
    return tl.load(ptr + rows[:, None] * D + cols[None, :], (rows[:, None] < N) & (cols[None, :] < D), 0)


@triton.jit
def _store_rows(ptr, rows, cols, values, N: tl.constexpr, D: tl.constexpr):
    tl.store(ptr + rows[:, None] * D + cols[None, :], values, (rows[:, None] < N) & (cols[None, :] < D))


@triton.jit
def _backward_row_dot(output, DO, ROW_DOT, NQ: tl.constexpr, D: tl.constexpr, BD: tl.constexpr):
    batch = tl.program_id(1)
    rows = tl.program_id(0) * 16 + tl.arange(0, 16)
    cols = tl.arange(0, BD)
    o = _load_rows(output + batch * NQ * D, rows, cols, NQ, D).to(tl.float32)
    do = _load_rows(DO + batch * NQ * D, rows, cols, NQ, D).to(tl.float32)
    tl.store(ROW_DOT + batch * NQ + rows, tl.sum(o * do, 1), rows < NQ)


@triton.jit
def _flash_backward(
    Q,
    K,
    V,
    DO,
    L,
    ROW_DOT,
    DQ,
    DK,
    DV,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    D: tl.constexpr,
    SCALE: tl.constexpr,
    B: tl.constexpr,
    BD: tl.constexpr,
    CAUSAL: tl.constexpr,
    QUERY_GRAD: tl.constexpr,
):
    start = tl.program_id(0) * B
    batch = tl.program_id(1)
    q_offset = batch * NQ * D
    k_offset = batch * NK * D
    seq_offsets = tl.arange(0, B)
    cols = tl.arange(0, BD)
    grad = tl.full((B, BD), 0, tl.float32)

    if QUERY_GRAD:
        q_rows = start + seq_offsets
        q = _load_rows(Q + q_offset, q_rows, cols, NQ, D)
        do = _load_rows(DO + q_offset, q_rows, cols, NQ, D)
        lse = tl.load(L + batch * NQ + q_rows, q_rows < NQ, 0)
        row_dot = tl.load(ROW_DOT + batch * NQ + q_rows, q_rows < NQ, 0)
        first = 0
        last = NK
        if CAUSAL:
            last = tl.minimum(NK, start + B)
    else:
        k_rows = start + seq_offsets
        k = _load_rows(K + k_offset, k_rows, cols, NK, D)
        v = _load_rows(V + k_offset, k_rows, cols, NK, D)
        dv = tl.full((B, BD), 0, tl.float32)
        first = 0
        if CAUSAL:
            first = start
        last = NQ

    for tile_start in range(first, last, B):
        if QUERY_GRAD:
            k_rows = tile_start + seq_offsets
            k = _load_rows(K + k_offset, k_rows, cols, NK, D)
            v = _load_rows(V + k_offset, k_rows, cols, NK, D)
        else:
            q_rows = tile_start + seq_offsets
            q = _load_rows(Q + q_offset, q_rows, cols, NQ, D)
            do = _load_rows(DO + q_offset, q_rows, cols, NQ, D)
            lse = tl.load(L + batch * NQ + q_rows, q_rows < NQ, 0)
            row_dot = tl.load(ROW_DOT + batch * NQ + q_rows, q_rows < NQ, 0)

        scores = tl.dot(q, tl.trans(k), input_precision="tf32x3") * SCALE
        valid = (q_rows[:, None] < NQ) & (k_rows[None, :] < NK)
        if CAUSAL:
            valid = valid & (q_rows[:, None] >= k_rows[None, :])
        p = tl.exp(tl.where(valid, scores - lse[:, None], -float("inf")))
        dp = tl.dot(do, tl.trans(v), input_precision="tf32x3")
        ds = (p * (dp - row_dot[:, None]) * SCALE).to(q.dtype)
        if QUERY_GRAD:
            grad = tl.dot(ds, k, acc=grad, input_precision="tf32x3")
        else:
            grad = tl.dot(tl.trans(ds), q, acc=grad, input_precision="tf32x3")
            dv = tl.dot(tl.trans(p.to(do.dtype)), do, acc=dv, input_precision="tf32x3")

    if QUERY_GRAD:
        _store_rows(DQ + q_offset, q_rows, cols, grad, NQ, D)
    else:
        _store_rows(DK + k_offset, k_rows, cols, grad, NK, D)
        _store_rows(DV + k_offset, k_rows, cols, dv, NK, D)


def _triton_backward(Q, K, V, output, dO, L, is_causal):
    nq, d = Q.shape[-2:]
    nk = K.shape[-2]
    batch = Q.numel() // (nq * d)
    dO = dO.contiguous()
    dQ, dK, dV = (torch.empty_like(x) for x in (Q, K, V))
    row_dot = torch.empty_like(L)
    bd = max(16, triton.next_power_of_2(d))
    _backward_row_dot[(triton.cdiv(nq, 16), batch)](output, dO, row_dot, nq, d, bd)
    tile = 64 if Q.dtype == torch.bfloat16 else 32
    for query_grad, rows in ((True, nq), (False, nk)):
        _flash_backward[(triton.cdiv(rows, tile), batch)](
            Q,
            K,
            V,
            dO,
            L,
            row_dot,
            dQ,
            dK,
            dV,
            nq,
            nk,
            d,
            1 / math.sqrt(d),
            tile,
            bd,
            is_causal,
            query_grad,
        )
    return dQ, dK, dV


class FlashAttentionTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        Q, K, V = (x.contiguous() for x in (Q, K, V))
        nq, d = Q.shape[-2:]
        nk = K.shape[-2]
        if K.shape != V.shape or Q.shape[:-2] != K.shape[:-2] or d != K.shape[-1]:
            raise ValueError("Triton attention requires matching batch and head dimensions for Q, K, and V")
        if d < 1 or nq < 1 or nk < 1:
            raise ValueError("Triton attention requires nonempty sequence and head dimensions")
        if Q.dtype not in (torch.bfloat16, torch.float32) or Q.dtype != K.dtype or Q.dtype != V.dtype:
            raise ValueError("Triton attention requires Q, K, and V to all be BF16 or all be FP32")
        output = torch.empty_like(Q)
        L = Q.new_empty(Q.shape[:-1], dtype=torch.float32)
        bq, bk = (64, 64) if Q.dtype == torch.bfloat16 else (32, 32)
        bd = max(16, triton.next_power_of_2(d))
        batch = Q.numel() // (nq * d)
        _flash_forward[(triton.cdiv(nq, bq), batch)](Q, K, V, output, L, nq, nk, d, 1 / math.sqrt(d), bq, bk, bd, is_causal)
        ctx.is_causal = is_causal
        ctx.save_for_backward(L, Q, K, V, output)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        return _backward_from_context(ctx, grad_output)


class FlashAttentionTritonBackward(FlashAttentionTriton):
    @staticmethod
    def backward(ctx, grad_output):
        L, Q, K, V, output = ctx.saved_tensors
        grads = _triton_backward(Q, K, V, output, grad_output, L, ctx.is_causal)
        return (*grads, None)[: len(ctx.needs_input_grad)]
