import math

import torch


QUERY_TILE_SIZE = 16
KEY_TILE_SIZE = 16


def _update_online_softmax(scores, v_tile, row_max, row_sum, output_acc):
    new_row_max = torch.maximum(row_max, scores.amax(dim=-1))
    # Express both the previous sums and this tile's weights relative to the new maximum.
    rescale = (row_max - new_row_max).exp()
    weights = (scores - new_row_max.unsqueeze(-1)).exp()

    new_row_sum = rescale * row_sum + weights.sum(dim=-1)
    new_output_acc = rescale.unsqueeze(-1) * output_acc + weights @ v_tile
    return new_row_max, new_row_sum, new_output_acc


def _attention_backward(Q, K, V, output, dO, L, is_causal):
    scale = 1.0 / math.sqrt(Q.shape[-1])
    dtype = torch.promote_types(Q.dtype, torch.float32)
    scores = (Q.to(dtype) @ K.to(dtype).transpose(-2, -1)) * scale
    if is_causal:
        queries = torch.arange(Q.shape[-2], device=Q.device)
        keys = torch.arange(K.shape[-2], device=Q.device)
        scores = scores.masked_fill(queries[:, None] < keys, -math.inf)

    probabilities = (scores - L.unsqueeze(-1)).exp()
    D = (output.to(dtype) * dO.to(dtype)).sum(dim=-1, keepdim=True)
    dV = probabilities.to(dO.dtype).transpose(-2, -1) @ dO
    dP = dO.to(dtype) @ V.to(dtype).transpose(-2, -1)
    dS = (probabilities * (dP - D) * scale).to(Q.dtype)
    dQ = dS @ K
    dK = dS.transpose(-2, -1) @ Q
    return dQ, dK, dV


_compiled_attention_backward = torch.compile(_attention_backward, fullgraph=True)


def _backward_from_context(ctx, grad_output):
    L, Q, K, V, output = ctx.saved_tensors
    backward = _compiled_attention_backward if Q.is_cuda else _attention_backward
    return (*backward(Q, K, V, output, grad_output, L, ctx.is_causal), None)[: len(ctx.needs_input_grad)]


class FlashAttentionPyTorch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        # Part (a) ignores is_causal.
        n_queries, head_dim = Q.shape[-2:]
        n_keys = K.shape[-2]
        value_dim = V.shape[-1]
        scale = 1.0 / math.sqrt(head_dim)
        compute_dtype = torch.promote_types(Q.dtype, torch.float32)

        output = V.new_empty((*Q.shape[:-1], value_dim))
        L = Q.new_empty(Q.shape[:-1], dtype=compute_dtype)

        for q_start in range(0, n_queries, QUERY_TILE_SIZE):
            q_slice = slice(q_start, q_start + QUERY_TILE_SIZE)
            q_tile = Q[..., q_slice, :].to(compute_dtype)

            # One running maximum and softmax denominator per query row.
            row_shape = q_tile.shape[:-1]
            row_max = q_tile.new_full(row_shape, -math.inf)
            row_sum = q_tile.new_zeros(row_shape)
            output_acc = q_tile.new_zeros((*row_shape, value_dim))

            for k_start in range(0, n_keys, KEY_TILE_SIZE):
                k_slice = slice(k_start, k_start + KEY_TILE_SIZE)
                k_tile = K[..., k_slice, :].to(compute_dtype)
                v_tile = V[..., k_slice, :].to(compute_dtype)
                scores = (q_tile @ k_tile.transpose(-2, -1)) * scale

                row_max, row_sum, output_acc = _update_online_softmax(scores, v_tile, row_max, row_sum, output_acc)

            output[..., q_slice, :] = output_acc / row_sum.unsqueeze(-1)
            L[..., q_slice] = row_max + row_sum.log()

        ctx.is_causal = False
        ctx.save_for_backward(L, Q, K, V, output)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        return _backward_from_context(ctx, grad_output)
