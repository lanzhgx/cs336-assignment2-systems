"""Fully sharded data parallel training for the assignment's Linear and Embedding layers."""

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn

from cs336_basics.model import Embedding, Linear


class _ShardedLayerFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weight_shard, layer):
        ctx.layer = layer
        # Save only what backward needs to reconstruct this layer's computation.
        ctx.save_for_backward(inputs, weight_shard)
        full_weight = layer.gather_weight(layer.compute_dtype)
        return layer.compute(inputs, full_weight)

    @staticmethod
    def backward(ctx, grad_output):
        layer = ctx.layer
        inputs, _ = ctx.saved_tensors
        needs_input_grad, needs_weight_grad, _ = ctx.needs_input_grad

        full_weight = layer.gather_weight(layer.compute_dtype)
        with torch.enable_grad():
            # Use temporary leaves to compute the same local gradients as an
            # ordinary layer. Token IDs are integer tensors with no gradient.
            local_inputs = inputs.detach().requires_grad_(needs_input_grad)
            local_weight = full_weight.detach().requires_grad_(needs_weight_grad)
            output = layer.compute(local_inputs, local_weight)

            targets = []
            if needs_input_grad:
                targets.append(local_inputs)
            if needs_weight_grad:
                targets.append(local_weight)
            local_gradients = iter(torch.autograd.grad(output, targets, grad_output))

        input_gradient = next(local_gradients) if needs_input_grad else None
        weight_gradient = None
        if needs_weight_grad:
            full_gradient = next(local_gradients)
            weight_gradient = layer.reduce_scatter_gradient(full_gradient)

        # Return one entry for each argument to apply(inputs, weight_shard, layer).
        return input_gradient, weight_gradient, None


class _ShardedLayer(nn.Module):
    def __init__(self, layer, rank: int, world_size: int, compute_dtype: torch.dtype | None):
        # Initialize the module without calling Linear or Embedding's
        # constructor, which would allocate a fresh full weight.
        nn.Module.__init__(self)
        self.world_size = world_size
        self.full_weight_shape = layer.weight.shape
        self.compute_dtype = compute_dtype or layer.weight.dtype

        full_rows = self.full_weight_shape[0]
        self.rows_per_rank = (full_rows + world_size - 1) // world_size
        first_row = rank * self.rows_per_rank
        last_row = first_row + self.rows_per_rank
        shard = layer.weight.detach()[first_row:last_row].to(torch.float32).clone()
        missing_rows = self.rows_per_rank - shard.shape[0]
        if missing_rows:
            shard = F.pad(shard, (0, 0, 0, missing_rows))
        self.weight = nn.Parameter(shard, requires_grad=layer.weight.requires_grad)
        self._pending_gather: tuple[Tensor, list[Tensor], dist.Work] | None = None

    def _start_gather(self, dtype: torch.dtype) -> tuple[Tensor, list[Tensor], dist.Work]:
        # The optimizer's shard stays in FP32. Only the communicated copy is cast.
        local_shard = self.weight.detach().to(dtype)
        gathered_shards = [torch.empty_like(local_shard) for _ in range(self.world_size)]
        work = dist.all_gather(gathered_shards, local_shard, async_op=True)
        return local_shard, gathered_shards, work

    def prefetch_weight(self) -> None:
        if self._pending_gather is None:
            self._pending_gather = self._start_gather(self.compute_dtype)

    def gather_weight(self, dtype: torch.dtype) -> Tensor:
        if self._pending_gather is not None and dtype == self.compute_dtype:
            local_shard, gathered_shards, work = self._pending_gather
            self._pending_gather = None
        else:
            local_shard, gathered_shards, work = self._start_gather(dtype)
        # Keep the send buffer alive until the asynchronous collective is done.
        work.wait()
        del local_shard
        full_weight = torch.cat(gathered_shards, dim=0)
        return full_weight[: self.full_weight_shape[0]]

    def reduce_scatter_gradient(self, full_gradient: Tensor) -> Tensor:
        # Each rank has a full gradient for its own batch. Sum those gradients,
        # but receive only the rows belonging to this rank.
        full_gradient = full_gradient.to(self.weight.dtype).contiguous()
        padded_rows = self.rows_per_rank * self.world_size
        missing_rows = padded_rows - full_gradient.shape[0]
        if missing_rows:
            full_gradient = F.pad(full_gradient, (0, 0, 0, missing_rows))

        local_gradient = torch.empty_like(self.weight)
        dist.reduce_scatter_tensor(local_gradient, full_gradient, op=dist.ReduceOp.SUM)
        return local_gradient.div_(self.world_size)

    def forward(self, inputs: Tensor) -> Tensor:
        return _ShardedLayerFunction.apply(inputs, self.weight, self)


class _ShardedLinear(_ShardedLayer, Linear):
    def compute(self, inputs: Tensor, full_weight: Tensor) -> Tensor:
        return F.linear(inputs.to(full_weight.dtype), full_weight)


class _ShardedEmbedding(_ShardedLayer, Embedding):
    def compute(self, inputs: Tensor, full_weight: Tensor) -> Tensor:
        return F.embedding(inputs, full_weight)


class FSDP(nn.Module):
    def __init__(self, module: nn.Module, compute_dtype: torch.dtype | None = None):
        super().__init__()
        rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.module = module
        # Prefetching assumes later passes follow the first pass's layer order.
        self._forward_order: list[_ShardedLayer] = []
        self._forward_index: int | None = None
        self._record_forward_order = False

        # Keep each layer's original name, so linear1.weight is still called
        # linear1.weight. Norms and other layers keep their full parameters.
        for name, layer in list(module.named_modules()):
            if isinstance(layer, Linear):
                replacement = _ShardedLinear(layer, rank, self.world_size, compute_dtype)
            elif isinstance(layer, Embedding):
                replacement = _ShardedEmbedding(layer, rank, self.world_size, compute_dtype)
            else:
                continue

            replacement.train(layer.training)
            replacement.register_forward_hook(self._prefetch_after_forward)
            if name:
                module.set_submodule(name, replacement)
            else:
                self.module = replacement

        sharded_weights = {layer.weight for layer in self.module.modules() if isinstance(layer, _ShardedLayer)}
        self._replicated_parameters = [parameter for parameter in self.module.parameters() if parameter not in sharded_weights]

    def _prefetch_after_forward(self, layer, inputs, output) -> None:
        if self._forward_index is None:
            return
        if self._record_forward_order:
            # Module registration order can differ from actual execution order.
            self._forward_order.append(layer)
        else:
            # After layer i finishes, layer i+1 can compute while i+2 gathers.
            next_to_prefetch = self._forward_index + 2
            if next_to_prefetch < len(self._forward_order):
                self._forward_order[next_to_prefetch].prefetch_weight()
        self._forward_index += 1

    def forward(self, *inputs, **kwargs):
        self._record_forward_order = not self._forward_order
        # Queue the first two layers in order. The later layers get their
        # prefetch from the forward hook on the layer two positions earlier.
        if not self._record_forward_order:
            for layer in self._forward_order[:2]:
                layer.prefetch_weight()
        self._forward_index = 0
        try:
            return self.module(*inputs, **kwargs)
        finally:
            self._forward_index = None

    @torch.no_grad()
    def finish_gradient_synchronization(self) -> None:
        # Sharded gradients were averaged in backward. Replicated weights
        # such as RMSNorm still need their usual DDP gradient average.
        for parameter in self._replicated_parameters:
            if parameter.grad is not None:
                dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
                parameter.grad.div_(self.world_size)

    @torch.no_grad()
    def gather_full_params(self) -> dict[str, Tensor]:
        """Reconstruct the full FP32 parameters for comparison in the tests."""
        full_params = {}
        for name, parameter in self.module.named_parameters():
            layer_name, _, _ = name.rpartition(".")
            layer = self.module.get_submodule(layer_name)
            if isinstance(layer, _ShardedLayer) and parameter is layer.weight:
                full_params[name] = layer.gather_weight(parameter.dtype)
            else:
                full_params[name] = parameter.detach().clone()
        return full_params
