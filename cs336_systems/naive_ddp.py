"""Scaffold for Section 5.2, naïve distributed data parallel training."""

import torch
from torch import nn
import torch.distributed as dist
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors


class NaiveDDP(nn.Module):
    def __init__(self, module: nn.Module):
        super().__init__()
        # Register the wrapped model so the optimizer can see its parameters.
        self.module = module
        self._broadcast_parameters()

    def forward(self, *args, **kwargs):
        # The training loop already gives each rank its own slice of the batch.
        return self.module(*args, **kwargs)

    def _broadcast_parameters(self) -> None:
        # TODO: The caller has already initialized the process group and moved
        # the model to this rank's device. Broadcast each parameter in place
        # from rank 0, once at construction. Include frozen parameters.
        # Perform the updates with autograd disabled. All ranks must call the
        # broadcasts in the same order. module.parameters() visits tied weights once.
        # with torch.no_grad():
        #     for param in self.module.parameters():
        #         dist.broadcast(param, src=0)

        with torch.no_grad():
            params = list(self.module.parameters())
            all_tensors = _flatten_dense_tensors(params)
            dist.broadcast(all_tensors, src=0)
            for p, p_ in zip(self.module.parameters(), _unflatten_dense_tensors(all_tensors, params)):
                p.copy_(p_)

    def finish_gradient_synchronization(self) -> None:
        # TODO: This runs after loss.backward() and before optimizer.step().
        # Visit the parameters in the same order on every rank. For each
        # gradient, use a separate all-reduce with SUM, then divide the result
        # in place by the number of ranks to get the average gradient.
        # Skip missing gradients when they are missing on every rank, as with
        # frozen parameters. Each rank must issue the same collectives.
        
        # for param in self.module.parameters():
        #     if param.grad is None: continue
        #     dist.all_reduce(param.grad)
        #     param.grad /= dist.get_world_size()

        grads = [p.grad for p in self.module.parameters() if p.grad is not None]

        flat = _flatten_dense_tensors(grads)
        dist.all_reduce(flat)
        flat /= dist.get_world_size()

        for grad, avg_grad in zip(grads, _unflatten_dense_tensors(flat, grads)):
            grad.copy_(avg_grad)
