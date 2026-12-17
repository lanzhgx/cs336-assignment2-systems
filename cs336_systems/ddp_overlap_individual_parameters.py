"""Scaffold for DDP with one asynchronous all-reduce per parameter."""

import torch
import torch.distributed as dist
from torch import Tensor, nn


class OverlapDDP(nn.Module):
    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module
        with torch.no_grad():
            for param in self.module.parameters():
                dist.broadcast(param, src=0)

        self._pending: list[tuple[Tensor, dist.Work]] = []
        for param in self.module.parameters():
            if param.requires_grad:
                param.register_post_accumulate_grad_hook(self._on_gradient_ready)

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def _on_gradient_ready(self, param: Tensor) -> None:
        # This hook receives the parameter. Its accumulated gradient is in param.grad.
        # TODO: Start one SUM all-reduce on that gradient with async_op=True.
        # Save (gradient, work_handle) in self._pending and return immediately
        # so autograd can continue computing gradients for other parameters.
        # Every rank must issue the collectives in the same order.
        handle = dist.all_reduce(param.grad, async_op=True)
        self._pending.append((param.grad, handle))


    def finish_gradient_synchronization(self) -> None:
        # Called after loss.backward() and before optimizer.step().
        # TODO: For each pending gradient, wait on its handle before dividing
        # the gradient in place by the world size. Clear self._pending when
        # done so the next training step starts with an empty list.
        for grad, handle in self._pending:
            handle.wait()
            grad /= dist.get_world_size()
        self._pending.clear()
