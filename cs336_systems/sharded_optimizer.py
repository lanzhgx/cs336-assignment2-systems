"""Shard optimizer state across replicas of a model."""

from typing import Any

import torch
import torch.distributed as dist
from torch.optim import Optimizer


class ShardedOptimizer(Optimizer):
    """Keep the full parameter groups here and update only this rank's share."""

    def __init__(self, params, optimizer_cls: type[Optimizer], **kwargs: Any):
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self._owner_by_parameter: dict[torch.Tensor, int] = {}
        self._local_optimizer: Optimizer | None = None

        # PyTorch calls our add_param_group() to register the initial groups.
        # Those calls record the owners before we construct the local optimizer.
        super().__init__(params, defaults=kwargs.copy())

        local_groups = []
        for full_group in self.param_groups:
            local_groups.append(self._make_local_group(full_group))
        self._local_optimizer = optimizer_cls(local_groups, **kwargs)

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        # Store the full group so zero_grad() clears every local model gradient.
        super().add_param_group(param_group)

        # Continue round-robin from the parameters in earlier groups.
        for parameter in param_group["params"]:
            parameter_index = len(self._owner_by_parameter)
            owner_rank = parameter_index % self.world_size
            self._owner_by_parameter[parameter] = owner_rank

        # A group added after construction also needs to reach the running optimizer.
        if self._local_optimizer is not None:
            local_group = self._make_local_group(param_group)
            self._local_optimizer.add_param_group(local_group)

    def _make_local_group(self, full_group: dict[str, Any]) -> dict[str, Any]:
        owned_parameters = []
        for parameter in full_group["params"]:
            if self._owner_by_parameter[parameter] == self.rank:
                owned_parameters.append(parameter)

        # Keep the group's settings and reuse the original parameter tensors.
        local_group = full_group.copy()
        local_group["params"] = owned_parameters
        return local_group

    def step(self, closure=None, **kwargs: Any):
        assert self._local_optimizer is not None
        result = self._local_optimizer.step(closure=closure, **kwargs)
        self._broadcast_updated_parameters()
        return result

    @torch.no_grad()
    def _broadcast_updated_parameters(self) -> None:
        # All ranks visit the same parameters in the same order. Each owner's
        # updated value is copied in place into the other model replicas.
        for parameter, owner_rank in self._owner_by_parameter.items():
            dist.broadcast(parameter, src=owner_rank)
