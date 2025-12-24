"""Torch-based policy/value network helpers."""

from __future__ import annotations

from typing import Iterable, Sequence, Tuple

import torch
import torch.nn as nn
from torch.distributions import Categorical


Activation = type[nn.Module]


def build_mlp(
    input_dim: int,
    output_dim: int,
    hidden_sizes: Sequence[int] = (64, 64),
    activation: Activation = nn.Tanh,
    output_activation: Activation | None = None,
) -> nn.Sequential:
    """Return a simple multilayer perceptron."""

    layers: list[nn.Module] = []
    prev_dim = input_dim
    for size in hidden_sizes:
        layers.append(nn.Linear(prev_dim, size))
        layers.append(activation())
        prev_dim = size
    layers.append(nn.Linear(prev_dim, output_dim))
    if output_activation is not None:
        layers.append(output_activation())
    return nn.Sequential(*layers)


class PolicyValueNet(nn.Module):
    """Shared backbone network with separate policy and value heads."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: Sequence[int] = (64, 64),
        activation: Activation = nn.Tanh,
    ) -> None:
        super().__init__()
        self.policy = build_mlp(obs_dim, action_dim, hidden_sizes, activation)
        self.value = build_mlp(obs_dim, 1, hidden_sizes, activation)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.policy(obs)
        values = self.value(obs).squeeze(-1)
        return logits, values

    @torch.no_grad()
    def act(
        self, obs: torch.Tensor | Iterable[float], deterministic: bool = False
    ) -> Tuple[int, float, float]:
        """Return an action, predicted value, and log probability."""

        obs_tensor = (
            obs
            if isinstance(obs, torch.Tensor)
            else torch.as_tensor(obs, dtype=torch.float32)
        )
        if obs_tensor.ndim == 1:
            obs_tensor = obs_tensor.unsqueeze(0)
        logits, values = self.forward(obs_tensor)
        dist = Categorical(logits=logits)
        if deterministic:
            action = torch.argmax(dist.probs, dim=-1)
        else:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        return (
            int(action.item()),
            float(values.squeeze(0).item()),
            float(log_prob.squeeze(0).item()),
        )
