"""Buffers that make RL rollouts and training updates easier to manage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Generator, Tuple

import numpy as np


@dataclass
class Transition:
    """Container for a single environment step."""

    obs: np.ndarray
    action: np.ndarray | int | float
    reward: float
    done: bool
    value: float
    log_prob: float


class RolloutBuffer:
    """Fixed-size storage for on-policy trajectories."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.reset()

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self.observations)

    def reset(self) -> None:
        """Remove stored transitions and cached statistics."""

        self.observations: list[np.ndarray] = []
        self.actions: list[np.ndarray | int | float] = []
        self.rewards: list[float] = []
        self.dones: list[bool] = []
        self.values: list[float] = []
        self.log_probs: list[float] = []
        self.returns: np.ndarray | None = None
        self.advantages: np.ndarray | None = None

    def add(self, transition: Transition) -> None:
        """Add a step to the buffer."""

        if len(self) >= self.capacity:
            raise RuntimeError(
                "RolloutBuffer is full; call reset before adding more data"
            )
        self.observations.append(np.asarray(transition.obs))
        self.actions.append(np.asarray(transition.action))
        self.rewards.append(float(transition.reward))
        self.dones.append(bool(transition.done))
        self.values.append(float(transition.value))
        self.log_probs.append(float(transition.log_prob))

    def ready(self) -> bool:
        """Return True when the buffer is full and ready for training."""

        return len(self) == self.capacity

    def compute_returns_and_advantages(
        self,
        last_value: float,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute GAE advantages and bootstrapped returns."""

        size = len(self)
        if size == 0:
            raise RuntimeError("RolloutBuffer is empty")
        values = np.array(self.values + [last_value], dtype=np.float32)
        rewards = np.asarray(self.rewards, dtype=np.float32)
        dones = np.asarray(self.dones, dtype=np.float32)

        advantages = np.zeros(size, dtype=np.float32)
        last_adv = 0.0
        for step in reversed(range(size)):
            mask = 1.0 - dones[step]
            delta = rewards[step] + gamma * values[step + 1] * mask - values[step]
            last_adv = delta + gamma * gae_lambda * mask * last_adv
            advantages[step] = last_adv

        returns = advantages + values[:-1]
        self.returns = returns
        self.advantages = advantages
        return returns, advantages

    def get(
        self, batch_size: int | None = None, shuffle: bool = True
    ) -> Generator[Dict[str, np.ndarray], None, None]:
        """Iterate over the buffer contents in mini-batches."""

        if self.returns is None or self.advantages is None:
            raise RuntimeError(
                "Call compute_returns_and_advantages before iterating over the buffer"
            )

        obs = np.asarray(self.observations)
        actions = np.asarray(self.actions)
        log_probs = np.asarray(self.log_probs, dtype=np.float32)

        data = {
            "obs": obs,
            "actions": actions,
            "values": np.asarray(self.values, dtype=np.float32),
            "log_probs": log_probs,
            "advantages": self.advantages,
            "returns": self.returns,
        }
        indices = np.arange(len(self))
        if shuffle:
            np.random.shuffle(indices)

        if batch_size is None or batch_size >= len(self):
            batch_size = len(self)

        for start in range(0, len(self), batch_size):
            batch_idx = indices[start : start + batch_size]
            yield {key: value[batch_idx] for key, value in data.items()}
