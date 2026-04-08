"""High-level rollout orchestration utilities."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Dict

import gymnasium as gym
import torch

from .buffers import RolloutBuffer, Transition
from .logging import ExperimentLogger


class RolloutRunner:
    """Manages on-policy rollouts, logging, and optimization hooks."""

    def __init__(
        self,
        env: gym.Env,
        policy: Any,
        buffer: RolloutBuffer,
        logger: ExperimentLogger | None = None,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> None:
        self.env = env
        self.policy = policy
        self.buffer = buffer
        self.logger = logger
        self.gamma = gamma
        self.gae_lambda = gae_lambda

        self.global_step = 0
        self.episode_idx = 0
        self.episode_return = 0.0
        self.obs, _ = self.env.reset()

    def collect(self, n_steps: int) -> RolloutBuffer:
        """Collect rollout data for ``n_steps`` environment interactions."""

        for _ in range(n_steps):
            action, value, log_prob = self.policy.act(self.obs)
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated

            transition = Transition(
                obs=self.obs,
                action=action,
                reward=float(reward),
                done=done,
                value=value,
                log_prob=log_prob,
            )
            self.buffer.add(transition)

            self.episode_return += float(reward)
            self.global_step += 1
            self.obs = next_obs

            if done:
                if self.logger is not None:
                    self.logger.log(
                        step=self.global_step,
                        episode=self.episode_idx,
                        episode_return=self.episode_return,
                    )
                self.obs, _ = self.env.reset()
                self.episode_return = 0.0
                self.episode_idx += 1

        last_value = self.policy.act(self.obs, deterministic=True)[1]
        self.buffer.compute_returns_and_advantages(
            last_value, self.gamma, self.gae_lambda
        )
        return self.buffer

    def update(
        self,
        update_fn: Callable[[Dict[str, torch.Tensor]], Dict[str, float] | float],
        batch_size: int | None = None,
        epochs: int = 1,
    ) -> Dict[str, float]:
        """Run optimization epochs using the provided ``update_fn`` callback."""

        aggregated: Dict[str, list[float]] = {}
        for epoch in range(epochs):
            for batch in self.buffer.get(batch_size):
                torch_batch = {k: torch.as_tensor(v) for k, v in batch.items()}
                metrics = update_fn(torch_batch)
                if isinstance(metrics, dict):
                    for key, value in metrics.items():
                        aggregated.setdefault(key, []).append(float(value))
                else:
                    aggregated.setdefault("loss", []).append(float(metrics))

        averaged = {key: sum(vals) / len(vals) for key, vals in aggregated.items()}
        if self.logger is not None and averaged:
            # self.logger.log(step=self.global_step, **averaged)

            # Instead of: self.logger.log(step=self.global_step, **averaged)
            # Use a prefix to keep CSV/JSON columns organized:
            prefixed_metrics = {f"train/{k}": v for k, v in averaged.items()}
            self.logger.log(step=self.global_step, **prefixed_metrics)

        self.buffer.reset()
        return averaged
