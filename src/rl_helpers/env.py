"""Environment helpers for Gymnasium-based reinforcement learning tasks."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

import gymnasium as gym


class Policy(Protocol):
    """Minimal protocol that works with the helpers in this module."""

    def act(self, observation: Any) -> Any:  # pragma: no cover - interface only
        ...


def make_env(
    env_id: str,
    seed: int | None = None,
    capture_video: bool = False,
    video_folder: str = "videos",
    stats_window: int = 100,
    **env_kwargs: Any,
) -> gym.Env:
    """Create a Gymnasium environment with useful default wrappers."""

    env = gym.make(env_id, **env_kwargs)
    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)
        env.observation_space.seed(seed)

    env = gym.wrappers.RecordEpisodeStatistics(env, buffer_length=stats_window)

    if capture_video:
        env = gym.wrappers.RecordVideo(env, video_folder=video_folder)

    return env


def _policy_action(policy: Policy | Callable[[Any], Any], observation: Any) -> Any:
    if hasattr(policy, "act"):
        return policy.act(observation)
    return policy(observation)


def evaluate_policy(
    env: gym.Env,
    policy: Policy | Callable[[Any], Any],
    episodes: int = 5,
    render: bool = False,
) -> dict[str, float]:
    """Roll out a policy for a small number of evaluation episodes."""

    returns: list[float] = []
    lengths: list[int] = []
    for _ in range(episodes):
        obs, info = env.reset()
        done = False
        episode_return = 0.0
        episode_length = 0
        while not done:
            action = _policy_action(policy, obs)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_return += float(reward)
            episode_length += 1
            done = terminated or truncated
            if render:
                env.render()
        returns.append(episode_return)
        lengths.append(episode_length)

    return {
        "avg_return": float(sum(returns) / len(returns)),
        "avg_length": float(sum(lengths) / len(lengths)),
        "min_return": float(min(returns)),
        "max_return": float(max(returns)),
    }
