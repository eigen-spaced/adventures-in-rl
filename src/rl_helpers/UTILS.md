# RL Helper Utilities

This folder contains lightweight, plug-and-play helpers that can sit next to any Gymnasium-based RL project. They focus on the common plumbing required to gather rollouts, optimize a policy/value network, log results, and store experiment artifacts.

## Modules at a Glance

| Module | What it covers |
| --- | --- |
| `rl_helpers.env` | `make_env` wrapper w/ seeding + statistics and an `evaluate_policy` helper. |
| `rl_helpers.models` | Torch building blocks: `build_mlp` and a shared `PolicyValueNet` actor-critic head. |
| `rl_helpers.buffers` | `Transition` dataclass plus an on-policy `RolloutBuffer` that computes returns & GAE advantages. |
| `rl_helpers.runners` | `RolloutRunner` orchestrates data collection + calls into a user-provided update step. |
| `rl_helpers.logging` | `ExperimentLogger` writes JSONL metric streams and `plot_learning_curves` renders quick diagnostics. |
| `rl_helpers.persistence` | `RunManager` stores configs, checkpoints, and metadata alongside metrics. |

## Quick Start Example

```python
import torch
from torch.optim import Adam

from rl_helpers import (
    PolicyValueNet,
    RolloutBuffer,
    RolloutRunner,
    ExperimentLogger,
    RunManager,
    make_env,
    plot_learning_curves,
)

# 1) Environment + networks
env = make_env("CartPole-v1", seed=42)
obs_dim = env.observation_space.shape[0]
action_dim = env.action_space.n
policy = PolicyValueNet(obs_dim, action_dim)
optimizer = Adam(policy.parameters(), lr=3e-4)

# 2) Helper objects
default_buffer = RolloutBuffer(capacity=2048)
logger = ExperimentLogger(root_dir="runs", run_name="ppo-cartpole")
run_manager = RunManager(root_dir="runs", run_name="ppo-cartpole")
run_manager.save_config({"env": "CartPole-v1", "steps_per_update": 2048})
runner = RolloutRunner(env, policy, default_buffer, logger)

# 3) Training loop
for update in range(10):
    runner.collect(n_steps=2048)

    def update_step(batch):
        # Typical PPO-style surrogate objective
        logits, values = policy(batch["obs"].float())
        probs = torch.distributions.Categorical(logits=logits)
        entropy = probs.entropy().mean()
        log_probs = probs.log_prob(batch["actions"].long())
        ratios = (log_probs - batch["log_probs"]).exp()
        adv = (batch["advantages"] - batch["advantages"].mean()) / (batch["advantages"].std() + 1e-8)
        clip_adv = torch.clamp(ratios, 0.8, 1.2) * adv
        policy_loss = -(torch.min(ratios * adv, clip_adv)).mean()
        value_loss = 0.5 * (batch["returns"] - values).pow(2).mean()
        loss = policy_loss + 0.5 * value_loss - 0.01 * entropy

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return {"loss": loss.item(), "policy_loss": policy_loss.item(), "value_loss": value_loss.item()}

    runner.update(update_step, batch_size=256, epochs=4)

# 4) Plot diagnostics
metrics_df = logger.as_dataframe()
plot_learning_curves(metrics_df, metrics=("episode_return", "loss"), save_path="runs/ppo-cartpole/curves.png")
```

### Notes on the Example
- `RolloutRunner.collect` always fills the buffer with raw transitions and computes advantages/returns using the provided `gamma` and `gae_lambda` values.
- The `update_step` callback receives PyTorch tensors for each batch. Return either a single loss value or a dict of scalar metrics to feed into the logger.
- `ExperimentLogger` writes `metrics.jsonl` inside `runs/<run_name>`; `plot_learning_curves` consumes its dataframe output directly.

## Logging, Plotting, and Saving
- Use `ExperimentLogger.log(step=..., episode_return=..., loss=...)` whenever you want to store a scalar metric. All logs go into JSON Lines so you can stream them with tools like `tail`.
- `plot_learning_curves` accepts either the DataFrame from `logger.as_dataframe()` or any iterable of dicts with a `step` key. Provide the metric names you would like to visualize.
- `RunManager.save_checkpoint(model, optimizer, step, **metadata)` stores state dicts plus any metadata you want to keep (hyperparameters, git SHA, etc.). You can rehydrate with `RunManager.load_checkpoint(...)`.

## Evaluating Policies
- `evaluate_policy` rolls out a trained policy for a fixed number of episodes and reports average return/length boundaries. Pass either a callable `(obs) -> action` or an object exposing `.act(obs)`.

## Requirements
- `requirements.txt` lists all extra packages used by the helpers (Gymnasium + NumPy assumed to be installed already).

Feel free to mix and match modules. Each helper is standalone, so you can bring only what you need into an existing RL project without changing its structure.
