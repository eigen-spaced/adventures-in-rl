from pathlib import Path
from collections import deque

import pandas as pd
import numpy as np
from gymnasium.spaces.utils import flatdim
import torch
import torch.nn as nn
from torch.distributions import Categorical

from src.rl_helpers import (
    ExperimentLogger,
    plot_learning_curves,
    plot_multi_seed_learning_curves,
    make_env,
)


class MLP(nn.Module):
    def __init__(self, input_size, h_size, output_size):
        super().__init__()

        self.fc1 = nn.Linear(input_size, h_size)
        self.fc2 = nn.Linear(h_size, h_size)
        self.fc3 = nn.Linear(h_size, output_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        logits = self.fc3(x)

        return logits


def choose_action(state, actor_nn):
    state_t = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)

    logits = actor_nn(state_t)
    dist = Categorical(logits=logits)
    action = dist.sample()

    return action.item(), dist.log_prob(action), dist.entropy()


def run_episode(
    ep, env, state, actor_nn, critic_nn, actor_optimizer, critic_optimizer, logger
):
    GAMMA = 0.995
    done = False

    # Tracking variables for the logger
    cumulative_reward = 0.0
    total_actor_loss = 0.0
    total_critic_loss = 0.0
    total_entropy = 0.0
    step_count = 0

    while not done:
        action, log_p, entropy = choose_action(state, actor_nn)
        next_state, reward, terminated, truncated, _ = env.step(action)

        done = truncated or terminated

        state_t = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
        state_v = critic_nn(state_t)

        with (
            torch.no_grad()
        ):  # Efficiency tip: don't track gradients for the target guess
            next_state_t = torch.as_tensor(next_state, dtype=torch.float32).unsqueeze(0)
            next_state_v = critic_nn(next_state_t)
            # next_state_v = critic_target_nn(next_state_t)

        if terminated:
            # Pole fell: The future value is exactly 0
            y = torch.tensor([[reward]], dtype=torch.float32)
        else:
            # Either not done, OR truncated (time limit reached)
            # We bootstrap because the pole was still upright!
            y = reward + GAMMA * next_state_v

        sigma = y - state_v

        # Optimization
        critic_loss = sigma**2
        critic_optimizer.zero_grad()
        critic_loss.backward()
        critic_optimizer.step()  # pyright: ignore[reportAttributeAccessIssue]

        # # Entropy regularisation
        # ENTROPY_BETA = 0.01 # increase if entropy still hits zero
        # actor_loss = -(log_p * sigma.detach()) - (ENTROPY_BETA * entropy)

        actor_loss = -(log_p * sigma.detach())
        actor_optimizer.zero_grad()
        actor_loss.backward()
        actor_optimizer.step()  # pyright: ignore[reportAttributeAccessIssue]

        cumulative_reward += float(reward)
        total_actor_loss += actor_loss.item()
        total_critic_loss += critic_loss.item()
        total_entropy += entropy.item()
        step_count += 1

        state = next_state

    # Log at the end of the episode using averages
    logger.log(
        step=ep,
        episode_return=cumulative_reward,
        actor_loss=total_actor_loss / step_count,
        critic_loss=total_critic_loss / step_count,
        entropy=total_entropy / step_count,
    )

    return cumulative_reward


def run():
    seeds = [42, 123, 999, 7, 88]

    session_label = "VAC_Baseline_NoReg"
    session_dir = Path(
        f"runs/{session_label}_{pd.Timestamp.now().strftime('%Y%m%d-%H%M')}"
    )
    session_dir.mkdir(parents=True, exist_ok=True)

    run_histories = []

    for run_idx, seed in enumerate(seeds):
        print(f"\n========== Run {run_idx + 1}: Seed {seed} ==========\n")
        torch.manual_seed(seed)
        np.random.seed(seed)
        env = make_env("CartPole-v1", seed=seed)

        in_size = flatdim(env.observation_space)
        out_size = flatdim(env.action_space)

        ACTOR_ALPHA = 1e-4
        CRITIC_ALPHA = 1e-3
        NUM_EPISODE = 600

        actor_nn = MLP(in_size, 64, out_size)
        critic_nn = MLP(in_size, 64, 1)

        actor_optimizer = torch.optim.Adam(actor_nn.parameters(), lr=ACTOR_ALPHA)
        critic_optimizer = torch.optim.Adam(critic_nn.parameters(), lr=CRITIC_ALPHA)

        logger = ExperimentLogger(run_name=f"seed_{seed}", parent_dir=session_dir)

        history = deque(maxlen=10)

        for ep in range(NUM_EPISODE + 1):
            state, _ = env.reset()

            total_reward = run_episode(
                ep,
                env,
                state,
                actor_nn=actor_nn,
                critic_nn=critic_nn,
                actor_optimizer=actor_optimizer,
                critic_optimizer=critic_optimizer,
                logger=logger,
            )

            history.append(total_reward)

            if ep % 10 == 0:
                avg_rewards = sum(history) / len(history)
                print(f"Ep {ep} | Average Rewards: {avg_rewards:.3f}")

        metrics_df = logger.as_dataframe()
        run_histories.append(metrics_df)

        diag_path = logger.run_dir / f"diagnostics_#{run_idx + 1}.png"

        plot_learning_curves(
            metrics_df,
            metrics=("episode_return", "entropy", "actor_loss", "critic_loss"),
            save_path=diag_path,
            fig_title=f"Seed: {seed}",
        )

    plot_multi_seed_learning_curves(
        run_histories, save_path=session_dir / "session_summary.png"
    )


run()
