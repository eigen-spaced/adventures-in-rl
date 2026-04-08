import copy
from collections import deque
from gymnasium.spaces.utils import flatdim
import torch
import torch.nn as nn
from torch.distributions import Categorical

from src.rl_helpers import (
    ExperimentLogger,
    plot_learning_curves,
    make_env,
    plot_advantage_distribution,
)


env = make_env("CartPole-v1", seed=42)
in_size = flatdim(env.observation_space)
out_size = flatdim(env.action_space)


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


ACTOR_ALPHA = 1e-4
CRITIC_ALPHA = 1e-3
NUM_EPISODE = 500

actor_nn = MLP(in_size, 64, out_size)
critic_nn = MLP(in_size, 64, 1)

critic_target_nn = copy.deepcopy(critic_nn)
for p in critic_target_nn.parameters():
    p.requires_grad = False

actor_optimizer = torch.optim.Adam(actor_nn.parameters(), lr=ACTOR_ALPHA)
critic_optimizer = torch.optim.Adam(critic_nn.parameters(), lr=CRITIC_ALPHA)


def choose_action(state):
    state_t = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)

    logits = actor_nn(state_t)
    dist = Categorical(logits=logits)
    action = dist.sample()

    return action.item(), dist.log_prob(action), dist.entropy()


config = {
    "algo": "VAC",
    "actor_lr": ACTOR_ALPHA,
    "critic_lr": CRITIC_ALPHA,
    "gamma": 0.995,
    "NUM_EPISODE": 500,
}
RUN_FOLDER = "VAC_CartPole_Target_Critic"
logger = ExperimentLogger(root_dir="runs", run_name=RUN_FOLDER)
logger.save_config(config)


def run_episode(ep, state):
    GAMMA = 0.995
    TAU = 0.05  # Rate of target update per step
    done = False

    # Tracking variables for the logger
    cumulative_reward = 0.0
    total_actor_loss = 0.0
    total_critic_loss = 0.0
    total_entropy = 0.0
    step_count = 0

    while not done:
        action, log_p, entropy = choose_action(state)
        next_state, reward, terminated, truncated, _ = env.step(action)

        done = truncated or terminated

        state_t = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
        state_v = critic_nn(state_t)

        with (
            torch.no_grad()
        ):  # Efficiency tip: don't track gradients for the target guess
            next_state_t = torch.as_tensor(next_state, dtype=torch.float32).unsqueeze(0)
            next_state_v = critic_target_nn(next_state_t)

        # calculate TD
        y = reward if done else reward + GAMMA * next_state_v
        sigma = y - state_v

        # Optimization
        critic_loss = sigma**2
        critic_optimizer.zero_grad()
        critic_loss.backward()
        critic_optimizer.step()  # pyright: ignore[reportAttributeAccessIssue]

        ENTROPY_BETA = 0.01  # Start here, increase if entropy still hits zero
        actor_loss = -(log_p * sigma.detach()) - (ENTROPY_BETA * entropy)

        actor_optimizer.zero_grad()
        actor_loss.backward()
        actor_optimizer.step()  # pyright: ignore[reportAttributeAccessIssue]

        # This ensures the target tracks the online network smoothly
        with torch.no_grad():
            for target_param, online_param in zip(
                critic_target_nn.parameters(), critic_nn.parameters()
            ):
                target_param.data.mul_(1.0 - TAU)
                target_param.data.add_(TAU * online_param.data)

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


history = deque(maxlen=10)

for ep in range(NUM_EPISODE + 1):
    state, _ = env.reset()

    total_reward = run_episode(ep, state)

    history.append(total_reward)

    if ep % 10 == 0:
        avg_rewards = sum(history) / len(history)
        print(f"Ep {ep} | Average Rewards: {avg_rewards:.3f}")


metrics_df = logger.as_dataframe()

diag_path = logger.run_dir / "diagnostics.png"
loss_path = logger.run_dir / "loss.png"

plot_learning_curves(
    metrics_df, metrics=("episode_return", "entropy"), save_path=diag_path
)

plot_learning_curves(
    metrics_df, metrics=("actor_loss", "critic_loss"), save_path=loss_path
)
