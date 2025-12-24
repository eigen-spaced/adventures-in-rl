import gymnasium as gym
from gymnasium.spaces.utils import flatdim
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from src.rl_helpers import (ExperimentLogger,
                            plot_learning_curves,
                            plot_advantage_distribution)

np.random.seed(42)

env = gym.make("CartPole-v1", render_mode="human")
state = env.reset()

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

in_size = flatdim(env.observation_space)
out_size = flatdim(env.action_space)
neural_net = MLP(in_size, 64, out_size)
# modifying learning rate beause fuck chatgpt
# 1e-2 to 1e-3
optimizer = torch.optim.Adam(neural_net.parameters(), lr=1e-3)

# Our policy!
def choose_action(state):
    state_t = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)

    logits = neural_net(state_t)
    dist = Categorical(logits=logits)
    action = dist.sample()

    # return entropy so we can fit it into the loss later
    return action.item(), dist.log_prob(action), dist.entropy()


def run_episode(state):
    done = False

    ep_log_probs = []
    ep_rewards   = []
    ep_entropies = []

    while not done:
        action, log_p, entropy = choose_action(state)
        next_state, reward, terminated, truncated, _ = env.step(action)

        ep_log_probs.append(log_p)
        ep_rewards.append(reward)
        ep_entropies.append(entropy)

        done = terminated or truncated
        state = next_state

    return ep_log_probs, ep_rewards, ep_entropies

def compute_returns(batch_rewards):
    GAMMA = 0.995
    batch_returns = []

    for ep_rewards in batch_rewards:
        G = 0
        episode_returns = []

        for r in ep_rewards[::-1]:
            G = r + GAMMA * G
            episode_returns.append(G)

        batch_returns.append(episode_returns[::-1])

    return batch_returns


# Raw REIbatch_returns
# def compute_reinforce_loss(batch_log_probs, batch_returns):
#     loss = 0
#
#     for episode_log_probs, episode_returns in zip(batch_log_probs, batch_returns):
#         for log_p, G in zip(episode_log_probs, episode_returns):
#             loss += -log_p * G
#
#     return loss

# Principled loss
def compute_reinforce_loss(batch_log_probs, batch_returns):

    log_probs = torch.cat([torch.stack(ep) for ep in batch_log_probs])

    returns = torch.tensor(
            [g for ep in batch_returns for g in ep],
            dtype=torch.float32)

    advantages = returns - returns.mean()
    advantages = advantages / (returns.std() + 1e-8)

    policy_loss = -(log_probs * advantages).mean()

    return policy_loss, advantages


NUM_EPISODE = 200 # We'll use number of update steps instead of episodes
RUN_FOLDER = "principled_loss_reinforce_expl"
logger = ExperimentLogger(root_dir="runs", run_name=RUN_FOLDER)
BATCH_SIZE = 30

advantage_buffer = []

for ep in range(NUM_EPISODE):
    batch_rewards = []
    batch_log_probs = []
    batch_entropies = []

    # Storage for batch-wide metrics
    batch_total_returns = []

    for _ in range(BATCH_SIZE):
        state, _ = env.reset()

        ep_log_probs, ep_rewards, ep_entropies = run_episode(state)
        batch_log_probs.append(ep_log_probs)
        batch_rewards.append(ep_rewards)
        batch_entropies.append(ep_entropies)

        # Store the scalar metric for logging
        batch_total_returns.append(sum(ep_rewards))

    batch_returns = compute_returns(batch_rewards)

    optimizer.zero_grad()
    loss, advantages = compute_reinforce_loss(batch_log_probs, batch_returns)
    loss.backward()   # pyright: ignore[reportAttributeAccessIssue]
    optimizer.step()  # pyright: ignore[reportAttributeAccessIssue]

    # total_reward = sum(ep_rewards)
    # avg_entropy = torch.stack(ep_entropies).mean().item()

    # Aggregate Batch Metrics
    avg_batch_reward = sum(batch_total_returns) / BATCH_SIZE
    avg_batch_entropy = torch.cat([torch.stack(ep) for ep in batch_entropies]).mean().item()

    logger.log(
        step=ep, 
        episode_return=avg_batch_reward, 
        loss=loss.item(), 
        entropy=avg_batch_entropy
    )

    # if ep % 10 == 0:
    #     print(f"Ep {ep} | Reward: {total_reward} | Entropy: {avg_entropy:.4f}")

    if ep % 10 == 0:
        print(f"Ep {ep} | Reward: {avg_batch_reward:.3f} | Entropy: {avg_batch_entropy:.4f}")

    # Store advantages for the Histogram
    advantage_buffer.extend(advantages.detach().cpu().numpy().flatten())


metrics_df = logger.as_dataframe()
plot_learning_curves(
    metrics_df, 
    metrics=("episode_return", "entropy"), 
    save_path=f"runs/{RUN_FOLDER}/diagnostics.png"
)

plot_advantage_distribution(advantage_buffer, save_path=f"runs/{RUN_FOLDER}/advantage_historgram.png")
