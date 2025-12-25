import gymnasium as gym
import numpy as np

import pickle

# An intial high epsilon, that will be decayed as learning continues
EPSILON = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.9995
GAMMA = 0.95
ALPHA = 0.2

NUM_EPISODE = 6000

# Create the bin range for our state space
cart_pos_bins = np.linspace(-4.8, 4.8, 8)
cart_vel_bins = np.linspace(-3.0, 3.0, 8)
pole_ang_bins = np.linspace(-0.418, 0.418, 12)
pole_ang_vel_bins = np.linspace(-4.0, 4.0, 12)


def discretize(obs):
    cart_pos, cart_vel, pole_ang, pole_ang_vel = obs

    state = (
        np.digitize(cart_pos, cart_pos_bins),
        np.digitize(cart_vel, cart_vel_bins),
        np.digitize(pole_ang, pole_ang_bins),
        np.digitize(pole_ang_vel, pole_ang_vel_bins),
    )

    return state


def choose_action(state, EPSILON):
    action = 0
    # Run epsilon greedy until we have optimal values
    if np.random.random() < EPSILON:
        action = env.action_space.sample()
    else:
        action = np.argmax(q_table[state])

    return action


def update_q_table(q_table, state, action, next_state, reward, done):
    if done:
        target = reward
    else:
        target = reward + GAMMA * np.max(q_table[next_state])

    td_delta = target - q_table[state][action]
    q_table[state][action] += ALPHA * td_delta


env = gym.make("CartPole-v1", render_mode="human")
env.reset()

q_table = {}
episode_rewards = []
episode_steps = []

for episode in range(NUM_EPISODE):
    total_reward = 0
    steps = 0
    done = False

    obs, _ = env.reset()
    state = discretize(obs)

    while not done:
        if state not in q_table:
            q_table[state] = [0.0, 0.0]

        action = choose_action(state, EPSILON)

        next_obs, reward, terminated, truncated, info = env.step(action)
        next_state = discretize(next_obs)

        if next_state not in q_table:
            q_table[next_state] = [0.0, 0.0]

        # Tried reward shaping but it wasn't really much
        # reward = reward - abs(next_obs[2]) * 3.0 - abs(next_obs[0]) * 0.1
        # reward = max(0.01, reward)

        # Bellman update
        update_q_table(q_table, state, action, next_state, reward, done)

        state = next_state
        total_reward += float(reward)
        steps += 1

        done = terminated or truncated

    episode_rewards.append(total_reward)
    episode_steps.append(steps)

    EPSILON = max(0.05, EPSILON * EPSILON_DECAY)

    if episode % 50 == 0 and episode != 0:
        recent_rewards = episode_rewards[-50:]
        recent_steps = episode_steps[-50:]
        print(
            f"Ep {episode:4d} | Avg Reward: {np.mean(recent_rewards):6.2f} | "
            f"Avg Steps: {np.mean(recent_steps):6.1f} | ε: {EPSILON:.3f}"
        )


weights_path = "classic_control/CartPole/weights/"
with open(f"{weights_path}q_table_final.pkl", "wb") as f:
    pickle.dump(q_table, f)

with open(f"{weights_path}epsisode_rewards.pkl", "wb") as f:
    pickle.dump(episode_rewards, f)

with open(f"{weights_path}episode_steps.pkl", "wb") as f:
    pickle.dump(episode_steps, f)

env.close()
