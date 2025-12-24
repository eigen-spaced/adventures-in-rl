from collections import defaultdict
import gymnasium as gym
import numpy as np

EPSILON_MIN = 0.01
EPSILON_DECAY = 0.997
GAMMA = 0.95
ALPHA = 0.15

NUM_EPISODE = 15000


def discretize(obs):
    # We have 2 state observations
    # position of car along x-axis: -1.2, 0.6
    # velocity of car: -0.07, 0.07
    # 3 action, 0 (coast), 1 (push left), 2 (push right)
    # car_pos_bins = np.linspace(-1.2, 0.6, 40)
    car_vel_bins = np.linspace(-0.07, 0.07, 10)

    # Non-uniform binning
    left_bins = np.linspace(-1.2, -0.7, 7)  # coarse on far left
    middle_bins = np.linspace(-0.7, -0.3, 15)  # dense in the valley/reset zone
    right_bins = np.linspace(-0.3, 0.6, 7)  # coarse on the right
    car_pos_bins = np.concatenate([left_bins, middle_bins[1:], right_bins[1:]])

    car_pos, car_vel = obs

    state = (np.digitize(car_pos, car_pos_bins), np.digitize(car_vel, car_vel_bins))
    return state


def choose_action(env, state, epsilon, q_table):
    # unseen state? just explore
    if state not in q_table:
        return env.action_space.sample()

    # Run epsilon greedy until we have optimal values
    if np.random.random() < epsilon:
        return env.action_space.sample()
    else:
        return np.argmax(q_table[state])


def sarsa_update(
    q_table,
    state,
    action,
    next_state,
    next_action,
    terminated,
    reward,
    visit_counts,
    activate_bonus=False,
):
    beta0 = 1.0

    q_table.setdefault(state, [0, 0, 0])
    q_table.setdefault(next_state, [0, 0, 0])

    bonus = 0.0
    # bonus based rewarding
    if activate_bonus:
        visit_counts[state] += 1
        bonus = beta0 / np.sqrt(visit_counts[state])

    # SARSA target with time-limit masking
    target = (reward + bonus) + (
        0 if terminated else GAMMA * q_table[next_state][next_action]
    )

    q_table[state][action] += ALPHA * (target - q_table[state][action])

    # print(f"pos: {state[0]}| vel: {state[1]} | Visits: {visit_counts[state]} | bonus: {bonus}")


def main():
    env = gym.make("MountainCar-v0", render_mode="human")

    env.reset()

    epsilon = 1.0
    q_table = {}
    visit_counts = defaultdict(int)
    episode_rewards = []

    for episode in range(NUM_EPISODE):
        done = False
        # Override default 200 steps for first 2 eps
        obs, _ = env.reset()
        state = discretize(obs)

        total_reward = 0
        steps = 0

        while not done:
            action = choose_action(env, state, epsilon, q_table)
            next_obs, reward, terminated, truncated, _ = env.step(action)

            next_state = discretize(next_obs)
            next_action = choose_action(env, next_state, epsilon, q_table)

            done = terminated or truncated

            activate_bonus = True if episode < 600 else False

            sarsa_update(
                q_table,
                state,
                action,
                next_state,
                next_action,
                terminated,
                reward,
                visit_counts,
                activate_bonus,
            )

            # FFFFFFFFFF....
            state = next_state
            total_reward += float(reward)
            steps += 1

        episode_rewards.append(total_reward)
        epsilon = max(EPSILON_MIN, epsilon * EPSILON_DECAY)

        # A simple statement to show progress for episodes of 20k steps
        if episode % 50 == 0 and episode != 0:
            print(
                f"Ep {episode:3d} | Avg Returns: {np.mean(episode_rewards[-50:]):6.2f} | ε: {epsilon:.3f}"
            )
        # print(
        #         f"Ep {episode:3d} | Avg Returns: {np.mean(episode_rewards[-1:]):6.2f} | ε: {epsilon:.3f}"
        #     )


if __name__ == "__main__":
    main()
