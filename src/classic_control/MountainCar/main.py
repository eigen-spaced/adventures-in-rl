from collections import defaultdict, deque
import numpy as np

from src.rl_helpers import (
    ExperimentLogger,
    plot_learning_curves,
    make_env,
)

EPSILON_MIN = 0.00
EPSILON_DECAY = 0.997
GAMMA = 0.95

NUM_EPISODE = 10000


def discretize(obs):
    # We have 2 state observations
    # position of car along x-axis: -1.2, 0.6
    # velocity of car: -0.07, 0.07
    # 3 action, 0 (coast), 1 (push left), 2 (push right)
    car_pos_bins = np.linspace(-1.2, 0.6, 30)
    car_vel_bins = np.linspace(-0.07, 0.07, 30)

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


def get_q_metrics(q_table):
    if not q_table:
        return 0.0, 0.0

    # Extract all Q-values from the dictionary
    # q_table.values() returns lists like [q1, q2, q3]
    all_values = np.array(list(q_table.values()))

    max_q = np.max(all_values)  # The single best value in the whole table
    mean_q = np.mean(all_values)  # The average "worth" of all discovered states

    return max_q, mean_q


def sarsa_update(
    q_table,
    state,
    action,
    next_state,
    next_action,
    terminated,
    reward,
    visit_counts,
    alpha,
    beta,
):
    # bonus based rewarding
    visit_counts[state] += 1
    bonus = beta / np.sqrt(visit_counts[state])

    # SARSA target with time-limit masking
    target = (reward + bonus) + (
        0 if terminated else GAMMA * q_table[next_state][next_action]
    )

    td_error = target - q_table[state][action]
    q_table[state][action] += alpha * td_error

    return td_error


def main():
    env = make_env("MountainCar-v0", seed=42)

    env.reset()

    epsilon = 1.0
    beta = 1.0
    INITIAL_ALPHA = 0.2
    alpha = INITIAL_ALPHA

    q_table = defaultdict(lambda: [0.1, 0.1, 0.1])
    # q_table = {}
    visit_counts = defaultdict(int)
    returns = deque(maxlen=10)
    td_error_rate = deque(maxlen=10)

    logger = ExperimentLogger(run_name="MountainCar_SARSA")

    for ep in range(NUM_EPISODE + 1):
        done = False
        # Override default 200 steps for first 2 eps
        obs, _ = env.reset()
        state = discretize(obs)

        total_reward = 0
        steps = 0
        running_td_sum = 0

        action = choose_action(env, state, epsilon, q_table)

        while not done:
            next_obs, reward, terminated, truncated, _ = env.step(action)

            next_state = discretize(next_obs)
            next_action = choose_action(env, next_state, epsilon, q_table)

            done = terminated or truncated

            td_error = sarsa_update(
                q_table,
                state,
                action,
                next_state,
                next_action,
                terminated,
                reward,
                visit_counts,
                alpha,
                beta,
            )

            state = next_state
            action = next_action

            total_reward += float(reward)
            running_td_sum += td_error

            steps += 1

        returns.append(total_reward)
        td_error_rate.append(running_td_sum / steps)

        epsilon = 0 if ep > (NUM_EPISODE - 4000) else max(EPSILON_MIN, epsilon * EPSILON_DECAY)
        beta = max(0.001, beta * 0.995)
        alpha = max(0.001, INITIAL_ALPHA / (1 + 0.0005 * ep))

        if ep % 10 == 0 and ep != 0:
            avg_returns = np.mean(returns)
            _, mean_q = get_q_metrics(q_table)
            logger.log(
                step=ep,
                episode_return=avg_returns,
                average_td=np.mean(td_error_rate),
                mean_q=mean_q,
            )

            print(
                f"Ep {ep:3d} | Avg Returns: {avg_returns:6.2f} | Mean Q: {mean_q:3f} | ε: {epsilon:.3f}"
            )

    metrics_df = logger.as_dataframe()
    plot_learning_curves(
        metrics_df,
        metrics=("episode_return", "average_td", "mean_q"),
        save_path=logger.run_dir / f"diagnostics.png",
    )


if __name__ == "__main__":
    main()
