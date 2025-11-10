# Mountain Car v0

Mountain car is a challenging experiment due to the fact that there is no positive reward unless the happens to stumble on the flag, which returns a reward of 0. I ran various experiments to see what would work best.


# SARSA

SARSA with 200 steps is glacially slow. Lets bump up the length of each episode and bring it down after 5000. This would mean the agent would have enough time to each the goal state

The standard definition of 'done' which includes reaching the goal (terminated)
or hitting the step limit (truncated)



As per experiments, agent reached goal in the first few 20k steps episodes.
So we will massively scale down how many times we run long episodes

But there was a slight problem. Using 20k step episodes and then scaling it down to 200 brought some undesirable results. Since the agent was given 20k steps to stumble upon the goal state, it was adjusting its Q-values based the fact that it had 20k steps to complete the episodes.

In our only 200 steps episodes, unseen states brought some novelty. It was possible a state had something good, which probably prompted the agent to explore and priortise higher positions more

## Bonus Based Exploration

$$R(s,a) = R(s,a) + \beta \cdot \frac{1}{\sqrt{N(s)+1}}$$
