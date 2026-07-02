# Reinforcement Learning Project: Taxi-v4 and Webots Navigation

This project compares three reinforcement learning algorithms implemented from scratch in Python:

- Q-learning
- SARSA
- First-Visit Monte Carlo

The first part applies the algorithms to the Taxi-v4 environment from Gymnasium. The second part extends the idea to a simple e-puck navigation task in Webots, where the robot moves through a grid-like arena while avoiding obstacles and trying to reach a goal.

The main purpose of this project is to understand how different tabular reinforcement learning methods behave in discrete environments, compare their performance, and connect the algorithms to a robotics simulation workflow.

## Project Structure

```text
taxi_project/
├── configs/
├── scripts/
├── src/
├── tests/
├── webots/
└── results/
