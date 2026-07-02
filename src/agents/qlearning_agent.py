from src.agents.base_agent import BaseAgent
import numpy as np

class QLearningAgent(BaseAgent):
    """Q-Learning (off-policy temporal-difference) reinforcement learning agent."""
    def update(self, state: int, action: int, reward: float, next_state: int, 
               next_action: int, done: bool) -> None:
        """Applies off-policy Q-learning update rule."""
        if done:
            # Terminal state has zero future value
            td_target = reward
        else:
            # Max Q-value for next state
            td_target = reward + self.gamma * np.max(self.q_table[next_state])
            
        # Update rule
        self.q_table[state, action] += self.alpha * (td_target - self.q_table[state, action])
