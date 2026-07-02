from src.agents.base_agent import BaseAgent

class SarsaAgent(BaseAgent):
    """SARSA (on-policy temporal-difference) reinforcement learning agent."""
    def update(self, state: int, action: int, reward: float, next_state: int, 
               next_action: int, done: bool) -> None:
        """Applies on-policy SARSA update rule."""
        if done:
            # Terminal state has zero future value
            td_target = reward
        else:
            # Q-value of the actual action taken in the next state
            td_target = reward + self.gamma * self.q_table[next_state, next_action]
            
        # Update rule
        self.q_table[state, action] += self.alpha * (td_target - self.q_table[state, action])
