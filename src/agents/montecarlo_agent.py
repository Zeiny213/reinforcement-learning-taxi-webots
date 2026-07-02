from src.agents.base_agent import BaseAgent
import numpy as np

class MonteCarloAgent(BaseAgent):
    """First-Visit Monte Carlo incremental reinforcement learning agent."""
    def __init__(self, state_size: int, action_size: int, config: dict):
        super().__init__(state_size, action_size, config)
        # Episode buffer to store transitions: (state, action, reward)
        self.episode_buffer = []
        
    def update(self, state: int, action: int, reward: float, next_state: int, 
               next_action: int, done: bool) -> None:
        """Collects transition, and performs First-Visit MC update at the end of the episode."""
        self.episode_buffer.append((state, action, reward))
        
        if done:
            # We have finished the episode, perform first-visit Monte Carlo updates
            T = len(self.episode_buffer)
            G = 0.0
            
            # Find the first visit time for each (state, action) pair in the episode
            # To handle first-visit, we can track which (state, action) pairs have been seen
            first_visits = {}
            for t in range(T):
                s, a, _ = self.episode_buffer[t]
                if (s, a) not in first_visits:
                    first_visits[(s, a)] = t
                    
            # Calculate returns and update Q-values
            # Traverse backward to efficiently compute returns
            returns = np.zeros(T)
            for t in reversed(range(T)):
                _, _, r = self.episode_buffer[t]
                G = r + self.gamma * G
                returns[t] = G
                
            # Perform first-visit update on Q-values
            for (s, a), first_t in first_visits.items():
                G_t = returns[first_t]
                # Incremental update using step-size parameter alpha
                self.q_table[s, a] += self.alpha * (G_t - self.q_table[s, a])
                
            # Clear episode buffer for the next episode
            self.episode_buffer.clear()
