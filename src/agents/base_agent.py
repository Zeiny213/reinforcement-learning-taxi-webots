from abc import ABC, abstractmethod
import numpy as np
import os
import pickle

class BaseAgent(ABC):
    """Abstract base reinforcement learning agent with tabular Q-table support."""
    def __init__(self, state_size: int, action_size: int, config: dict):
        self.state_size = state_size
        self.action_size = action_size
        
        # Hyperparameters
        self.alpha = config.get("alpha", 0.1)
        self.gamma = config.get("gamma", 0.99)
        self.epsilon = config.get("epsilon", 1.0)
        self.epsilon_decay = config.get("epsilon_decay", 0.999)
        self.epsilon_min = config.get("epsilon_min", 0.01)
        
        # Initialize tabular Q-table with zeros
        self.q_table = np.zeros((state_size, action_size))
        
    def select_action(self, state: int, explore: bool = True) -> int:
        """Selects action using epsilon-greedy policy."""
        if explore and np.random.rand() < self.epsilon:
            # Exploration: choose random action
            return int(np.random.randint(0, self.action_size))
        else:
            # Exploitation: choose action with max Q-value
            # Break ties randomly to ensure unbiased exploration of equivalent best actions
            max_value = np.max(self.q_table[state])
            candidates = np.where(self.q_table[state] == max_value)[0]
            return int(np.random.choice(candidates))
            
    def decay_epsilon(self):
        """Decays exploration parameter epsilon after each episode."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        
    @abstractmethod
    def update(self, state: int, action: int, reward: float, next_state: int, 
               next_action: int, done: bool) -> None:
        """Abstract update function, to be implemented by child classes."""
        pass
        
    def save(self, filepath: str):
        """Saves the agent's Q-table to disk."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "wb") as f:
            pickle.dump(self.q_table, f)
            
    def load(self, filepath: str):
        """Loads the agent's Q-table from disk."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"No Q-table found at {filepath}")
        with open(filepath, "rb") as f:
            self.q_table = pickle.load(f)
