import numpy as np
from src.agents.qlearning_agent import QLearningAgent

def test_qlearning_update_rule():
    # Setup mock config
    config = {
        "alpha": 0.1,
        "gamma": 0.9,
        "epsilon": 1.0,
        "epsilon_decay": 0.99,
        "epsilon_min": 0.01
    }
    
    agent = QLearningAgent(state_size=3, action_size=2, config=config)
    
    # Manually configure state values
    # Let's say state=0, action=1 has initial Q-value of 2.0
    agent.q_table[0, 1] = 2.0
    # Let's say next_state=1 has max Q-value of 5.0 (action 0 has 5.0, action 1 has 1.0)
    agent.q_table[1, 0] = 5.0
    agent.q_table[1, 1] = 1.0
    
    # Run update: agent.update(state, action, reward, next_state, next_action, done)
    agent.update(state=0, action=1, reward=10.0, next_state=1, next_action=0, done=False)
    
    # Expected Q-value: 2.0 + 0.1 * (10.0 + 0.9 * 5.0 - 2.0) = 2.0 + 0.1 * (14.5 - 2.0) = 3.25
    expected_value = 3.25
    assert np.isclose(agent.q_table[0, 1], expected_value), f"Expected {expected_value}, got {agent.q_table[0, 1]}"

def test_qlearning_terminal_update():
    config = {
        "alpha": 0.1,
        "gamma": 0.9,
        "epsilon": 1.0,
        "epsilon_decay": 0.99,
        "epsilon_min": 0.01
    }
    
    agent = QLearningAgent(state_size=2, action_size=2, config=config)
    agent.q_table[0, 1] = 2.0
    
    # Done is True, so next_state value shouldn't be added
    agent.update(state=0, action=1, reward=5.0, next_state=1, next_action=0, done=True)
    
    # Expected Q-value: 2.0 + 0.1 * (5.0 - 2.0) = 2.3
    expected_value = 2.3
    assert np.isclose(agent.q_table[0, 1], expected_value), f"Expected {expected_value}, got {agent.q_table[0, 1]}"

def test_greedy_action_selection():
    config = {
        "alpha": 0.1,
        "gamma": 0.9,
        "epsilon": 0.0,  # Pure exploitation
        "epsilon_decay": 0.99,
        "epsilon_min": 0.0
    }
    agent = QLearningAgent(state_size=1, action_size=4, config=config)
    agent.q_table[0, 0] = -1.0
    agent.q_table[0, 1] = 10.0  # Best action
    agent.q_table[0, 2] = 2.0
    agent.q_table[0, 3] = 5.0
    
    # Since epsilon is 0, it must always pick action 1
    actions = [agent.select_action(0, explore=True) for _ in range(50)]
    assert all(a == 1 for a in actions), f"Greedy policy failed to select best action: {actions}"
