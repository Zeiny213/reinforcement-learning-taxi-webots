import numpy as np
from src.agents.sarsa_agent import SarsaAgent

def test_sarsa_update_rule():
    # Setup mock config
    config = {
        "alpha": 0.1,
        "gamma": 0.9,
        "epsilon": 1.0,
        "epsilon_decay": 0.99,
        "epsilon_min": 0.01
    }
    
    agent = SarsaAgent(state_size=3, action_size=2, config=config)
    
    # Manually configure state values
    # Let's say state=0, action=1 has initial Q-value of 2.0
    agent.q_table[0, 1] = 2.0
    # Let's say next_state=1 has action 0 chosen (Q-value = 1.0), while max is 5.0
    agent.q_table[1, 0] = 1.0
    agent.q_table[1, 1] = 5.0
    
    # Run update: agent.update(state, action, reward, next_state, next_action, done)
    # next_action is 0, so it must use 1.0 instead of max (5.0)
    agent.update(state=0, action=1, reward=10.0, next_state=1, next_action=0, done=False)
    
    # Expected Q-value: 2.0 + 0.1 * (10.0 + 0.9 * 1.0 - 2.0) = 2.0 + 0.1 * (10.9 - 2.0) = 2.89
    expected_value = 2.89
    assert np.isclose(agent.q_table[0, 1], expected_value), f"Expected {expected_value}, got {agent.q_table[0, 1]}"

def test_sarsa_terminal_update():
    config = {
        "alpha": 0.1,
        "gamma": 0.9,
        "epsilon": 1.0,
        "epsilon_decay": 0.99,
        "epsilon_min": 0.01
    }
    
    agent = SarsaAgent(state_size=2, action_size=2, config=config)
    agent.q_table[0, 1] = 2.0
    
    # Done is True, so next_state value shouldn't be added
    agent.update(state=0, action=1, reward=5.0, next_state=1, next_action=0, done=True)
    
    # Expected Q-value: 2.0 + 0.1 * (5.0 - 2.0) = 2.3
    expected_value = 2.3
    assert np.isclose(agent.q_table[0, 1], expected_value), f"Expected {expected_value}, got {agent.q_table[0, 1]}"
