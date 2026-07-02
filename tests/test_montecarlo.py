import numpy as np
from src.agents.montecarlo_agent import MonteCarloAgent

def test_montecarlo_first_visit_update():
    config = {
        "alpha": 0.1,
        "gamma": 0.9,
        "epsilon": 1.0,
        "epsilon_decay": 0.99,
        "epsilon_min": 0.01
    }
    
    agent = MonteCarloAgent(state_size=3, action_size=2, config=config)
    
    # Check that initial Q-table is zeros
    assert agent.q_table[0, 0] == 0.0
    assert agent.q_table[1, 1] == 0.0
    
    # Feed custom transitions representing:
    # t=0: state=0, action=0, reward=-1.0
    agent.update(state=0, action=0, reward=-1.0, next_state=1, next_action=1, done=False)
    # t=1: state=1, action=1, reward=-1.0
    agent.update(state=1, action=1, reward=-1.0, next_state=0, next_action=0, done=False)
    # t=2: state=0, action=0 (repeat!), reward=10.0 (done=True)
    agent.update(state=0, action=0, reward=10.0, next_state=2, next_action=0, done=True)
    
    # Hand calculations:
    # G_2 = 10.0
    # G_1 = -1.0 + 0.9 * 10.0 = 8.0
    # G_0 = -1.0 + 0.9 * 8.0 = 6.2
    
    # First-visit validation:
    # (0,0) first visit at t=0, G_0 = 6.2.
    # Q(0,0)_new = 0.0 + 0.1 * (6.2 - 0.0) = 0.62.
    # (1,1) first visit at t=1, G_1 = 8.0.
    # Q(1,1)_new = 0.0 + 0.1 * (8.0 - 0.0) = 0.8.
    
    assert np.isclose(agent.q_table[0, 0], 0.62), f"Expected 0.62, got {agent.q_table[0, 0]}"
    assert np.isclose(agent.q_table[1, 1], 0.8), f"Expected 0.8, got {agent.q_table[1, 1]}"
    # Verify the episode buffer was cleared
    assert len(agent.episode_buffer) == 0
