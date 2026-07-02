import gymnasium as gym
import numpy as np

def evaluate_agent(agent, env_or_name, num_episodes: int = 100, max_steps: int = 200, seed: int = 42) -> dict:
    """
    Evaluates a trained agent with epsilon=0 (pure exploitation).
    Returns a dictionary of metrics.
    """
    if isinstance(env_or_name, str):
        env = gym.make(env_or_name)
    else:
        env = env_or_name
    
    rewards = []
    steps_list = []
    successes = 0
    
    for episode in range(num_episodes):
        # Set deterministic seeds for evaluation
        state, info = env.reset(seed=seed + episode)
        
        total_reward = 0
        steps = 0
        
        for step in range(max_steps):
            action = agent.select_action(state, explore=False)
            next_state, reward, terminated, truncated, info = env.step(action)
            
            total_reward += reward
            steps += 1
            state = next_state
            
            if terminated or truncated:
                # In Taxi-v3, a positive final reward (e.g. dropoff success is +20)
                # and terminated = True indicates success.
                # If we get terminated=True and reward is positive, it means passenger dropoff was successful.
                if terminated and reward > 0:
                    successes += 1
                break
                
        rewards.append(total_reward)
        steps_list.append(steps)
        
    env.close()
    
    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_steps": float(np.mean(steps_list)),
        "success_rate": float(successes / num_episodes) * 100.0
    }
