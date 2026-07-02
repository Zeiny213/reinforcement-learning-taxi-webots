import time
import gymnasium as gym
from tqdm import tqdm
from src.utils.logger import TelemetryLogger

def train_agent(agent, env_or_name, config: dict, logger: TelemetryLogger) -> float:
    """
    Trains a reinforcement learning agent in the specified Gymnasium environment.
    Returns:
        total_time_taken_s: float
    """
    num_episodes = config["episodes"]
    max_steps = config["max_steps"]
    seed = config["seed"]
    render_interval = config.get("render_interval", 0)  # e.g., 2000 episodes, 0 means no render during training
    
    # Create or use the provided environment
    if isinstance(env_or_name, str):
        env = gym.make(env_or_name)
    else:
        env = env_or_name
    
    start_time = time.time()
    
    # Wrap with tqdm progress bar
    progress_bar = tqdm(range(num_episodes), desc=f"Training {config['algorithm']}")
    
    for episode in progress_bar:
        # Determine if we should render this episode
        should_render = (render_interval > 0 and (episode + 1) % render_interval == 0) or (episode == num_episodes - 1)
        
        # If we need live visual rendering, we create a rendering environment temporarily
        if should_render and config.get("render_during_training", False) and isinstance(env_or_name, str):
            # Create a rendering env
            active_env = gym.make(env_or_name, render_mode="human")
        else:
            active_env = env
            
        episode_start_time = time.time()
        
        # Reset environment with appropriate seed for reproducibility (first episode only)
        # Using a deterministic calculation for subsequent episodes
        state, info = active_env.reset(seed=seed + episode if episode == 0 else None)
        
        # For SARSA, we select the first action a prior
        action = agent.select_action(state, explore=True)
        
        total_reward = 0
        steps = 0
        done = False
        
        for step in range(max_steps):
            # Take action, observe transition
            next_state, reward, terminated, truncated, info = active_env.step(action)
            
            # Select next action (needed for SARSA and transition update)
            next_action = agent.select_action(next_state, explore=True)
            
            # Perform agent update
            agent.update(state, action, reward, next_state, next_action, terminated or truncated)
            
            total_reward += reward
            steps += 1
            
            state = next_state
            action = next_action
            
            if terminated or truncated:
                done = True
                break
                
        # Epsilon decay at the end of each episode
        agent.decay_epsilon()
        
        episode_time = time.time() - episode_start_time
        
        # Log episode metrics
        logger.log_episode(
            episode=episode + 1,
            reward=total_reward,
            steps=steps,
            epsilon=agent.epsilon,
            time_taken_s=episode_time
        )
        
        # Clean up temporary rendering env if created
        if should_render and config.get("render_during_training", False) and active_env is not env:
            active_env.close()
            
        # Update progress bar description
        progress_bar.set_postfix({
            "reward": f"{total_reward:.1f}",
            "steps": steps,
            "eps": f"{agent.epsilon:.3f}"
        })
        
    env.close()
    
    total_time = time.time() - start_time
    return total_time
