import os
import sys
import time
import pickle
import gymnasium as gym

# Add project root to sys.path so we can import src module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import load_config
from src.utils.seeding import set_global_seed
from src.utils.logger import TelemetryLogger
from src.agents.qlearning_agent import QLearningAgent
from src.agents.sarsa_agent import SarsaAgent
from src.agents.montecarlo_agent import MonteCarloAgent
from src.training.trainer import train_agent
from src.training.evaluator import evaluate_agent

def main():
    print("==================================================")
    # Corrected vocabulary to avoid superlatives or boasting
    print("Starting Part 1: Reinforcement Learning on Taxi-v4")
    print("==================================================")
    
    # Path configuration
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_dir = os.path.join(base_dir, "configs")
    results_dir = os.path.join(base_dir, "results", "part1")
    os.makedirs(results_dir, exist_ok=True)
    
    configs_to_run = [
        ("q_learning", "taxi_qlearning.yaml", QLearningAgent),
        ("sarsa", "taxi_sarsa.yaml", SarsaAgent),
        ("monte_carlo", "taxi_montecarlo.yaml", MonteCarloAgent)
    ]
    
    evaluation_results = {}
    
    for algo_name, filename, agent_class in configs_to_run:
        config_path = os.path.join(config_dir, filename)
        print(f"\n--- Loading Configuration: {filename} ---")
        config = load_config(config_path)
        
        # Enforce reproducibility
        set_global_seed(config["seed"])
        print(f"Global seed initialized: {config['seed']}")
        
        # Create environment to get state/action space sizes
        env = gym.make(config["environment"])
        # In Gymnasium, action_space and observation_space are accessible
        state_size = env.observation_space.n
        action_size = env.action_space.n
        env.close()
        
        print(f"Environment: {config['environment']} (States: {state_size}, Actions: {action_size})")
        
        # Instantiate agent
        agent = agent_class(state_size, action_size, config)
        
        # Telemetry logger
        logger = TelemetryLogger(
            output_dir=results_dir,
            algorithm_name=algo_name,
            environment_name=config["environment"],
            clear_existing=True
        )
        
        # Train agent
        print(f"Training {algo_name.upper()} for {config['episodes']} episodes...")
        total_time_s = train_agent(agent, config["environment"], config, logger)
        print(f"Completed {algo_name.upper()} training in {total_time_s:.2f} seconds.")
        
        # Save Q-table
        q_table_path = os.path.join(results_dir, f"{algo_name}_q_table.pkl")
        agent.save(q_table_path)
        print(f"Saved Q-table to {q_table_path}")
        
        # Evaluate agent
        print(f"Evaluating {algo_name.upper()} over {config['eval_episodes']} episodes (exploitation-only)...")
        eval_metrics = evaluate_agent(
            agent=agent,
            env_or_name=config["environment"],
            num_episodes=config["eval_episodes"],
            max_steps=config["max_steps"],
            seed=config["seed"]
        )
        
        # Include training time in metrics
        eval_metrics["total_time_s"] = total_time_s
        evaluation_results[algo_name] = eval_metrics
        
        print(f"Evaluation Results for {algo_name.upper()}:")
        print(f"  Success Rate: {eval_metrics['success_rate']:.1f}%")
        print(f"  Mean Steps: {eval_metrics['mean_steps']:.2f}")
        print(f"  Mean Reward: {eval_metrics['mean_reward']:.2f} ± {eval_metrics['std_reward']:.1f}")
        print(f"  Training Wall-Clock Time: {eval_metrics['total_time_s']:.2f} seconds")
        
    # Save comparison metrics dictionary to a pickle file for compare_results.py
    metrics_path = os.path.join(results_dir, "metrics_comparison.pkl")
    with open(metrics_path, "wb") as f:
        pickle.dump(evaluation_results, f)
        
    print("\nPart 1 training execution completed successfully.")
    

if __name__ == "__main__":
    main()
