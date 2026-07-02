import os
import sys
import time
import pickle
import numpy as np

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import load_config
from src.utils.seeding import set_global_seed
from src.utils.logger import TelemetryLogger
from src.utils.plotting import plot_reward_curves, plot_steps_curves, plot_time_comparison
from src.environments.webots_env import WebotsNavigationEnv
from src.agents.qlearning_agent import QLearningAgent
from src.agents.sarsa_agent import SarsaAgent
from src.training.trainer import train_agent
from src.training.evaluator import evaluate_agent

def main():
    print("==================================================")
    print("Starting Part 2: Webots Navigation")
    print("==================================================")
    
    # Path configuration
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = os.path.join(base_dir, "configs", "webots_navigation.yaml")
    results_dir = os.path.join(base_dir, "results", "part2")
    os.makedirs(results_dir, exist_ok=True)
    
    config = load_config(config_path)
    grid_size = config.get("grid_size", 6)
    state_size = grid_size * grid_size
    action_size = 4  # forward, left, right, stop
    
    algorithms = [
        ("q_learning", QLearningAgent),
        ("sarsa", SarsaAgent)
    ]
    
    evaluation_results = {}
    telemetry_data = {}
    time_comparison = {}
    
    # Create the Webots environment
    print("\nInitializing WebotsNavigationEnv...")
    try:
        env = WebotsNavigationEnv(grid_size=grid_size, max_steps=config["max_steps"])
        print("Environment successfully initialized.")
    except Exception as e:
        print(f"[Error] Failed to initialize Webots environment: {e}")
        print("Ensure Webots R2025a is open and running the navigation.wbt world with the EPUCK controller set to <extern>.")
        sys.exit(1)
        
    for algo_name, agent_class in algorithms:
        print(f"\n--- Training {algo_name.upper()} ---")
        
        # Enforce reproducibility
        set_global_seed(config["seed"])
        
        # Instantiate agent
        agent = agent_class(state_size, action_size, config)
        
        # Telemetry logger
        logger = TelemetryLogger(
            output_dir=results_dir,
            algorithm_name=algo_name,
            environment_name="webots_navigation",
            clear_existing=True
        )
        
        # Train agent
        print(f"Training agent for {config['episodes']} episodes in Webots simulation...")
        total_time_s = train_agent(agent, env, config, logger)
        print(f"Completed {algo_name.upper()} training in {total_time_s:.2f} seconds.")
        
        # Save Q-table
        q_table_path = os.path.join(results_dir, f"{algo_name}_webots_q_table.pkl")
        agent.save(q_table_path)
        print(f"Saved Q-table to {q_table_path}")
        
        # Evaluate agent (using seed from config to ensure deterministic starting locations)
        print(f"Evaluating {algo_name.upper()} over {config['eval_episodes']} episodes (exploitation-only)...")
        eval_metrics = evaluate_agent(
            agent=agent,
            env_or_name=env,
            num_episodes=config["eval_episodes"],
            max_steps=config["max_steps"],
            seed=config["seed"]
        )
        
        # Add training time to metrics
        eval_metrics["total_time_s"] = total_time_s
        evaluation_results[algo_name] = eval_metrics
        
        print(f"Evaluation Results for {algo_name.upper()}:")
        print(f"  Success Rate: {eval_metrics['success_rate']:.1f}%")
        print(f"  Mean Steps: {eval_metrics['mean_steps']:.2f}")
        print(f"  Mean Reward: {eval_metrics['mean_reward']:.2f} ± {eval_metrics['std_reward']:.1f}")
        print(f"  Training Wall-Clock Time: {eval_metrics['total_time_s']:.2f} seconds")
        
        # Load detailed logs for plotting
        loader = TelemetryLogger(
            output_dir=results_dir,
            algorithm_name=algo_name,
            environment_name="webots_navigation",
            clear_existing=False
        )
        logs = loader.load_logs()
        if logs:
            telemetry_data[algo_name.upper()] = logs
            time_comparison[algo_name.upper()] = total_time_s
            
    env.close()
    
    # Save comparison metrics dictionary to a pickle file
    metrics_path = os.path.join(results_dir, "metrics_comparison.pkl")
    with open(metrics_path, "wb") as f:
        pickle.dump(evaluation_results, f)
        
    # Generate comparative plots
    if telemetry_data:
        print("\nProcessing telemetry logs and generating plots...")
        reward_plot = plot_reward_curves(telemetry_data, results_dir)
        print(f"Generated reward convergence curve: {reward_plot}")
        
        steps_plot = plot_steps_curves(telemetry_data, results_dir)
        print(f"Generated steps-to-goal comparison curve: {steps_plot}")
        
        time_plot = plot_time_comparison(time_comparison, results_dir)
        print(f"Generated training speed comparison bar chart: {time_plot}")
        
    print("\nPart 2 training execution completed successfully.")

if __name__ == "__main__":
    main()
