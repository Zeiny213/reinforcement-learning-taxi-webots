import matplotlib.pyplot as plt
import numpy as np
import os

def smooth_curve(y, box_pts=100):
    """Smooths out data using a moving average window."""
    box = np.ones(box_pts) / box_pts
    y_smooth = np.convolve(y, box, mode='same')
    # Fix boundary effects for early episodes
    for i in range(min(box_pts, len(y))):
        y_smooth[i] = np.mean(y[:i+1])
    return y_smooth

def plot_reward_curves(all_telemetry: dict, save_dir: str):
    """
    Plots smoothed episode reward curves for Q-Learning, SARSA, and Monte Carlo overlaid on one graph.
    all_telemetry: dict of {algorithm_name: [list of episode dict logs]}
    """
    os.makedirs(save_dir, exist_ok=True)
    plt.figure(figsize=(10, 6))
    
    for algo_name, logs in all_telemetry.items():
        if not logs:
            continue
        episodes = [log["episode"] for log in logs]
        rewards = [log["reward"] for log in logs]
        smoothed_rewards = smooth_curve(rewards, box_pts=100)
        
        plt.plot(episodes, smoothed_rewards, label=f"{algo_name} (smoothed)", alpha=0.9, linewidth=1.5)
        
    plt.title("Reward Convergence Comparison", fontsize=14, fontweight="bold")
    plt.xlabel("Episode", fontsize=12)
    plt.ylabel("Episode Reward", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(fontsize=10)
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, "reward_convergence.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    return save_path

def plot_steps_curves(all_telemetry: dict, save_dir: str):
    """
    Plots steps taken per episode (smoothed) to compare how quickly agent finds efficient paths.
    """
    os.makedirs(save_dir, exist_ok=True)
    plt.figure(figsize=(10, 6))
    
    for algo_name, logs in all_telemetry.items():
        if not logs:
            continue
        episodes = [log["episode"] for log in logs]
        steps = [log["steps"] for log in logs]
        smoothed_steps = smooth_curve(steps, box_pts=100)
        
        plt.plot(episodes, smoothed_steps, label=f"{algo_name} (smoothed)", alpha=0.9, linewidth=1.5)
        
    plt.title("Episode Steps to Goal Comparison", fontsize=14, fontweight="bold")
    plt.xlabel("Episode", fontsize=12)
    plt.ylabel("Steps taken", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(fontsize=10)
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, "steps_to_goal.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    return save_path

def plot_time_comparison(time_dict: dict, save_dir: str):
    """
    Bar chart comparing total training time (wall-clock time) for each algorithm.
    time_dict: dict of {algorithm_name: total_time_taken_s}
    """
    os.makedirs(save_dir, exist_ok=True)
    plt.figure(figsize=(8, 5))
    
    algos = list(time_dict.keys())
    times = list(time_dict.values())
    
    colors = ["#4A90E2", "#50E3C2", "#F5A623"][:len(algos)]
    bars = plt.bar(algos, times, color=colors, edgecolor="black", width=0.5)
    
    # Add values on top of the bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, height + (max(times)*0.01),
                 f"{height:.2f}s", ha="center", va="bottom", fontweight="bold")
                 
    plt.title("Total Training Wall-Clock Time Comparison", fontsize=14, fontweight="bold")
    plt.ylabel("Time (seconds)", fontsize=12)
    plt.grid(True, axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, "training_time_comparison.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    return save_path
