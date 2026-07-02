import os
import sys
import pickle

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.logger import TelemetryLogger
from src.utils.plotting import plot_reward_curves, plot_steps_curves, plot_time_comparison
from src.utils.pdf_report import generate_pdf_report

def main():
    print("==================================================")
    print("Starting Part 1 Analysis & PDF Report Generation")
    print("==================================================")
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(base_dir, "results", "part1")
    
    # Check that training metrics exist
    metrics_path = os.path.join(results_dir, "metrics_comparison.pkl")
    if not os.path.exists(metrics_path):
        print("[Error] No training metrics found. Please run `python scripts/run_part1.py` first.")
        sys.exit(1)
        
    with open(metrics_path, "rb") as f:
        metrics = pickle.load(f)
        
    # Load detailed episode logs from telemetry files
    telemetry_data = {}
    time_comparison = {}
    
    algorithms = ["q_learning", "sarsa", "monte_carlo"]
    
    for algo in algorithms:
        logger = TelemetryLogger(results_dir, algo, "Taxi-v4")
        logs = logger.load_logs()
        
        if logs:
            telemetry_data[algo.upper()] = logs
            # Extract total training time from evaluation metrics
            if algo in metrics:
                time_comparison[algo.upper()] = metrics[algo]["total_time_s"]
                
    if not telemetry_data:
        print("[Error] Telemetry files are missing or empty.")
        sys.exit(1)
        
    print("\nProcessing telemetry logs and generating plots...")
    
    # 1. Plot Reward Convergence
    reward_plot_path = plot_reward_curves(telemetry_data, results_dir)
    print(f"Generated reward convergence curve: {reward_plot_path}")
    
    # 2. Plot Steps to Goal
    steps_plot_path = plot_steps_curves(telemetry_data, results_dir)
    print(f"Generated steps-to-goal comparison curve: {steps_plot_path}")
    
    # 3. Plot Training Speed comparison
    time_plot_path = plot_time_comparison(time_comparison, results_dir)
    print(f"Generated wall-clock time comparison bar chart: {time_plot_path}")
    
    # Compile dictionary of plot paths
    plot_paths = {
        'reward': reward_plot_path,
        'steps': steps_plot_path,
        'time': time_plot_path
    }
    
    # Format metrics keys for the PDF report generator (e.g. UPPERCASE to match telemetry_data keys)
    formatted_metrics = {algo.upper(): data for algo, data in metrics.items()}
    
    pdf_report_path = os.path.join(results_dir, "RL_Algorithm_Comparison_Report.pdf")
    print(f"\nCompiling standalone PDF report: {pdf_report_path}...")
    
    generate_pdf_report(
        metrics=formatted_metrics,
        plot_paths=plot_paths,
        output_filepath=pdf_report_path
    )
    
    print("\n==================================================")
    print(f"Success! Standalone PDF report compiled:")
    print(f"Path: {pdf_report_path}")
    print("==================================================")

if __name__ == "__main__":
    main()
