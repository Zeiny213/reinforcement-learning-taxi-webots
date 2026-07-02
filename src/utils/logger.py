import json
import os
import time

class TelemetryLogger:
    """Logs structured RL telemetry per episode to a JSONLines file."""
    def __init__(self, output_dir: str, algorithm_name: str, environment_name: str, clear_existing: bool = False):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.filepath = os.path.join(output_dir, f"{algorithm_name}_{environment_name}_telemetry.jsonl")
        
        # Clear previous logs if they exist
        if clear_existing and os.path.exists(self.filepath):
            os.remove(self.filepath)
            
    def log_episode(self, episode: int, reward: float, steps: int, epsilon: float, time_taken_s: float):
        """Append a structured JSON line containing metrics for a single episode."""
        log_entry = {
            "episode": episode,
            "reward": float(reward),
            "steps": int(steps),
            "epsilon": float(epsilon),
            "time_taken_s": float(time_taken_s),
            "timestamp": time.time()
        }
        with open(self.filepath, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry) + "\n")
            
    def load_logs(self) -> list:
        """Loads all logs from the telemetry file."""
        if not os.path.exists(self.filepath):
            return []
        logs = []
        with open(self.filepath, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    logs.append(json.loads(line))
        return logs
