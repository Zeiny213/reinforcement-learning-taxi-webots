import yaml
import os

REQUIRED_KEYS = {
    "algorithm",
    "environment",
    "alpha",
    "gamma",
    "epsilon",
    "epsilon_decay",
    "epsilon_min",
    "episodes",
    "max_steps",
    "seed",
    "eval_episodes"
}

def load_config(config_path: str) -> dict:
    """Loads and validates a YAML configuration file."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
        
    if not isinstance(config, dict):
        raise ValueError("Configuration file must contain a key-value dictionary.")
        
    # Validate keys
    missing_keys = REQUIRED_KEYS - set(config.keys())
    if missing_keys:
        raise ValueError(f"Configuration missing required hyperparameter keys: {missing_keys}")
        
    # Set default values for optional keys if not specified
    if "render_during_training" not in config:
        config["render_during_training"] = False
        
    # Validate value constraints
    if config["alpha"] <= 0 or config["alpha"] > 1:
        raise ValueError(f"alpha (learning rate) must be in (0, 1], got {config['alpha']}")
    if config["gamma"] < 0 or config["gamma"] > 1:
        raise ValueError(f"gamma (discount factor) must be in [0, 1], got {config['gamma']}")
    if config["epsilon"] < 0 or config["epsilon"] > 1:
        raise ValueError(f"epsilon must be in [0, 1], got {config['epsilon']}")
    if config["epsilon_decay"] <= 0 or config["epsilon_decay"] > 1:
        raise ValueError(f"epsilon_decay must be in (0, 1], got {config['epsilon_decay']}")
    if config["epsilon_min"] < 0 or config["epsilon_min"] > 1:
        raise ValueError(f"epsilon_min must be in [0, 1], got {config['epsilon_min']}")
    if config["episodes"] <= 0:
        raise ValueError(f"episodes must be positive, got {config['episodes']}")
    if config["max_steps"] <= 0:
        raise ValueError(f"max_steps must be positive, got {config['max_steps']}")
        
    return config
