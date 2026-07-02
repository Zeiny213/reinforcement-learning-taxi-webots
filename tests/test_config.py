import pytest
import os
import yaml
from src.config import load_config

def test_load_config_valid(tmp_path):
    # Setup a valid config dictionary
    config_data = {
        "algorithm": "q_learning",
        "environment": "Taxi-v4",
        "alpha": 0.1,
        "gamma": 0.99,
        "epsilon": 1.0,
        "epsilon_decay": 0.999,
        "epsilon_min": 0.01,
        "episodes": 100,
        "max_steps": 200,
        "seed": 42,
        "eval_episodes": 10
    }
    
    config_file = tmp_path / "valid_config.yaml"
    with open(config_file, "w") as f:
        yaml.dump(config_data, f)
        
    loaded = load_config(str(config_file))
    assert loaded["algorithm"] == "q_learning"
    assert loaded["seed"] == 42
    assert loaded["render_during_training"] is False  # default value

def test_load_config_missing_keys(tmp_path):
    # Missing required keys
    config_data = {
        "algorithm": "q_learning",
        "environment": "Taxi-v4",
        "alpha": 0.1,
        "gamma": 0.99
        # Missing others
    }
    config_file = tmp_path / "invalid_keys.yaml"
    with open(config_file, "w") as f:
        yaml.dump(config_data, f)
        
    with pytest.raises(ValueError, match="Configuration missing required hyperparameter keys"):
        load_config(str(config_file))

def test_load_config_invalid_values(tmp_path):
    config_data = {
        "algorithm": "q_learning",
        "environment": "Taxi-v4",
        "alpha": 1.5,  # Invalid: alpha must be in (0, 1]
        "gamma": 0.99,
        "epsilon": 1.0,
        "epsilon_decay": 0.999,
        "epsilon_min": 0.01,
        "episodes": 100,
        "max_steps": 200,
        "seed": 42,
        "eval_episodes": 10
    }
    config_file = tmp_path / "invalid_values.yaml"
    with open(config_file, "w") as f:
        yaml.dump(config_data, f)
        
    with pytest.raises(ValueError, match="alpha \\(learning rate\\) must be in"):
        load_config(str(config_file))
