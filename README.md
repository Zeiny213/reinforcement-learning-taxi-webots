# Reinforcement Learning Project: Taxi-v4 and e-puck Webots Navigation

This project implements three standard Reinforcement Learning (RL) algorithms from scratch—**Q-learning**, **SARSA**, and **First-Visit Monte Carlo**—in Python, and applies them to solve game-playing (Gymnasium's Taxi-v4) and robotic simulation navigation (Webots R2025a e-puck).

All components are isolated inside the `taxi_project` directory.

---

## 🚀 Setup Instructions

### 1. Requirements & Dependencies
Ensure you have a Python environment (Python 3.12+ recommended). Install the required packages via pip:
```bash
pip install -r requirements.txt
```

The core libraries used include:
* `gymnasium` (Toy text game environments and standard API)
* `numpy` (Q-table computation and mathematical operations)
* `matplotlib` (Plotting convergence and speed statistics)
* `pyyaml` (Hyperparameter configuration validation)
* `tqdm` (Command-line training progress bars)
* `reportlab` (Standalone PDF compilation)

---

## 🎯 Part 1: Taxi-v4 Game Playing

Trains Q-Learning, SARSA, and First-Visit Monte Carlo agents sequentially on the Gymnasium `Taxi-v4` grid world, producing model weights (Q-tables), telemetry files, and a standalone PDF comparison report.

### Running Training
To train all three agents sequentially, execute:
```bash
python scripts/run_part1.py
```
*Note: You can enable live visualization during training by opening the configurations under `configs/` (e.g., `taxi_qlearning.yaml`) and setting `render_during_training: true`.*

### Compiling the Comparison PDF Report
Once training is complete, generate comparative analysis curves and compile the standalone PDF report:
```bash
python scripts/compare_results.py
```

All comparison curves and the final report (`RL_Algorithm_Comparison_Report.pdf`) are saved in:
`taxi_project/results/part1/`

---

## 🤖 Part 2: Webots R2025a e-puck Simulation

Integrates Q-learning and SARSA agents to train an e-puck robot to navigate a grid arena avoiding static obstacles and reaching a red cylinder goal.

### 1. Live Webots Training
To train inside Webots R2025a:
1. Open **Webots R2025a**.
2. Open the world file: `taxi_project/webots/worlds/navigation.wbt`
3. Set the e-puck robot's controller to `<extern>`.
4. Run the simulation in Webots.
5. In your command shell, run:
   ```bash
   python scripts/run_part2.py
   ```

### 2. Mock Training Mode (Off-Line)
If Webots is not installed or the simulation is closed, `run_part2.py` automatically falls back to an offline mock mode. This maps continuous coordinate transitions and collisions programmatically, allowing validation of the entire training and plotting pipeline:
```bash
python scripts/run_part2.py
```

All trained Q-tables, telemetry logs, and comparative charts are saved in:
`taxi_project/results/part2/`

---

## 🧪 Unit Tests

To run the full suite of mathematical updates, configuration loader, and seeding reproducibility tests:
```bash
pytest tests/
```
