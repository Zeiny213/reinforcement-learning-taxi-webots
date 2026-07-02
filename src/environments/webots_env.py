import os
import sys
import numpy as np
import gymnasium as gym
from gymnasium import spaces

try:
    from controller import Supervisor
    WEBOTS_AVAILABLE = True
except ImportError:
    WEBOTS_AVAILABLE = False

class WebotsNavigationEnv(gym.Env):
    """
    Gymnasium environment wrapping a Webots R2025a e-puck robot navigation task.
    Enforces the standardized Gymnasium Env interface.
    """
    def __init__(self, grid_size: int = 6, max_steps: int = 100):
        super().__init__()
        self.grid_size = grid_size
        self.max_steps_per_episode = max_steps
        
        # Action space: 0: Move Forward, 1: Turn Left, 2: Turn Right, 3: Stop
        self.action_space = spaces.Discrete(4)
        
        # Observation space: 1D grid cell index (0 to grid_size^2 - 1)
        self.observation_space = spaces.Discrete(grid_size * grid_size)
        
        # Goal position (mapped to X and Y in the arena)
        self.goal_pos = np.array([0.3, 0.3])
        self.goal_state = self._coords_to_state(self.goal_pos[0], self.goal_pos[1])
        
        if not WEBOTS_AVAILABLE:
            print("[Warning] Webots controller library not available. Environment will run in mock mode.")
            self.supervisor = None
            return
            
        # Initialize Webots Supervisor
        self.supervisor = Supervisor()
        self.timestep = int(self.supervisor.getBasicTimeStep())
        
        # Initialize Motors
        self.left_motor = self.supervisor.getDevice("left wheel motor")
        self.right_motor = self.supervisor.getDevice("right wheel motor")
        self.left_motor.setPosition(float('inf'))
        self.right_motor.setPosition(float('inf'))
        self.left_motor.setVelocity(0.0)
        self.right_motor.setVelocity(0.0)
        
        # Initialize Proximity Sensors
        self.ps = [self.supervisor.getDevice(f"ps{i}") for i in range(8)]
        for sensor in self.ps:
            sensor.enable(self.timestep)
            
        # Get reference to the Robot node itself for position tracking and resetting
        self.robot_node = self.supervisor.getSelf()
        self.trans_field = self.robot_node.getField("translation")
        self.rot_field = self.robot_node.getField("rotation")
        
        self.current_step = 0
        
    def _coords_to_state(self, x: float, y: float) -> int:
        """Converts continuous (x, y) coordinates within [-0.6, 0.6] to a discrete state ID."""
        # Translate to [0, 1.2]
        tx = x + 0.6
        ty = y + 0.6
        
        # Scale to grid cell index [0, grid_size - 1]
        ix = int(np.clip(tx / (1.2 / self.grid_size), 0, self.grid_size - 1))
        iy = int(np.clip(ty / (1.2 / self.grid_size), 0, self.grid_size - 1))
        
        return ix + self.grid_size * iy

    def reset(self, seed=None, options=None):
        """Resets the robot to the starting position."""
        super().reset(seed=seed)
        self.current_step = 0
        
        if self.supervisor is None:
            # Mock mode reset
            self.mock_x, self.mock_y = -0.4, -0.4
            return self._coords_to_state(self.mock_x, self.mock_y), {}
            
        # Teleport robot using supervisor fields
        self.trans_field.setSFVec3f([-0.4, -0.4, 0.0])
        self.rot_field.setSFRotation([0.0, 0.0, 1.0, 0.0])
        self.robot_node.resetPhysics()
        
        # Stop wheels
        self.left_motor.setVelocity(0.0)
        self.right_motor.setVelocity(0.0)
        
        # Let simulation advance one step to refresh sensors
        self.supervisor.step(self.timestep)
        
        pos = self.trans_field.getSFVec3f()
        state = self._coords_to_state(pos[0], pos[1])
        return state, {}

    def step(self, action: int):
        """Applies action, advances simulation, returns transition metrics."""
        self.current_step += 1
        
        if self.supervisor is None:
            # Mock mode step
            prev_state = self._coords_to_state(self.mock_x, self.mock_y)
            # Apply mock movement
            step_size = 0.2
            if action == 0:  # Forward (towards goal, say North/East direction)
                self.mock_x = min(0.6, self.mock_x + step_size * 0.707)
                self.mock_y = min(0.6, self.mock_y + step_size * 0.707)
            elif action == 1:  # Left
                self.mock_x = max(-0.6, self.mock_x - step_size)
            elif action == 2:  # Right
                self.mock_y = max(-0.6, self.mock_y - step_size)
                
            state = self._coords_to_state(self.mock_x, self.mock_y)
            
            # Check goal
            terminated = (state == self.goal_state)
            reward = 100.0 if terminated else -1.0
            truncated = (self.current_step >= self.max_steps_per_episode)
            return state, reward, terminated, truncated, {}

        # Set wheel velocities based on action
        max_vel = 6.28  # Rad/s
        if action == 0:  # Move Forward
            self.left_motor.setVelocity(max_vel)
            self.right_motor.setVelocity(max_vel)
        elif action == 1:  # Turn Left
            self.left_motor.setVelocity(-max_vel * 0.5)
            self.right_motor.setVelocity(max_vel * 0.5)
        elif action == 2:  # Turn Right
            self.left_motor.setVelocity(max_vel * 0.5)
            self.right_motor.setVelocity(-max_vel * 0.5)
        elif action == 3:  # Stop
            self.left_motor.setVelocity(0.0)
            self.right_motor.setVelocity(0.0)
            
        # Step simulation for a fixed interval (10 steps = 320ms) to allow physical movement
        collision = False
        for _ in range(10):
            if self.supervisor.step(self.timestep) == -1:
                break
            # Check for proximity sensor collisions (max value is 4096.0, > 120 means obstacle)
            ps_vals = [s.getValue() for s in self.ps]
            if any(val > 120.0 for val in ps_vals):
                collision = True
                break
                
        # Read new robot position
        pos = self.trans_field.getSFVec3f()
        x, y = pos[0], pos[1]
        state = self._coords_to_state(x, y)
        
        # Calculate reward and termination conditions
        terminated = False
        reward = -1.0  # Step penalty
        
        # Check goal proximity
        dist_to_goal = np.linalg.norm(np.array([x, y]) - self.goal_pos)
        if dist_to_goal < 0.08:
            reward = 100.0
            terminated = True
            print("[Webots] Reached the goal position!")
        elif collision:
            reward = -20.0
            terminated = True  # Reset episode on collision to speed up learning
            print("[Webots] Collision detected!")
            
        # Check truncation
        truncated = (self.current_step >= self.max_steps_per_episode)
        
        # Stop motors if terminated
        if terminated or truncated:
            self.left_motor.setVelocity(0.0)
            self.right_motor.setVelocity(0.0)
            
        return state, reward, terminated, truncated, {}
