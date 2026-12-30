"""BalanceBot hardware-informed v1 Gymnasium environment.
Retains original five-dimensional observations for a controlled transition.
Sensors, encoder estimates, electrical transients and battery sag are NEXT.
"""
import math
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from motor_model import DCMotor
from observation import get_observation


class BalanceBotEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()
        xml_path = Path(__file__).resolve().parent / "models" / "balance_bot.xml"
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.frame_skip = 5
        self.max_steps = 1000
        self.current_step = 0
        self.last_action = 0.0
        self.left_motor = DCMotor()
        self.right_motor = DCMotor()
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.current_step = 0
        self.last_action = 0.0
        angle = self.np_random.uniform(-math.radians(5), math.radians(5))
        self.data.qpos[3:7] = [math.cos(angle / 2), 0, math.sin(angle / 2), 0]
        mujoco.mj_forward(self.model, self.data)
        return get_observation(self.model, self.data, self.last_action), {}

    def step(self, action):
        action_value = float(np.clip(np.asarray(action).reshape(-1)[0], -1.0, 1.0))
        for _ in range(self.frame_skip):
            self.data.ctrl[0] = self.left_motor.calculate_torque(
                action_value, self.data.qvel[6]
            )
            self.data.ctrl[1] = self.right_motor.calculate_torque(
                action_value, self.data.qvel[7]
            )
            mujoco.mj_step(self.model, self.data)
        self.current_step += 1
        self.last_action = action_value
        observation = get_observation(self.model, self.data, self.last_action)
        theta, theta_dot, x, x_dot, _ = map(float, observation)
        reward = 1.0 - 2.0 * theta**2 - 0.3 * x**2 - 0.01 * action_value**2
        # Include sideways roll to avoid false 'success' on sideways falls.
        z_axis = self.data.xmat[self.model.body('chassis').id].reshape(3, 3)[:, 2]
        upright = float(z_axis[2])
        terminated = (abs(theta) > math.radians(30)) or (upright < math.cos(math.radians(30)))
        truncated = self.current_step >= self.max_steps
        if terminated:
            reward -= 10.0
        info = {"pitch": theta, "upright_cosine": upright,
                "left_torque": float(self.data.ctrl[0]),
                "right_torque": float(self.data.ctrl[1])}
        return observation, float(reward), bool(terminated), bool(truncated), info

    def close(self):
        pass
