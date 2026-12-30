import math
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from gymnasium import spaces

from observation import get_observation

# Real-robot reference dimensions (meters). XML geometry must be checked separately.
REAL_WHEEL_SPACING_M = 0.170  # measured center-to-center
REAL_CHASSIS_HEIGHT_M = 0.125  # approximate full vertical envelope, not a rigid box
REAL_WHEEL_RADIUS_M = 0.0325
REAL_ROBOT_MASS_KG = 0.650
REAL_WHOLE_ROBOT_COM_Z_M = 0.040  # estimated above ground
ENCODER_CPR_X2 = 735  # approximate counts per wheel revolution
# DRV8833 VM comes from a 5 V buck regulator, not directly from the 2S pack.
MOTOR_SUPPLY_V = 5.0  # nominal only; load voltage not measured this run
MOTOR_RATED_V = 6.0
# Hardware calibration used 0..60% duty; action [-1, 1] maps to +/-0.60 duty.
MAX_TESTED_PWM_DUTY = 0.60


# ==========================================
# 1. DC Motor Model
# ==========================================

class DCMotor:
    """Provisional drive torque model calibrated to *qualitative* PWM behavior.

    Measured unloaded data (5 V nominal): forward 50% ~57-60 RPM over first
    second; late in a 50% step response ~70-75 RPM. Startup deadzone roughly
    30-40% (direction dependent). These measurements do NOT identify torque,
    electrical current, or true actuator lag. Stall torque remains uncertain.

    A 0 PWM command corresponds to DRV8833 coast, so we do NOT apply a
    synthetic regenerative braking torque at zero command.
    """

    def __init__(self, stall_torque=0.05, no_load_rpm=150.0):
        self.stall_torque = float(stall_torque)  # N m, uncertain estimate
        self.no_load_speed = float(no_load_rpm * 2 * np.pi / 60)
        self.pwm_deadzone = 0.32               # 30-40% startup bracket
        self.max_pwm = MAX_TESTED_PWM_DUTY
        self.command_lag_s = 0.02               # provisional, NOT inferred from wheel speed
        self.applied_duty = 0.0

    def reset(self):
        self.applied_duty = 0.0

    def calculate_torque(self, action, omega, dt):
        commanded_duty = float(np.clip(action, -1.0, 1.0)) * self.max_pwm
        # Hypothesized small command/driver lag. Randomized in DR; not measured.
        alpha = 1.0 - math.exp(-float(dt) / max(self.command_lag_s, 1e-4))
        self.applied_duty += alpha * (commanded_duty - self.applied_duty)
        duty = self.applied_duty
        if abs(duty) <= self.pwm_deadzone:
            return 0.0  # coast / cannot overcome modeled breakaway deadzone
        sign = 1.0 if duty > 0.0 else -1.0
        # Voltage / back-EMF approximation. The torque scale and free-speed
        # slope remain uncertain; randomize rather than declaring them measured.
        effective_drive = (abs(duty) - self.pwm_deadzone) / (1.0 - self.pwm_deadzone)
        electromotive = sign * effective_drive
        torque = self.stall_torque * (electromotive - float(omega) / self.no_load_speed)
        return float(np.clip(torque, -self.stall_torque, self.stall_torque))


# ==========================================
# 2. Gymnasium Environment
# ==========================================

class SimulatedIMU:
    """Simplified pitch IMU using specific force and noisy gyro measurements.

    The gyro/accelerometer are assumed aligned to the chassis axes.
    This is an initial model, not a full MPU6050 calibration.
    """

    def __init__(self, alpha=0.995, gyro_noise=0.003, accel_noise=0.08):
        self.alpha = alpha
        self.gyro_noise = gyro_noise       # rad/s RMS per control sample
        self.accel_noise = accel_noise     # m/s^2 RMS per axis/sample
        self.pitch = 0.0
        self.pitch_rate = 0.0
        self.gyro_bias = 0.0
        self.gyro_bias_estimate = 0.0
        self.previous_velocity = np.zeros(3, dtype=np.float64)

    def reset(self, data, chassis_id, rng):
        # At startup the simulated robot is at rest. Emulate a short stationary
        # gyro calibration without altering the actual (unknown) sensor bias.
        self.gyro_bias = float(rng.normal(0.0, 0.003))
        calibration_samples = 200
        calibration_noise = rng.normal(0.0, self.gyro_noise, size=calibration_samples)
        self.gyro_bias_estimate = float(self.gyro_bias + np.mean(calibration_noise))
        self.previous_velocity = np.array(data.qvel[:3], copy=True)
        rotation = data.xmat[chassis_id].reshape(3, 3)
        gravity_specific_force = rotation.T @ np.array([0.0, 0.0, 9.81])
        # Average multiple static samples to initialize attitude consistently.
        accelerometer_samples = gravity_specific_force[None, :] + rng.normal(
            0.0, self.accel_noise, size=(calibration_samples, 3)
        )
        averaged_accel = np.mean(accelerometer_samples, axis=0)
        self.pitch = float(np.arctan2(-averaged_accel[0], averaged_accel[2]))
        self.pitch_rate = 0.0
        return self.pitch, self.pitch_rate

    def update(self, data, chassis_id, rng, dt):
        velocity = np.asarray(data.qvel[:3], dtype=np.float64).copy()
        world_acceleration = (velocity - self.previous_velocity) / dt
        self.previous_velocity = velocity
        # Accelerometers measure specific force: acceleration minus gravity.
        specific_force_world = world_acceleration + np.array([0.0, 0.0, 9.81])
        rotation = data.xmat[chassis_id].reshape(3, 3)
        specific_force_body = rotation.T @ specific_force_world
        accel_x = specific_force_body[0] + rng.normal(0.0, self.accel_noise)
        accel_z = specific_force_body[2] + rng.normal(0.0, self.accel_noise)
        accel_pitch = float(np.arctan2(-accel_x, accel_z))
        gyro_measurement = (
            float(data.qvel[4]) + self.gyro_bias
            + rng.normal(0.0, self.gyro_noise)
        )
        gyro_rate = gyro_measurement - self.gyro_bias_estimate
        predicted_pitch = self.pitch + gyro_rate * dt
        # Shortest angular difference prevents wrap jumps near +/- pi.
        correction = np.arctan2(
            np.sin(accel_pitch - predicted_pitch),
            np.cos(accel_pitch - predicted_pitch),
        )
        self.pitch = float(predicted_pitch + (1.0 - self.alpha) * correction)
        self.pitch_rate = float(gyro_rate)
        return self.pitch, self.pitch_rate

class EncoderOdometry:
    """Quantized wheel-encoder odometry for primarily straight-line balancing.

    Encoder counts are relative to the chassis, so pitch change is included
    when estimating translation. The supplied pitch is the simulated IMU estimate.
    """

    def __init__(self, wheel_radius=REAL_WHEEL_RADIUS_M, counts_per_rev=ENCODER_CPR_X2):
        self.wheel_radius = float(wheel_radius)
        self.counts_per_rev = int(counts_per_rev)
        self.meters_per_rad = self.wheel_radius
        self.radians_per_count = 2.0 * np.pi / self.counts_per_rev
        self.x = 0.0
        self.x_dot = 0.0
        self.velocity_filter_alpha = 0.35  # EMA smoothing for 100 Hz odometry
        self.left_zero = 0.0
        self.right_zero = 0.0
        self.previous_left_count = 0
        self.previous_right_count = 0
        self.previous_pitch = 0.0

    def reset(self, data, pitch):
        self.x = 0.0
        self.x_dot = 0.0
        self.left_zero = float(data.qpos[7])
        self.right_zero = float(data.qpos[8])
        self.previous_left_count = 0
        self.previous_right_count = 0
        self.previous_pitch = float(pitch)

    def update(self, data, pitch, dt):
        left_counts = int(np.rint(
            (float(data.qpos[7]) - self.left_zero) / self.radians_per_count
        ))
        right_counts = int(np.rint(
            (float(data.qpos[8]) - self.right_zero) / self.radians_per_count
        ))
        left_delta = left_counts - self.previous_left_count
        right_delta = right_counts - self.previous_right_count
        delta_relative_angle = (
            0.5 * (left_delta + right_delta) * self.radians_per_count
        )
        # For a +Y axle, positive wheel rotation rolls toward +X.
        delta_pitch = float(pitch) - self.previous_pitch
        delta_x = self.wheel_radius * (delta_relative_angle + delta_pitch)
        self.x += delta_x
        raw_velocity = delta_x / float(dt)
        self.x_dot = (
            self.velocity_filter_alpha * raw_velocity
            + (1.0 - self.velocity_filter_alpha) * self.x_dot
        )
        self.previous_left_count = left_counts
        self.previous_right_count = right_counts
        self.previous_pitch = float(pitch)
        return self.x, self.x_dot


class BalanceBotEnv(gym.Env):

    def __init__(self, domain_randomization=False, disturbance_randomization=False):

        super().__init__()

        # Load MuJoCo model
        self.model = mujoco.MjModel.from_xml_path(
            str(Path(__file__).resolve().parent / "models" / "balance_bot.xml")
        )

        self.data = mujoco.MjData(self.model)

        # Simulation settings
        self.frame_skip = 5
        self.max_steps = 1000
        self.current_step = 0

        # Motor models
        # JGA25-370, DRV8833 at nominal 5 V; torque scale is unmeasured.
        self.left_motor = DCMotor(
            stall_torque=0.05,
            no_load_rpm=150.0
        )

        self.right_motor = DCMotor(
            stall_torque=0.05,
            no_load_rpm=150.0
        )


        self.last_action = 0.0

        # Measured approximate wheel-shaft encoder x2 counts/revolution.
        self.odometry = EncoderOdometry(wheel_radius=REAL_WHEEL_RADIUS_M, counts_per_rev=ENCODER_CPR_X2)
        self.chassis_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "chassis"
        )
        if self.chassis_id < 0:
            raise ValueError("MuJoCo XML must define a body named 'chassis'")
        self.imu = SimulatedIMU()
        # Domain randomization is opt-in. The existing evaluation path stays fixed.
        self.domain_randomization = bool(domain_randomization)
        # Optional randomized push training; disabled during ordinary evaluation.
        self.disturbance_randomization = bool(disturbance_randomization)
        self.disturbance_start = float("inf")
        self.disturbance_end = float("inf")
        self.disturbance_force = 0.0
        self.disturbance_point_local = np.array([0.0, 0.0, 0.105])
        self._base_chassis_mass = float(self.model.body_mass[self.chassis_id])
        self._base_chassis_inertia = self.model.body_inertia[self.chassis_id].copy()
        self._ground_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "ground"
        )
        self._left_wheel_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "left_wheel_geom"
        )
        self._right_wheel_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "right_wheel_geom"
        )
        self._randomized_geom_ids = (
            self._ground_geom_id, self._left_wheel_geom_id,
            self._right_wheel_geom_id,
        )
        self._base_geom_friction = {
            geom_id: self.model.geom_friction[geom_id].copy()
            for geom_id in self._randomized_geom_ids
        }
        self._base_stall_torque = 0.05
        self._base_no_load_speed = 150.0 * 2.0 * np.pi / 60.0
        # Geometry is defined by models/balance_bot.xml, not by Python.
        # Keep these measured references available for the next XML revision.
        self.real_wheel_spacing_m = REAL_WHEEL_SPACING_M
        self.real_chassis_height_m = REAL_CHASSIS_HEIGHT_M

        # Action space
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32
        )

        # Observation space
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(5,),
            dtype=np.float32
        )

    def _configure_physics(self):
        """Sample one coherent set of physical parameters per episode."""
        if self.domain_randomization:
            mass_scale = float(self.np_random.uniform(0.85, 1.15))
            friction_scale = float(self.np_random.uniform(0.70, 1.20))
            torque_scale = float(self.np_random.uniform(0.80, 1.20))
            rpm_scale = float(self.np_random.uniform(0.75, 1.25))
            deadzone = float(self.np_random.uniform(0.26, 0.40))
            lag_s = float(self.np_random.uniform(0.005, 0.060))
        else:
            mass_scale = friction_scale = torque_scale = rpm_scale = 1.0
            deadzone, lag_s = 0.32, 0.020

        self.model.body_mass[self.chassis_id] = self._base_chassis_mass * mass_scale
        self.model.body_inertia[self.chassis_id] = self._base_chassis_inertia * mass_scale
        for geom_id in self._randomized_geom_ids:
            self.model.geom_friction[geom_id] = self._base_geom_friction[geom_id]
            # Randomize sliding friction only; leave torsional/rolling terms fixed.
            self.model.geom_friction[geom_id, 0] *= friction_scale
        for motor in (self.left_motor, self.right_motor):
            motor.stall_torque = self._base_stall_torque * torque_scale
            motor.no_load_speed = self._base_no_load_speed * rpm_scale
            motor.pwm_deadzone = deadzone
            motor.command_lag_s = lag_s

        # Recompute constants derived from modified inertial properties.
        mujoco.mj_setConst(self.model, self.data)

    # ======================================
    # Reset
    # ======================================

    def reset(self, *, seed=None, options=None):

        super().reset(seed=seed)
        self._configure_physics()

        mujoco.mj_resetData(
            self.model,
            self.data
        )
        self.data.qfrc_applied[:] = 0.0
        # Sample at most one push per episode, in either X direction.
        if self.disturbance_randomization and self.np_random.random() < 0.9:
            self.disturbance_start = float(self.np_random.uniform(1.0, 6.0))
            duration = float(self.np_random.uniform(0.05, 0.15))
            self.disturbance_end = self.disturbance_start + duration
            magnitude = float(self.np_random.uniform(0.0, 0.9))
            direction = float(self.np_random.choice([-1.0, 1.0]))
            self.disturbance_force = magnitude * direction
        else:
            self.disturbance_start = float("inf")
            self.disturbance_end = float("inf")
            self.disturbance_force = 0.0
        self.current_step = 0
        self.last_action = 0.0
        self.left_motor.reset()
        self.right_motor.reset()

        # Random initial pitch
        angle = self.np_random.uniform(
            -math.radians(5),
            math.radians(5)
        )

        # Set orientation quaternion
        self.data.qpos[3] = math.cos(angle / 2)
        self.data.qpos[4] = 0.0
        self.data.qpos[5] = math.sin(angle / 2)
        self.data.qpos[6] = 0.0

        mujoco.mj_forward(
            self.model,
            self.data
        )

        observation = get_observation(
            self.model,
            self.data,
            self.last_action
        )

        estimated_pitch, estimated_rate = self.imu.reset(
            self.data, self.chassis_id, self.np_random
        )
        self.odometry.reset(self.data, pitch=estimated_pitch)
        observation[0] = np.float32(estimated_pitch)
        observation[1] = np.float32(estimated_rate)
        observation[2] = np.float32(0.0)
        observation[3] = np.float32(0.0)
        return observation, {}

    # ======================================
    # Step
    # ======================================

    def step(self, action):

        # Convert neural network action
        action_value = float(
            np.clip(action[0], -1.0, 1.0)
        )

        # Physics simulation
        for _ in range(self.frame_skip):

            # Read wheel angular velocities
            left_omega = float(
                self.data.qvel[6]
            )

            right_omega = float(
                self.data.qvel[7]
            )

            # Calculate motor torques
            left_torque = (
                self.left_motor.calculate_torque(
                    action_value,
                    left_omega,
                    float(self.model.opt.timestep)
                )
            )

            right_torque = (
                self.right_motor.calculate_torque(
                    action_value,
                    right_omega,
                    float(self.model.opt.timestep)
                )
            )

            # Apply torque to MuJoCo
            self.data.ctrl[0] = left_torque
            self.data.ctrl[1] = right_torque

            # An external push is applied over individual 2 ms physics steps.
            # Keep this conditional so the separate evaluation script can
            # inject its own force when disturbance randomization is disabled.
            if self.disturbance_randomization:
                self.data.qfrc_applied[:] = 0.0
                if self.disturbance_start <= self.data.time < self.disturbance_end:
                    rotation = self.data.xmat[self.chassis_id].reshape(3, 3)
                    application_point = (
                        self.data.xpos[self.chassis_id]
                        + rotation @ self.disturbance_point_local
                    )
                    mujoco.mj_applyFT(
                        self.model,
                        self.data,
                        np.array([self.disturbance_force, 0.0, 0.0]),
                        np.zeros(3),
                        application_point,
                        self.chassis_id,
                        self.data.qfrc_applied,
                    )

            # Advance physics
            mujoco.mj_step(
                self.model,
                self.data
            )

        self.current_step += 1

        self.last_action = action_value

        # Read robot state
        observation = get_observation(
            self.model,
            self.data,
            self.last_action
        )
        control_dt = self.frame_skip * self.model.opt.timestep
        estimated_pitch, estimated_rate = self.imu.update(
            self.data, self.chassis_id, self.np_random, dt=control_dt
        )
        x_est, x_dot_est = self.odometry.update(
            self.data, pitch=estimated_pitch, dt=control_dt
        )
        observation[0] = np.float32(estimated_pitch)
        observation[1] = np.float32(estimated_rate)
        observation[2] = np.float32(x_est)
        observation[3] = np.float32(x_dot_est)

        theta = float(observation[0])
        theta_dot = float(observation[1])
        x = float(observation[2])
        x_dot = float(observation[3])

        # ==================================
        # Reward
        # ==================================

        reward = (
            1.0
            - 2.0 * theta**2
            - 0.3 * x**2
            - 0.01 * action_value**2
        )

        # ==================================
        # Termination
        # ==================================

        # The policy receives noisy sensor observations, but the simulator
        # determines falls from ground-truth chassis pitch.
        true_observation = get_observation(
            self.model, self.data, self.last_action
        )
        true_theta = float(true_observation[0])
        terminated = abs(true_theta) > math.radians(30)

        truncated = (
            self.current_step >= self.max_steps
        )

        if terminated:
            reward -= 10.0

        info = {}

        return (
            observation,
            float(reward),
            terminated,
            truncated,
            info
        )

    def close(self):
        pass