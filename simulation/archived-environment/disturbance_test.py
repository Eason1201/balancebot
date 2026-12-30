"""BalanceBot: apply a brief horizontal push at the chassis top.

Run on macOS from the project's root directory:
    mjpython disturbance_test.py

Requires balence_env.py, models/balance_bot.xml, and balancebot_ppo.zip.
"""

import time

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO

from balence_env import BalanceBotEnv


# Disturbance configuration
PUSH_FORCE_N = 0.5
PUSH_START_S = 3.0
PUSH_END_S = 3.1

# The top of the chassis box is 0.105 m above the chassis body origin:
# geom local z=0.03 plus geom half-height=0.075.
CHASSIS_TOP_LOCAL = np.array([0.0, 0.0, 0.105], dtype=np.float64)


def main():
    env = BalanceBotEnv()
    policy = PPO.load("balancebot_ppo")

    body_id = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_BODY, "chassis"
    )
    if body_id < 0:
        raise ValueError("Body 'chassis' was not found in the MuJoCo model")

    observation, _ = env.reset(seed=42)
    push_announced = False
    episode = 1
    control_dt = env.model.opt.timestep * env.frame_skip

    try:
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            while viewer.is_running():
                wall_start = time.perf_counter()
                sim_time = env.data.time

                # Prevent any applied force from leaking into the next control step.
                env.data.qfrc_applied[:] = 0.0
                env.data.xfrc_applied[:] = 0.0

                if PUSH_START_S <= sim_time < PUSH_END_S:
                    # World-frame force (along +X) applied at the *moving*
                    # top of the chassis, not at the center of mass.
                    force_world = np.array(
                        [PUSH_FORCE_N, 0.0, 0.0], dtype=np.float64
                    )
                    torque_world = np.zeros(3, dtype=np.float64)
                    rotation_world_from_body = env.data.xmat[body_id].reshape(3, 3)
                    point_world = (
                        env.data.xpos[body_id]
                        + rotation_world_from_body @ CHASSIS_TOP_LOCAL
                    )

                    # Adds the corresponding generalized force to qfrc_applied.
                    mujoco.mj_applyFT(
                        env.model,
                        env.data,
                        force_world,
                        torque_world,
                        point_world,
                        body_id,
                        env.data.qfrc_applied,
                    )

                    if not push_announced:
                        print(f"Episode {episode}: top push applied at t={sim_time:.2f}s")
                        push_announced = True

                action, _ = policy.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, info = env.step(action)
                viewer.sync()

                if terminated or truncated:
                    print(
                        f"Episode {episode} ended at t={env.data.time:.2f}s; "
                        f"fell={terminated}, time_limit={truncated}"
                    )
                    observation, _ = env.reset()
                    env.data.qfrc_applied[:] = 0.0
                    env.data.xfrc_applied[:] = 0.0
                    push_announced = False
                    episode += 1
                    viewer.sync()

                delay = control_dt - (time.perf_counter() - wall_start)
                if delay > 0:
                    time.sleep(delay)
    finally:
        env.close()


if __name__ == "__main__":
    main()
