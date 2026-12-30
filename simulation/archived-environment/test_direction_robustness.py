"""Evaluate a balancing policy against horizontal pushes from eight directions.

Run from the project root:
    python test_direction_robustness.py

Does not train or overwrite a model. The same seeds are used for each angle.
"""

import math

import mujoco
import numpy as np
from stable_baselines3 import PPO

from balence_env import BalanceBotEnv

MODEL_PATH = "balancebot_ppo_disturbance"
SEEDS = range(100)
ANGLES_DEG = range(0, 360, 45)
PUSH_FORCE_N = 0.5
PUSH_START_S = 3.0
PUSH_DURATION_S = 0.1
PUSH_POINT_LOCAL_M = np.array([0.0, 0.0, 0.105])
MAX_TILT_DEG = 30.0


def chassis_tilt_deg(env):
    # This checks total chassis tilt, including roll, not just pitch.
    rotation = env.data.xmat[env.chassis_id].reshape(3, 3)
    cos_tilt = float(np.clip(rotation[2, 2], -1.0, 1.0))
    return math.degrees(math.acos(cos_tilt))


def run_episode(policy, seed, direction_deg):
    env = BalanceBotEnv(
        domain_randomization=True,
        disturbance_randomization=False,
    )
    try:
        obs, _ = env.reset(seed=seed)
        angle_rad = math.radians(direction_deg)
        force_world = PUSH_FORCE_N * np.array(
            [math.cos(angle_rad), math.sin(angle_rad), 0.0]
        )
        max_tilt = chassis_tilt_deg(env)
        fell = False
        reached_time_limit = False
        push_steps = 0
        initial_xy = env.data.qpos[:2].copy()

        while True:
            t = float(env.data.time)
            env.data.qfrc_applied[:] = 0.0
            if PUSH_START_S <= t < PUSH_START_S + PUSH_DURATION_S - 1e-9:
                rotation = env.data.xmat[env.chassis_id].reshape(3, 3)
                point_world = (
                    env.data.xpos[env.chassis_id]
                    + rotation @ PUSH_POINT_LOCAL_M
                )
                mujoco.mj_applyFT(
                    env.model,
                    env.data,
                    force_world,
                    np.zeros(3),
                    point_world,
                    env.chassis_id,
                    env.data.qfrc_applied,
                )
                push_steps += 1

            action, _ = policy.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            max_tilt = max(max_tilt, chassis_tilt_deg(env))
            fell = bool(terminated or max_tilt > MAX_TILT_DEG)
            reached_time_limit = bool(truncated)
            if fell or truncated:
                break

        xy_drift = float(np.linalg.norm(env.data.qpos[:2] - initial_xy))
        return {
            "success": bool(reached_time_limit and not fell and push_steps > 0),
            "pushed": push_steps > 0,
            "duration": float(env.data.time),
            "max_tilt": max_tilt,
            "xy_drift": xy_drift,
        }
    finally:
        env.close()


def main():
    policy = PPO.load(MODEL_PATH, device="cpu")
    print(f"Model: {MODEL_PATH}")
    print(f"Push: {PUSH_FORCE_N:.2f} N for {PUSH_DURATION_S:.2f} s from t={PUSH_START_S:.1f} s")
    print("Angles measured in world XY plane: 0 deg = +X, 90 deg = +Y")
    print("Success requires 10 s and total chassis tilt <= 30 deg (pitch AND roll).\n")
    print(" angle | pushed | success | mean time | worst tilt | mean XY drift")
    print("-------+--------+---------+-----------+------------+--------------")

    for angle_deg in ANGLES_DEG:
        results = [run_episode(policy, seed, angle_deg) for seed in SEEDS]
        pushed = sum(r["pushed"] for r in results)
        successes = sum(r["success"] for r in results)
        success_pct = 100.0 * successes / len(results)
        mean_duration = np.mean([r["duration"] for r in results])
        worst_tilt = max(r["max_tilt"] for r in results)
        mean_drift = np.mean([r["xy_drift"] for r in results])
        print(
            f" {angle_deg:>5} | {pushed:>6}/{len(results):<3} |"
            f" {success_pct:>6.1f}% | {mean_duration:>8.2f}s |"
            f" {worst_tilt:>9.2f}° | {mean_drift:>10.3f} m"
        )


if __name__ == "__main__":
    main()
