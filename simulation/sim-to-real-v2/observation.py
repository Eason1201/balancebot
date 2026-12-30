import numpy as np
import mujoco


def get_observation(model, data, last_action=0.0):

    # 1. Chassis orientation
    quat = data.qpos[3:7]

    # Convert quaternion to rotation matrix
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, quat)

    rotation = rotation.reshape(3, 3)

    # Pitch angle around Y axis
    theta = np.arctan2(
        -rotation[2, 0],
        rotation[0, 0]
    )

    # 2. Pitch angular velocity
    theta_dot = data.qvel[4]

    # 3. Forward position
    x = data.qpos[0]

    # 4. Forward velocity
    x_dot = data.qvel[0]

    # 5. Previous motor command
    observation = np.array(
        [
            theta,
            theta_dot,
            x,
            x_dot,
            last_action
        ],
        dtype=np.float32
    )

    return observation