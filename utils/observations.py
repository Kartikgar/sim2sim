import numpy as np
from scipy.spatial.transform import Rotation as R


def get_projected_gravity(quaternion):
    qw = quaternion[0]
    qx = quaternion[1]
    qy = quaternion[2]
    qz = quaternion[3]

    projected_gravity = np.zeros(3)

    projected_gravity[0] = 2 * (-qz * qx + qw * qy)
    projected_gravity[1] = -2 * (qz * qy + qw * qx)
    projected_gravity[2] = 1 - 2 * (qw * qw + qz * qz)

    return projected_gravity