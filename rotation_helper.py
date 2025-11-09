import numpy as np
from scipy.spatial.transform import Rotation as R
import pinocchio as pin


def get_gravity_orientation(quaternion):
    qw = quaternion[0]
    qx = quaternion[1]
    qy = quaternion[2]
    qz = quaternion[3]

    gravity_orientation = np.zeros(3)

    gravity_orientation[0] = 2 * (-qz * qx + qw * qy)
    gravity_orientation[1] = -2 * (qz * qy + qw * qx)
    gravity_orientation[2] = 1 - 2 * (qw * qw + qz * qz)

    return gravity_orientation


def transform_imu_data(waist_yaw, waist_yaw_omega, imu_quat, imu_omega):
    RzWaist = R.from_euler("z", waist_yaw).as_matrix()
    R_torso = R.from_quat([imu_quat[1], imu_quat[2], imu_quat[3], imu_quat[0]]).as_matrix()
    R_pelvis = np.dot(R_torso, RzWaist.T)
    w = np.dot(RzWaist, imu_omega[0]) - np.array([0, 0, waist_yaw_omega])
    return R.from_matrix(R_pelvis).as_quat()[[3, 0, 1, 2]], w

def make_transform(xyz, rpy):
    """Create a 4x4 homogeneous transform from xyz + rpy (in radians)."""
    T = np.eye(4)
    T[:3, :3] = R.from_euler('xyz', rpy).as_matrix()
    T[:3, 3] = xyz
    return T

def april_tag_to_root_fk(pose_t, pose_R, model, data, q):
    """
    Converts AprilTag pose in optical frame to pelvis frame using full Pinocchio FK.

    Args:
        pose_t: (3, 1) translation vector from AprilTag detector
        pose_R: (3, 3) rotation matrix from AprilTag detector
        model: Pinocchio model (from buildModelFromUrdf)
        data: Pinocchio data (from model.createData())
        q: full joint configuration (including floating base if needed)

    Returns:
        T_tag_in_pelvis: 4x4 homogeneous transform of tag in pelvis frame
    """

    # Step 0: Convert AprilTag pose to homogeneous transform
    T_tag_in_opt = np.eye(4)
    T_tag_in_opt[:3, :3] = np.array(pose_R)
    T_tag_in_opt[:3, 3] = np.array(pose_t).reshape((3,))

    # Step 1: Optical → Camera body frame (z-forward to z-up)
    T_opt_to_body = np.eye(4)
    T_opt_to_body[:3, :3] = R.from_matrix([[0, 0, 1], [-1, 0, 0], [0, -1, 0]]).as_matrix()

    # Step 2: Compute FK from Pinocchio
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)

    cam_frame_id = model.getFrameId("d435_link")  # camera body frame
    T_cam_in_pelvis = data.oMf[cam_frame_id].homogeneous

    # Step 3: Compose full transform
    T_tag_in_pelvis = T_cam_in_pelvis @ T_opt_to_body @ T_tag_in_opt

    # Step 4: Optional RPY correction (matches your policy's expected rotation)
    rpy_orig = [-np.pi, 0, -np.pi / 2]
    R_orig = R.from_euler('xyz', rpy_orig)
    R_correction = R_orig.inv()
    T_tag_in_pelvis[:3, :3] = R_correction.as_matrix() @ T_tag_in_pelvis[:3, :3]

    return T_tag_in_pelvis


def april_tag_to_root(pose_t, pose_R):
    # Step 0: Convert rotation matrix and translation to homogeneous transform
    T_tag_in_opt = np.zeros((4, 4))
    T_tag_in_opt[:3, :3] = np.array(pose_R)
    T_tag_in_opt[:3, 3] = np.array(pose_t)[:, 0]
    T_tag_in_opt[3, 3] = 1

    # Step 1: Optical → Camera Body (z-forward to z-up)
    T_opt_to_body = np.eye(4)
    T_opt_to_body[:3, :3] = R.from_matrix([[0,0,1],[-1,0,0],[0,-1,0]]).as_matrix()


    # Step 2: d435_link in torso_link
    T_d435_in_torso = make_transform(
        [0.0576235, 0.01753, 0.41987],
        [0.0, 0.8307767, 0.0]
    )

    # Step 3: torso_link in waist_roll_link
    T_torso_in_waist_roll = make_transform(
        [0.0, 0.0, 0.019],
        [0.0, 0.0, 0.0]
    )

    # Step 4: waist_roll_link in waist_yaw_link
    T_waist_roll_in_waist_yaw = make_transform(
        [-0.0039635, 0.0, 0.035],
        [0.0, 0.0, 0.0]
    )

    # Step 5: waist_yaw_link in pelvis_link
    T_waist_yaw_in_pelvis = make_transform(
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0]
    )

    # Step 6: Compose entire chain
    T_opt_in_pelvis = (
        T_waist_yaw_in_pelvis @
        T_waist_roll_in_waist_yaw @
        T_torso_in_waist_roll @
        T_d435_in_torso @
        T_opt_to_body
    )

    # Final Step: Transform tag pose to pelvis (root) frame
    T_tag_in_pelvis = T_opt_in_pelvis @ T_tag_in_opt

    # Final Step: Transform pose to expected frame from policy
    # Roll, pitch, yaw when viewing tag straight on (should be 0, 0, 0)
    rpy_orig = [-np.pi, 0, -np.pi / 2]
    R_orig = R.from_euler('xyz', rpy_orig)

    # Inverse rotation to cancel it out
    R_correction = R_orig.inv()

    # Build full 4x4 homogeneous transform (identity translation)
    T_correction = np.eye(4)
    T_correction[:3, :3] = R_correction.as_matrix()

    T_tag_in_pelvis[:3, :3] = R_correction.as_matrix() @ T_tag_in_pelvis[:3, :3]

    # Shift from face of box to center
    # T_tag_in_pelvis[:3, 3] -= T_tag_in_pelvis[:3, :3] @ np.array([0., 0., 0.125]).reshape((3, 1))

    # T_tag_in_pelvis = T_correction @ T_tag_in_pelvis
    return T_tag_in_pelvis

def quat_order(q, w_first=True):
    # Takes in quaternion and converts it from x, y, z, w order to w, x, y, z order or vice versa
    if w_first:  # Assume in x, y, z, w order
        x, y, z, w = q[0].copy(), q[1].copy(), q[2].copy(), q[3].copy()
        q[0] = w
        q[1] = x
        q[2] = y
        q[3] = z
    else:  # Assume in w, x, y, z order
        w, x, y, z = q[0].copy(), q[1].copy(), q[2].copy(), q[3].copy()
        q[0] = x
        q[1] = y
        q[2] = z
        q[3] = w
    return q