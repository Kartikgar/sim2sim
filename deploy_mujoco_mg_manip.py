import time
from datetime import datetime
from pathlib import Path

import mujoco.viewer
import mujoco
import numpy as np
import torch
import yaml
import cv2
from indexing import sim_to_real_joint_values, real_to_sim_joint_values
from utils.buffer import ObsBuffer
from utils.observations import get_projected_gravity
from rotation_helper import get_gravity_orientation, transform_imu_data, april_tag_to_root, april_tag_to_root_fk, quat_order
import pinocchio as pin
from scipy.spatial.transform import Rotation as R
from nav import *
import random

# Global seed (can be overridden via --seed CLI arg in __main__)
SEED = 1
def pd_control(target_q, q, kp, target_dq, dq, kd):
    """Calculates torques from position commands"""
    return (target_q - q) * kp + (target_dq - dq) * kd


def compute_observation_mg(config, omega, projected_gravity, cmd, qj, dqj, action, noise=None):
    cmd_scale = config["cmd_scale"]
    num_actions = config["sim_dof"]
    num_obs = config["num_obs"]

    obs = np.zeros(num_obs, dtype=np.float32)

    if noise is None:
        noise = create_noise_vector(config)
    
    obs[:3] = omega + noise['ang_vel']
    obs[3:6] = projected_gravity + noise['projected_gravity']
    obs[6:10] = cmd * cmd_scale + noise['cmd']
    obs[10 : 10 + num_actions] = qj + noise['dof_pos']
    obs[10 + num_actions : 10 + 2 * num_actions] = dqj + noise['dof_vel']
    obs[10 + 2 * num_actions : 10 + 3 * num_actions] = action + noise['action']
    # print(f"cmd-received={obs[6:10]}")
    return obs

def compute_observation_mg_manip(config, omega, projected_gravity, cmd, qj, dqj, action, box_pose, noise=None):
    cmd_scale = config["cmd_scale"]
    num_actions = config["sim_dof"]
    num_obs = config["num_manip_obs"]

    obs = np.zeros(num_obs, dtype=np.float32)
    manip_cmd = np.array(config['manip_cmd'])
    
    if noise is None:
        noise = create_noise_vector(config)
    
    obs[:3] = omega + noise['ang_vel']
    obs[3:6] = projected_gravity + noise['projected_gravity']
    obs[6:13] = box_pose + noise['box_pose']
    obs[13:20] = manip_cmd + noise['manip_cmd']
    obs[20 : 20 + num_actions] = qj + noise['dof_pos']
    obs[20 + num_actions : 20 + 2 * num_actions] = dqj + noise['dof_vel']
    obs[20 + 2 * num_actions : 20 + 3 * num_actions] = action + noise['manip_action']

    return obs


def create_noise_vector(config, add_noise=True):
    """
    Create noise vectors for observation components based on config noise scales.
    
    Returns:
        dict: Dictionary with noise vectors for each observation component
    """
    noise = {}
    if config['add_obs_noise'] and add_noise:
        num_actions = config["sim_dof"]
        
        # Angular velocity noise (3 components) - uniform noise in [-scale, scale]
        noise['ang_vel'] = np.random.uniform(
            -config['ang_vel_noise_scale'], config['ang_vel_noise_scale'], size=3
        ).astype(np.float32)
        
        # Projected gravity noise (3 components) - uniform noise in [-scale, scale]
        noise['projected_gravity'] = np.random.uniform(
            -config['projected_gravity_noise_scale'], config['projected_gravity_noise_scale'], size=3
        ).astype(np.float32)
        
        # Box pose noise - no noise for box pose
        noise['box_pose'] = np.zeros(7, dtype=np.float32)
        
        # Command noise - no noise for commands
        noise['cmd'] = np.zeros(4, dtype=np.float32)
        noise['manip_cmd'] = np.zeros(7, dtype=np.float32)
        
        # Joint position noise - uniform noise in [-scale, scale]
        noise['dof_pos'] = np.random.uniform(
            -config['dof_pos_noise_scale'], config['dof_pos_noise_scale'], size=num_actions
        ).astype(np.float32)
        
        # Joint velocity noise - uniform noise in [-scale, scale]
        noise['dof_vel'] = np.random.uniform(
            -config['dof_vel_noise_scale'], config['dof_vel_noise_scale'], size=num_actions
        ).astype(np.float32)
        
        # Action noise (typically not added, but included for completeness)
        noise['action'] = np.zeros(num_actions, dtype=np.float32)
        noise['manip_action'] = np.zeros(config['num_manip_actions'], dtype=np.float32)
        
        # PD control gains noise - multiplicative scaling factors
        num_joints = len(config["kps"])
        noise['kp'] = np.random.uniform(
            config['kp_noise_scale'][0], config['kp_noise_scale'][1], size=num_joints
        ).astype(np.float32)
        noise['kd'] = np.random.uniform(
            config['kd_noise_scale'][0], config['kd_noise_scale'][1], size=num_joints
        ).astype(np.float32)
    else:
        # Return zero noise if noise is disabled
        num_actions = config["sim_dof"]
        noise['ang_vel'] = np.zeros(3, dtype=np.float32)
        noise['projected_gravity'] = np.zeros(3, dtype=np.float32)
        noise['box_pose'] = np.zeros(7, dtype=np.float32)
        noise['cmd'] = np.zeros(4, dtype=np.float32)
        noise['manip_cmd'] = np.zeros(7, dtype=np.float32)
        noise['dof_pos'] = np.zeros(num_actions, dtype=np.float32)
        noise['dof_vel'] = np.zeros(num_actions, dtype=np.float32)
        noise['action'] = np.zeros(num_actions, dtype=np.float32)
        noise['manip_action'] = np.zeros(config['num_manip_actions'], dtype=np.float32)
        # PD control gains noise - no noise (scaling factor = 1.0)
        num_joints = len(config["kps"])
        noise['kp'] = np.ones(num_joints, dtype=np.float32)
        noise['kd'] = np.ones(num_joints, dtype=np.float32)
    return noise

def get_joint_dof_mapping(model):
    """
    Extract a mapping from joint names to their corresponding DoF indices in qpos/qvel.

    Args:
        model: A mujoco.MjModel instance.

    Returns:
        dict: Mapping from joint names to list of DoF indices.
    """
    joint_to_dof = {}
    for joint_id in range(model.njnt):
        name = model.names[model.name_jntadr[joint_id]:].split(b'\x00', 1)[0]
        dof_start = model.jnt_dofadr[joint_id]
        if joint_id < model.njnt - 1:
            dof_end = model.jnt_dofadr[joint_id + 1]
        else:
            dof_end = model.nv  # last joint might reach the end of qvel
        joint_to_dof[name] = list(range(dof_start, dof_end))
    return joint_to_dof


def quat_to_rot_matrix(quat):
    """Convert quaternion to rotation matrix"""
    w, x, y, z = quat
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
        [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]
    ])

def quat_inverse(quat):
    """Inverse of quaternion"""
    w, x, y, z = quat
    return np.array([w, -x, -y, -z])


def quat_multiply(q1, q2):
    """Multiply two quaternions"""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ])


def get_object_pose_relative_to_robot(m, d, object_name="box", robot_base="pelvis"):
    """Get object pose relative to robot base"""
    try:
        # Get robot base pose
        robot_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, robot_base)
        robot_pos = d.xpos[robot_body_id]
        robot_quat = d.xquat[robot_body_id]
        
        # Get object pose
        obj_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, object_name)
        obj_pos = d.xpos[obj_body_id]
        obj_quat = d.xquat[obj_body_id]
        
        # Transform to robot frame
        relative_pos = obj_pos - robot_pos
        
        # Convert quaternion to rotation matrix and rotate position
        # robot_rot = quat_to_rot_matrix(robot_quat)
        robot_rot = d.xmat[robot_body_id].reshape(3, 3)
        relative_pos_rotated = robot_rot.T @ relative_pos
        
        # Relative quaternion
        relative_quat = quat_multiply(quat_inverse(robot_quat), obj_quat)
        
        # Return as pose [x, y, z, w, x, y, z]
        pose = np.concatenate([relative_pos_rotated, relative_quat])
        
        return pose
    except:
        return None


def check_box_hand_contact(m, d, box_geom_id, hand_body_names):
    """
    Check per-hand contact state between the box and each hand body.
    
    Args:
        m: MuJoCo model
        d: MuJoCo data
        box_geom_id: ID of the box geom
        hand_body_names: List of hand body names to check (e.g., ["left_hand", "right_hand"])
    
    Returns:
        dict: Mapping {hand_body_name: bool} indicating contact with the box.
    """
    # Map each geom belonging to any hand body to that body's name
    geom_to_hand = {}
    for hand_body_name in hand_body_names:
        try:
            hand_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, hand_body_name)
            for geom_id in range(m.ngeom):
                if m.geom_bodyid[geom_id] == hand_body_id:
                    geom_to_hand[geom_id] = hand_body_name
        except Exception:
            print(f"body not found = {hand_body_name}")
            continue

    # Initialize all hands as not in contact
    contact_states = {name: False for name in hand_body_names}

    # Check all contacts for interactions between box and any hand geom
    for i in range(d.ncon):
        contact = d.contact[i]
        geom1_id = contact.geom1
        geom2_id = contact.geom2

        # Box as geom1, hand geom as geom2
        if geom1_id == box_geom_id and geom2_id in geom_to_hand:
            hand_name = geom_to_hand[geom2_id]
            contact_states[hand_name] = True

        # Box as geom2, hand geom as geom1
        elif geom2_id == box_geom_id and geom1_id in geom_to_hand:
            hand_name = geom_to_hand[geom1_id]
            contact_states[hand_name] = True

    return contact_states


if __name__ == "__main__":
    # get config file name and seed from command line
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str, help="config file name in the config folder")
    parser.add_argument("--save_video", action="store_true", help="Save simulation video to file")
    parser.add_argument("--video_filename", type=str, default="mujoco_simulation.mp4", help="Output video filename")
    parser.add_argument("--video_fps", type=int, default=200, help="Video frames per second")
    parser.add_argument("--run_id", type=int, default=None, help="Run ID to include in video filename")
    parser.add_argument("--seed", type=int, default=1, help="Random seed for numpy/python/torch")
    args = parser.parse_args()

    # Set global seed from CLI and seed all RNGs
    SEED = args.seed
    np.random.seed(SEED)
    random.seed(SEED)
    torch.manual_seed(SEED)

    # Load config
    config_path = f"configs/{args.config}"
    with open(config_path, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
        policy_path = config["policy_path"]
        manip_policy_path = config['manip_policy_path']
        estimator_path = config["estimator_path"]
        xml_path = config["manip_xml"]

        simulation_duration = config["simulation_duration"]
        simulation_dt = config["simulation_dt"]
        control_decimation = config["control_decimation"]

        kps = np.array(config["kps"], dtype=np.float32)
        kds = np.array(config["kds"], dtype=np.float32)

        default_angles = np.array(config["default_angles"], dtype=np.float32)

        ang_vel_scale = config["ang_vel_scale"]
        dof_pos_scale = config["dof_pos_scale"]
        dof_vel_scale = config["dof_vel_scale"]
        action_scale = config["action_scale"]
        cmd_scale = np.array(config["cmd_scale"], dtype=np.float32)

        num_actions = config["num_actions"]
        num_obs_loco = config["num_obs"]
        num_obs_manip = config["num_manip_obs"]
        num_actions_manip = config['num_manip_actions']
        cmd = np.array(config["cmd_init"], dtype=np.float32)
        
        sim_dof = config["sim_dof"]
        real_dof = config["real_dof"]
        sim_to_real_idx = config["sim_to_real_idx"]
        real_to_sim_idx = config["real_to_sim_idx"]

    # Define context variables
    obs_sim = np.zeros(num_obs_loco, dtype=np.float32)
    action_sim = np.zeros(sim_dof, dtype=np.float32)
    action_sim_manip = np.zeros(num_actions_manip, dtype=np.float32)
    target_dof_pos = default_angles.copy()
    sim_controlled_joints = [2, 5, 8, 11, 12, 15, 16, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28]
    counter = 0
    delta_actions = np.zeros(sim_dof, dtype=np.float32)
    
    # Load robot model
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    m.opt.timestep = simulation_dt
    model = pin.buildModelFromUrdf(
            "g1_29dof_rev_1_0_foot_reduced_with_rubber_hand.urdf")
    data = model.createData()
    renderer = mujoco.Renderer(m, height=480, width=640)
    
    # Extract box mass and dimensions from the model
    box_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "box")
    box_mass = m.body_mass[box_body_id]
    # Robot root (pelvis) body id for termination checks
    pelvis_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    
    # Extract box dimensions from the geom
    box_geom_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "box_geom")
    if box_geom_id >= 0:
        # MuJoCo stores size as half-extents, so multiply by 2 to get full dimensions
        box_size = m.geom_size[box_geom_id] * 2  # Convert half-extents to full dimensions
        box_length = box_size[0]  # x dimension
        box_width = box_size[1]   # y dimension
        box_height = box_size[2] # z dimension
        box_friction = m.geom_friction[box_geom_id].copy()
        # Convert to cm for filename (multiply by 100)
        box_length_cm = int(box_length * 100)
        box_width_cm = int(box_width * 100)
        box_height_cm = int(box_height * 100)
    else:
        # Default values if geom not found
        box_length_cm = 20
        box_width_cm = 20
        box_height_cm = 20
        box_friction = np.array([1.0, 0.005, 0.0001])
        print("Warning: box_geom not found, using default dimensions")

    # Debug: print friction values that MuJoCo actually loaded
    if box_geom_id >= 0:
        print("DEBUG: box_geom friction =", m.geom_friction[box_geom_id])
    try:
        table_geom_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
        if table_geom_id >= 0:
            print("DEBUG: table_top friction =", m.geom_friction[table_geom_id])
    except Exception as e:
        print("DEBUG: could not query table_top friction:", e)
    
    print(f"Box mass: {box_mass} kg")
    print(f"Box dimensions: {box_length_cm}x{box_width_cm}x{box_height_cm} cm")
    
    if config['get_image']:
        import dt_apriltags
        detector = dt_apriltags.Detector(config['apriltag_type'])
        camera_params = [config['fx'], config['fy'], config['cx'], config['cy']]
        tag_size = config['tag_size']  # m, Fix to real value
        cam_name = "d435"
        cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    
    # Get joint DOF mapping for debugging
    joint_dof_mapping = get_joint_dof_mapping(m)
    for joint_name, dof_indices in joint_dof_mapping.items():
        print(f"{joint_name}: DoF indices → {dof_indices}")

    for i in range(m.njnt):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i)
        axis = m.jnt_axis[i]  # Shape: (3,)
        joint_type = m.jnt_type[i]
        print(f"Joint {i} ({name}): type={joint_type}, axis={axis}")

    # Load policies
    policy = torch.jit.load(policy_path)
    manip_policy = torch.jit.load(manip_policy_path)
    estimator_policy = torch.jit.load(estimator_path)
    # Initialize data structures
    img_lst = []
    april_pose = []
    est_pose_lst = []
    frames = []
    obs_log_loco = []
    obs_log_loco_clean = []
    obs_log_manip = []
    obs_log_manip_clean = []
    manip_count_log = []
    box_pose_gt_log = []
    box_pose_est_log = []
    hand_pose_log = []
    contact_log = {}
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    box_pose_relative_lst = []
    box_pose_relative = np.zeros(7)
    prev_error = torch.zeros(1, 3, device='cpu')
    d_error = torch.zeros(1, 3, device='cpu')
    manip_count = 0
    action_delay_buffer = np.zeros((config['delay_range'][1] + 1, num_actions))
    action_manip_delay_buffer = np.zeros((config['delay_range'][1] + 1, num_actions_manip))
    cmd_from_manip = np.zeros(4)
    total_count = 0
    carry_count=0
    success=0
    obj_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "box")
    hand_body_name = config.get("hand_body_name", "right_hand")
    use_manip = False
    random_number = random.randint(300, 360)
    first_contact_made = False
    turning_direction = 1
    try:
        hand_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, hand_body_name)
    except mujoco.FatalError:
        print(f"Warning: hand body '{hand_body_name}' not found; disabling hand pose logging.")
        hand_body_id = None
    
    # Get hand body names for contact detection (try both left and right)
    hand_body_names = []
    for hand_name in ["left_hand", "right_hand", "left_wrist_yaw_link", "right_wrist_yaw_link"]:
        try:
            test_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, hand_name)
            hand_body_names.append(hand_name)
            contact_log[hand_name]=[]
        except:
            continue
    if not hand_body_names:
        print("Warning: No hand bodies found for contact detection")
    
    # Initialize noise vector (will be updated on control steps)
    noise = create_noise_vector(config)
    noise_zero = create_noise_vector(config, add_noise=False)
    with mujoco.viewer.launch_passive(m, d) as viewer:
        # Set up viewer camera
        viewer.cam.azimuth = -120     # degrees around z
        viewer.cam.elevation = -25    # degrees above xy
        viewer.cam.distance = 3.0     # camera distance
        viewer.cam.lookat[:] = [0.3, 0.0, 0.9]
        
        start = time.time()
        if config['get_image']:
            renderer.update_scene(d, camera=cam_id)
            rgb = renderer.render()
        kps_noisy = kps * noise['kp']
        kds_noisy = kds * noise['kd']
        
        # Main simulation loop
        while viewer.is_running() and time.time() - start < simulation_duration:
            step_start = time.time()

            counter += 1
            if counter % control_decimation == 0:
                # Read state from the simulation
                qj = d.qpos[7:7+29]
                dqj = d.qvel[6:6+29]
                quat = d.qpos[3:7]
                omega = d.qvel[3:6]
                box_pose_relative_old = get_object_pose_relative_to_robot(m, d, "box", "pelvis")
                obj_pos = d.xpos[obj_body_id]
                t_now = time.time() - start
                if hand_body_id is not None:
                    hand_pose = get_object_pose_relative_to_robot(m, d, hand_body_name, "pelvis")
                    if hand_pose is not None:
                        hand_pose_log.append(
                            np.concatenate([[t_now], hand_pose.copy()])
                        )
                # log ground-truth box pose in robot base frame
                if box_pose_relative_old is not None:
                    box_pose_gt_log.append(
                        np.concatenate([[t_now], box_pose_relative_old.copy()])
                    )
                
                if not config['get_image']:
                    box_pose_relative = box_pose_relative_old.copy()
                
                # Scale observations
                qj = (qj - default_angles) * dof_pos_scale
                dqj = dqj * dof_vel_scale
                projected_gravity = get_projected_gravity(quat)
                omega = omega * ang_vel_scale

                # Convert to simulation joint space
                qj_sim = real_to_sim_joint_values(qj, real_to_sim_idx, sim_dof)
                dqj_sim = real_to_sim_joint_values(dqj, real_to_sim_idx, sim_dof)
                
                # Create noise vector for this control step
                noise = create_noise_vector(config)
                if contact_states.get('right_wrist_yaw_link', False) or contact_states.get('left_wrist_yaw_link', False):
                    first_contact_made=True
                # Process camera image if enabled
                if config['get_image']:
                    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                    gray = cv2.rotate(gray, cv2.ROTATE_90_COUNTERCLOCKWISE)
                    result = detector.detect(gray, estimate_tag_pose=True, camera_params=camera_params, tag_size=tag_size)

                    if counter%20==0 and config['log_images']:
                        img_lst.append(rgb)
                        cv2.imwrite('gray_img.png', gray, params=None)
                    
                    if config['add_occlusions']:
                        if first_contact_made and manip_count<200:
                            result = []
                    # else:
                    print(f"result_len={len(result)}")

                    if len(result) > 0:
                        # Transform from AprilTag frame to root frame
                        # if manip_count>100 and manip_count<350:
                        #     T_tag_in_root_fk = april_tag_to_root_fk(previous_pose_t, previous_pose_R, model, data, qj.copy())
                        # else:
                        T_tag_in_root_fk = april_tag_to_root_fk(result[0].pose_t, result[0].pose_R, model, data, qj.copy())
                        previous_pose_t = result[0].pose_t.copy()
                        previous_pose_R = result[0].pose_R.copy()
                        pose_t = result[0].pose_t.copy()
                        pose_R = result[0].pose_R.copy()

                        # Log AprilTag pose (camera → tag) for debugging / analysis
                        tag_quat = R.from_matrix(pose_R).as_quat()
                        april_pose.append(
                            np.concatenate([[t_now], pose_t.reshape(-1), tag_quat.reshape(-1)])
                        )

                        print("Detection: ", counter)
                        box_pose_relative[:3] = T_tag_in_root_fk[:3, 3] - np.array([0., 0., 0.1])
                        box_pose_relative[3:] = quat_order(R.from_matrix(T_tag_in_root_fk[:3, :3]).as_quat())
                        

                # Compute manipulation observation
                obs_sim_manip = compute_observation_mg_manip(config, omega, projected_gravity, cmd, qj_sim, dqj_sim, action_sim_manip, box_pose_relative, noise)
                obs_sim_manip_clean = compute_observation_mg_manip(config, omega, projected_gravity, cmd, qj_sim, dqj_sim, action_sim_manip, box_pose_relative, noise_zero)
                obs_log_manip.append(np.concatenate([[t_now], obs_sim_manip.copy()]))
                obs_log_manip_clean.append(np.concatenate([[t_now], obs_sim_manip_clean.copy()]))
                # log manipulation step counter aligned with time
                manip_count_log.append([t_now, manip_count])

                obs_manip_tensor = torch.from_numpy(obs_sim_manip).unsqueeze(0)
                
                # Use estimator if enabled
                if config['use_estimator']:
                    with torch.inference_mode():
                        est_pose = estimator_policy(obs_manip_tensor)
                        # log estimated box pose (estimator output)
                        est_pose_np = est_pose.detach().cpu().numpy().squeeze()
                        box_pose_est_log.append(
                            np.concatenate([[t_now], est_pose_np.copy()])
                        )
                        obs_manip_tensor[:, 6:13] = est_pose.detach().cpu()
                        print(est_pose_np)

                # Get manipulation policy action
                action_sim_manip = manip_policy(obs_manip_tensor).detach().numpy().squeeze()
                
                # Update manipulation action delay buffer
                action_manip_delay_buffer[1:] = action_manip_delay_buffer[:-1].copy()
                action_manip_delay_buffer[0] = action_sim_manip.copy()
                
                # Compute navigation actions
                # box_pose_relative: np.array([x_b, y_b, z_b, qw, qx, qy, qz]) in robot base frame
                pose_error_b = torch.from_numpy(box_pose_relative_old).to(dtype=torch.float32, device=obs_manip_tensor.device).unsqueeze(0)
                actions_nav, prev_error, d_error, reach_mask = nav_pd_controller(
                    pose_error_b, prev_error, d_error, simulation_dt
                )
                
                # Check if close enough to box for manipulation
                yaw_error = torch.atan2(pose_error_b[:, 1], pose_error_b[:, 0])
                x_y_error = (box_pose_relative_old[0]**2 + box_pose_relative_old[1]**2)**0.5
                # if x_y_error < config['box_dist_threshold'] and yaw_error>0: #this works when box is behind the robot
                if box_pose_relative_old[0] < config['box_dist_threshold']:
                    use_manip=True

                if use_manip:
                    manip_count += 1
                    # cmd_from_manip[:3] = 0.0
                    
                    if manip_count > 0:
                        cmd_from_manip = np.clip(action_sim_manip[:4], config['low_policy_range_l'], config['low_policy_range_h'])
                        # cmd_from_manip[:3] = 0.0
                        total_count+=1
                        print(f"box_z={obj_pos[2]}")
                        print(f"{total_count=}")
                        
                        if obj_pos[2]>0.75:
                    
                            carry_count+=1
                        print(f"{carry_count=}")
                        print(f"{manip_count=}")    
                        # Apply manipulation actions with optional delay
                        if config['action_delay']:
                            time_lags = torch.randint(
                                low=config['manip_delay_range'][0],
                                high=config['manip_delay_range'][1] + 1,
                                size=(1,),
                                dtype=torch.int,
                            )
                            delay_idx = time_lags.item()
                            delta_actions[sim_controlled_joints] = action_manip_delay_buffer[delay_idx][4:] * action_scale
                            print(f"Manip delay: {delay_idx}")
                        else:
                            delta_actions[sim_controlled_joints] = action_sim_manip[4:] * action_scale
                else:
                    # Use navigation actions when far from box
                    cmd_from_manip = np.clip(actions_nav.squeeze(0).numpy(), config['low_policy_range_l'], config['low_policy_range_h'])
                    # cmd_from_manip[:3] = np.array([0.5, 0., 0])
                if manip_count>200 and manip_count<350:
                    cmd_from_manip[0] = -0.5*turning_direction
                    cmd_from_manip[1] = 0.
                    cmd_from_manip[2] = -0.5*turning_direction
                    print('backing') 
                if manip_count> 350:
                    cmd_from_manip[:3] = np.array([0.5, 0., -0.5])
                # Compute locomotion observation
                obs_sim = compute_observation_mg(config, omega, projected_gravity, cmd_from_manip, qj_sim, dqj_sim, action_sim, noise)
                obs_sim_clean = compute_observation_mg(config, omega, projected_gravity, cmd_from_manip, qj_sim, dqj_sim, action_sim, noise_zero)
                obs_log_loco.append(np.concatenate([[time.time() - start], obs_sim.copy()]))
                obs_log_loco_clean.append(np.concatenate([[time.time() - start], obs_sim_clean.copy()]))
                obs_tensor = torch.from_numpy(obs_sim).unsqueeze(0)

                # Locomotion policy inference
                action_sim = policy(obs_tensor).detach().numpy().squeeze()
                
                # Update locomotion action delay buffer
                action_delay_buffer[1:] = action_delay_buffer[:-1].copy()
                action_delay_buffer[0] = action_sim.copy()

                # Apply locomotion actions with optional delay
                if config['action_delay']:
                    time_lags = torch.randint(
                        low=config['delay_range'][0],
                        high=config['delay_range'][1] + 1,
                        size=(1,),
                        dtype=torch.int,
                    )
                    delay_idx = time_lags.item()
                    action = sim_to_real_joint_values(action_delay_buffer[delay_idx], sim_to_real_idx, real_dof)
                    print(f"Locomotion delay: {delay_idx}")
                else:
                    action = sim_to_real_joint_values(action_sim, sim_to_real_idx, real_dof)
                
                # Convert actions to target joint positions
                delta_actions_real = sim_to_real_joint_values(delta_actions, sim_to_real_idx, real_dof)
                target_dof_pos = action * action_scale + default_angles
                target_dof_pos += delta_actions_real
            
            # Apply PD control with noisy gains
            
            tau = pd_control(target_dof_pos, d.qpos[7:7+29], kps_noisy, np.zeros_like(kds_noisy), d.qvel[6:6+29], kds_noisy)
            d.ctrl[:] = tau
            
            # Step simulation
            mujoco.mj_step(m, d)
            
            # early termination if box drops too low
            
            
            # Check for contact between box and hands (after simulation step)
            if box_geom_id >= 0 and hand_body_names:
                t_contact = time.time() - start
                contact_states = check_box_hand_contact(m, d, box_geom_id, hand_body_names)
                # Log a dense time-series for every hand body (0 when not in contact)
                for hand_name in hand_body_names:
                    contact_log[hand_name].append([t_contact, float(contact_states.get(hand_name, False))])

            
            renderer.update_scene(d, camera=viewer.cam)
            pixels = renderer.render()
            
            if args.save_video:
                frames.append(pixels)
            
            if config['get_image']:
                renderer.update_scene(d, camera=cam_id)
                rgb = renderer.render()
            
            viewer.sync()
            # Early termination if box or robot root drops too low
            # if d.xpos[obj_body_id][2] < 0.3 or d.xpos[pelvis_body_id][2] < 0.3:
            #     print(
            #         f"Terminating simulation early: "
            #         f"box_z={d.xpos[obj_body_id][2]:.3f}, pelvis_z={d.xpos[pelvis_body_id][2]:.3f} < 0.3 m"
            #     )
            #     success = 0
            #     break
        # Save outputs
        if obj_pos[2]>0.75:
            success=1
        
        # Print final statistics in a parseable format
        print(f"RUN_STATS: success={success}, total_count={total_count}, carry_count={carry_count}")
        
        # Save all logs to a single file
        log_data = {}
        if obs_log_manip:
            log_data['manip_obs'] = np.array(obs_log_manip)
        if obs_log_manip_clean:
            log_data['manip_obs_clean'] = np.array(obs_log_manip_clean)
        if manip_count_log:
            log_data['manip_count'] = np.array(manip_count_log)
        if box_pose_gt_log:
            log_data['box_pose_gt'] = np.array(box_pose_gt_log)
        if box_pose_est_log:
            log_data['box_pose_est'] = np.array(box_pose_est_log)
        if obs_log_loco:
            log_data['loco_obs'] = np.array(obs_log_loco)
        if obs_log_loco_clean:
            log_data['loco_obs_clean'] = np.array(obs_log_loco_clean)
        if hand_pose_log:
            log_data['hand_pose'] = np.array(hand_pose_log)
        if contact_log:
            log_data['box_hand_contact'] = np.array(contact_log)
        if april_pose:
            log_data['april_tag_pose'] = np.array(april_pose)
        if config['log_images'] and img_lst:
            log_data['rgb_images'] = np.array(img_lst)
        
        # Add metadata as separate arrays
        log_data['metadata_timestamp'] = np.array([timestamp_str], dtype=object)
        log_data['metadata_success'] = np.array([success])
        log_data['metadata_total_count'] = np.array([total_count])
        log_data['metadata_carry_count'] = np.array([carry_count])
        log_data['metadata_box_mass'] = np.array([float(box_mass)])
        log_data['metadata_box_dimensions_cm'] = np.array([box_length_cm, box_width_cm, box_height_cm])
        log_data['metadata_simulation_duration'] = np.array([simulation_duration])
        log_data['metadata_simulation_dt'] = np.array([simulation_dt])
        log_data['metadata_control_decimation'] = np.array([control_decimation])
        
        if log_data:
            # Choose a base directory for logs.
            # If a video filename was provided, assume its parent-of-parent
            # is the experiment results directory and store logs there.
            base_log_dir = Path(".")
            try:
                if hasattr(args, "video_filename") and args.video_filename:
                    vf_path = Path(args.video_filename)
                    # e.g., <results_dir>/videos/experiment.mp4 -> <results_dir>
                    base_log_dir = vf_path.parent.parent if vf_path.parent != Path(".") else Path(".")
            except Exception:
                base_log_dir = Path(".")

            base_log_dir.mkdir(parents=True, exist_ok=True)

            dim_str = f"{box_length_cm}x{box_width_cm}x{box_height_cm}cm"
            mass_str = f"{box_mass:.2f}kg"
            friction_str = "_".join(f"{val:.4f}" for val in box_friction)
            log_filename = base_log_dir / (
                f"sim_data_seed{SEED}_{mass_str}_{dim_str}_fric{friction_str}_{timestamp_str}.npz"
            )

            np.savez_compressed(str(log_filename), **log_data)
            print(f"All simulation logs saved to {log_filename}")
            data_keys = [k for k in log_data.keys() if not k.startswith('metadata_')]
            print(f"  Contains: {data_keys}")
            print(f"  Metadata: timestamp={timestamp_str}, success={success}, box_mass={box_mass}kg")
        
        if args.save_video:
            # Save video with run metadata encoded in the filename,
            # separated into success/failure subfolders.
            status_str = "success" if success == 1 else "failure"
            base_path = Path(args.video_filename)
            base_dir = base_path.parent if str(base_path.parent) not in ("", ".") else Path(".")
            base = base_path.stem
            suffix = base_path.suffix

            # Build output directory: <base_dir>/<success|failure>
            status_dir = base_dir / status_str
            status_dir.mkdir(parents=True, exist_ok=True)

            dim_str = f"{box_length_cm}x{box_width_cm}x{box_height_cm}cm"
            mass_str = f"{box_mass:.2f}kg"
            friction_str = "_".join(f"{val:.4f}" for val in box_friction)
            output_path = status_dir / (
                f"{base}_seed{SEED}_{mass_str}_{dim_str}_fric{friction_str}_{timestamp_str}{suffix}"
            )
            fps = args.video_fps
            import imageio
            imageio.mimsave(str(output_path), frames, fps=fps)
            print(
                f"Video saved to {output_path} "
                f"(success={success}, seed={SEED}, mass={box_mass:.2f}, dims={dim_str}, friction={box_friction})"
            )
