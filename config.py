import numpy as np
import yaml

class Config:
    def __init__(self, file_path) -> None:
        with open(file_path, "r") as f:
            config = yaml.load(f, Loader=yaml.FullLoader)

            self.control_dt = config["control_dt"]
            self.control_decimation = config["control_decimation"]
            self.simulation_dt = config["simulation_dt"]
            self.simulation_duration = config ["simulation_duration"] 
            self.msg_type = config["msg_type"]
            self.imu_type = config["imu_type"]

            self.weak_motor = []
            if "weak_motor" in config:
                self.weak_motor = config["weak_motor"]

            self.lowcmd_topic = config["lowcmd_topic"]
            self.lowstate_topic = config["lowstate_topic"]

            self.policy_path = config["policy_path"]
            self.standing_policy_path = config["policy_path"]
            self.manip_policy_path = config["manip_policy_path"]
            self.estimator_path = config["estimator_path"]

            self.leg_joint2motor_idx = config["leg_joint2motor_idx"]
            self.leg_joint2motor_name = config["leg_joint2motor_name"]
            self.kps = config["kps"]
            self.kds = config["kds"]
            self.default_angles = np.array(config["default_angles"], dtype=np.float32)
            self.leg_joint_lower_limits = np.array(config["leg_joint_lower_limits"], dtype=np.float32)*0.9
            self.leg_joint_upper_limits = np.array(config["leg_joint_upper_limits"], dtype=np.float32)*0.9

            self.arm_waist_joint2motor_idx = config["arm_waist_joint2motor_idx"]
            self.arm_waist_joint2motor_name = config["arm_waist_joint2motor_name"]
            self.arm_waist_kps = config["arm_waist_kps"]
            self.arm_waist_kds = config["arm_waist_kds"]
            self.arm_waist_target = np.array(config["arm_waist_target"], dtype=np.float32)
            self.arm_waist_lower_limits = np.array(config["arm_waist_lower_limits"], dtype=np.float32)*0.9
            self.arm_waist_upper_limits = np.array(config["arm_waist_upper_limits"], dtype=np.float32)*0.9

            self.ang_vel_scale = config["ang_vel_scale"]
            self.dof_pos_scale = config["dof_pos_scale"]
            self.dof_vel_scale = config["dof_vel_scale"]
            self.action_scale = config["action_scale"]
            self.cmd_scale = np.array(config["cmd_scale"], dtype=np.float32)
            self.max_cmd = np.array(config["max_cmd"], dtype=np.float32)

            self.num_actions = config["num_actions"]
            self.num_obs = config["num_obs"]

            self.num_manip_actions = config["num_manip_actions"]
            self.num_manip_obs = config["num_manip_obs"]
            self.low_policy_range = config["low_policy_range"]

            self.max_steps = config["max_steps"]
            self.max_torque = np.array(config["max_torque"], dtype=np.float32)*0.9

            self.real2sim_idx = config["real2sim_idx"]
            self.sim2real_idx = config["sim2real_idx"]

            self.get_image = config["get_image"]
            self.apriltag_type = config["apriltag_type"]
            self.cx = config["cx"]
            self.cy = config["cy"]
            self.fx = config["fx"]
            self.fy = config["fy"]
            self.tag_size = config["tag_size"]

            self.get_pos = config["get_pos"]
            self.xml_path = config["xml_path"]
            self.sim_dof = config['sim_dof']
            self.real_dof = config['real_dof']
            self.cmd=config['cmd_init']
