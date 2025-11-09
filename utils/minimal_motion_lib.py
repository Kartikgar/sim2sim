import glob
import os.path as osp
import numpy as np
import joblib

class MinimalMotionLib:
    def __init__(self, motion_file, device="cpu"):
        self.load_data(motion_file)
        self.fps = 50
        self.dt = 1.0 / self.fps
        self.device = device

    def load_data(self, motion_file):
        data_list = joblib.load(motion_file)
        self.motion_data_list = np.array(list(data_list.values()))
        self.motion_data_keys = np.array(list(data_list.keys()))

        self.num_motions = len(self.motion_data_list)
        print(f"Loaded {self.num_motions} motions")

    def get_dof_pos(self, motion_id, time_sec):
        motion_data = self.motion_data_list[motion_id]
        dof_data = motion_data['dof']

        num_frames = len(dof_data)
        time_frame = np.clip(int(time_sec / self.dt), a_min=0, a_max=num_frames-1)
        return dof_data[time_frame]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--motion_file", 
                        default='/home/jkim3662/Projects/FALCON/humanoidverse/data/motions/g1_29dof/v1/accad_all.pkl',
                        type=str, help="Path to the .pkl motion file")
    parser.add_argument("--device", type=str, default="cpu", help="Device to load motion on (cpu or cuda)")
    args = parser.parse_args()

    lib = MinimalMotionLib(args.motion_file, device=args.device)
    dof_pos = lib.get_dof_pos(motion_id=0, time_sec=0)
    print(f"DOF position shape: {dof_pos.shape}")
    print("DOF position at time:")
    print(dof_pos)
