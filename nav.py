import torch

def nav_pd_controller(pose_error_b: torch.Tensor,
                      prev_error: torch.Tensor,
                      d_error: torch.Tensor,
                      dt: float,
                      *,
                      kp_pos: float = 0.3,
                      kd_pos: float = 0.2,
                      kp_yaw: float = 0.7,
                      kd_yaw: float = 0.1,
                      gait_cmd: float = 0.80,
                      stop_dist: float = 0.55,
                      stop_lat: float = 0.20,
                      stop_yaw: float = 10.0 * torch.pi / 180.0,
                      max_vx: float = 0.8,
                      max_vy: float = 0.6,
                      max_wz: float = 1.0):
    """
    Inputs:
      - pose_error_b: [B, 3] (x, y, z) of object relative to robot base (robot frame)
      - prev_error:   [B, 3] stores previous (x, y, yaw) error
      - d_error:      [B, 3] derivative buffer for (x, y, yaw)
      - dt:           scalar timestep
    Returns:
      - actions:    [B, A] velocity command vector (vx, vy, wz, gait, ...)
      - prev_error: updated buffer
      - d_error:    updated buffer
      - reach_mask: [B] bool, True when ready to switch to manipulation
    """

    B = pose_error_b.shape[0]
    device = pose_error_b.device
    actions = torch.zeros(B, 4, device=device, dtype=pose_error_b.dtype)

    # Yaw error from bearing to target in base frame
    yaw_error = torch.atan2(pose_error_b[:, 1], pose_error_b[:, 0])
    # yaw_error = -torch.atan2(2 * (pose_error_b[:,-1] * pose_error_b[:,-2] + pose_error_b[:,-4] * pose_error_b[:,-3]), 1 - 2 * (pose_error_b[:,-3]**2 + pose_error_b[:,-2]**2))
    # print (f"{yaw_error=}")
    # yaw_error = calculate_yaw_without_atan2(pose_error_b)
    # yaw_error = torch.atan2(torch.sin(yaw_error), torch.cos(yaw_error))
    # Derivatives (simple finite difference; safe for dt>0)
    if dt > 0:
        d_error[:, :2] = (pose_error_b[:, :2] - prev_error[:, :2]) / dt
        d_error[:, 2] = (yaw_error - prev_error[:, 2]) / dt
    else:
        d_error[:, :2] = 0.0
        d_error[:, 2] = 0.0

    # PD control
    actions[:, 0] = kp_pos * pose_error_b[:, 0] - kd_pos * d_error[:, 0]      # vx
    actions[:, 1] = kp_pos * pose_error_b[:, 1] - kd_pos * d_error[:, 1]      # vy
    actions[:, 2] = kp_yaw * yaw_error - kd_yaw * d_error[:, 2]  # wz

    # Clamp velocities
    actions[:, 0] = actions[:, 0].clamp(min=-max_vx, max=max_vx)
    actions[:, 1] = actions[:, 1].clamp(min=-max_vy, max=max_vy)
    actions[:, 2] = actions[:, 2].clamp(min=-max_wz, max=max_wz)

    # Gait command
    actions[:, 3] = gait_cmd

    # Stop criteria and reach mask (gate switching to manipulation)
    reach_mask = (pose_error_b[:, 0] < stop_dist) 
        # (pose_error_b[:, 1].abs() < stop_lat) &
        # (yaw_error.abs() < stop_yaw)
    

    # Zero velocity when within forward threshold (original behavior)
    # actions[pose_error_b[:, 0] < stop_dist, :3] = 0.0

    # Update previous error buffer for next step
    prev_error[:, :2] = pose_error_b[:, :2]
    prev_error[:, 2] = yaw_error

    return actions, prev_error, d_error, reach_mask

def calculate_yaw_without_atan2(pose_error_b):
    """
    Calculate yaw error using vector operations without atan2.
    Returns angle in radians.
    """
    x = pose_error_b[:, 0]
    y = -pose_error_b[:, 1]  # Flip y component
    
    # Normalize to unit vector (with flipped y)
    xy_flipped = torch.stack([x, y], dim=1)
    xy_norm = torch.norm(xy_flipped, dim=1, keepdim=True)
    xy_unit = xy_flipped / (xy_norm + 1e-8)
    
    # Forward direction in robot frame
    forward = torch.tensor([[1.0, 0.0]], device=pose_error_b.device)
    
    # Dot product: cos(angle)
    cos_angle = torch.sum(forward * xy_unit, dim=1)
    
    # Cross product (z-component): sin(angle)
    sin_angle = xy_unit[:, 1]
    
    # Calculate angle using arccos, adjust sign based on sin
    angle = torch.acos(torch.clamp(cos_angle, -1.0, 1.0))
    yaw_error = torch.where(sin_angle >= 0, angle, -angle)
    
    return yaw_error