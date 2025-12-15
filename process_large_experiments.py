#!/usr/bin/env python3
"""
Process NPZ files from large-scale experiments to compute:
1. Success rate as ratio of carry_count/total_count from first contact time
2. Whether box fell below 0.3m (failure indicator)
"""

import numpy as np
import pandas as pd
from pathlib import Path
import re
from collections import defaultdict


def filter_contact_by_duration(contact_times, contact_bool, min_duration=0.03):
    """
    Filter contact signal to only register state changes that persist for at least min_duration seconds.
    Uses a forward-looking approach: only register a transition if the new state persists for min_duration.
    
    Args:
        contact_times: Array of timestamps
        contact_bool: Array of contact boolean values (0 or 1)
        min_duration: Minimum duration in seconds for a contact state to be registered
    
    Returns:
        filtered_contact: Filtered contact boolean array
    """
    if len(contact_times) == 0:
        return contact_bool
    
    filtered_contact = np.zeros_like(contact_bool)
    # dt = contact_times[1] - contact_times[0] if len(contact_times) > 1 else 0.01
    dt = 0.005
    min_samples = max(1, int(min_duration / dt))
    
    # Start with the initial state
    filtered_contact[0] = contact_bool[0]
    current_state = filtered_contact[0]
    
    i = 1
    while i < len(contact_bool):
        # Check if state changes at position i
        if contact_bool[i] != current_state:
            # State change detected - check if it persists for min_duration
            if i + min_samples <= len(contact_bool):
                # Check if the new state persists for at least min_samples
                future_samples = contact_bool[i : i + min_samples]
                if np.all(future_samples == contact_bool[i]):
                    # State change persists, register it and propagate forward
                    current_state = contact_bool[i]
                    # Fill from i onwards with the new state until next change
                    j = i
                    while j < len(contact_bool) and contact_bool[j] == current_state:
                        filtered_contact[j] = current_state
                        j += 1
                    i = j
                    continue
                else:
                    # State change doesn't persist, ignore it and keep current state
                    filtered_contact[i] = current_state
                    i += 1
            else:
                # Not enough samples to verify, keep current state
                filtered_contact[i:] = current_state
                break
        else:
            # No state change, keep current state
            filtered_contact[i] = current_state
            i += 1
    
    return filtered_contact


def find_first_contact(contact_data, hand_keys=['left_wrist_yaw_link', 'right_wrist_yaw_link']):
    """
    Find the first time when either hand made contact with the box.
    
    Args:
        contact_data: dict with keys like 'left_wrist_yaw_link', 'right_wrist_yaw_link'
                     Each value is a list of [timestamp, is_in_contact] pairs
        hand_keys: list of hand keys to check
        
    Returns:
        first_contact_time: float or None if no contact was made
        first_contact_hand: which hand made first contact
    """
    first_contact_times = []
    first_contact_hands = []
    
    for hand_key in hand_keys:
        if hand_key in contact_data:
            hand_contacts = contact_data[hand_key]
            # hand_contacts might be a list of lists or numpy array
            if isinstance(hand_contacts, np.ndarray):
                hand_contacts = hand_contacts.tolist()
            
            # Find first time when contact was made (is_in_contact == 1.0)
            for entry in hand_contacts:
                # Handle both list and array formats
                if isinstance(entry, (list, np.ndarray)):
                    if len(entry) >= 2:
                        timestamp = float(entry[0])
                        is_contact = float(entry[1])
                        if is_contact == 1.0 or is_contact > 0.5:  # Contact detected
                            first_contact_times.append(timestamp)
                            first_contact_hands.append(hand_key)
                            break
    
    if first_contact_times:
        min_idx = np.argmin(first_contact_times)
        return first_contact_times[min_idx], first_contact_hands[min_idx]
    return None, None


def count_contact_episodes(hand_contacts):
    """
    Count how many separate contact episodes occurred for a single hand.

    A new episode is counted whenever the contact flag switches from 0 -> 1.
    """
    if hand_contacts is None:
        return None

    # Convert to numpy array of shape (N, 2)
    arr = np.asarray(hand_contacts, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 2:
        return None

    times = arr[:, 0]
    contact_raw = arr[:, 1]
    contact_bool = (contact_raw > 0.5).astype(float)
    contact_filt = filter_contact_by_duration(times, contact_bool)
    # import ipdb; ipdb.set_trace()
    # Count 0 -> 1 transitions in filtered contact
    episodes = 0
    prev_contact = contact_filt[0] if len(contact_filt) > 0 else 0.0
    for curr_contact in contact_filt[1:]:
        if prev_contact == 0.0 and curr_contact == 1.0:
            episodes += 1
        prev_contact = curr_contact

    return episodes

def check_box_fell_below_threshold(box_pose_gt, threshold=0.3, robot_base_height_estimate=0.8):
    """
    Check if box z position fell below threshold.
    
    Args:
        box_pose_gt: array of shape (N, 8) where each row is [timestamp, x, y, z, qw, qx, qy, qz]
                    z is relative to robot base (pelvis)
        threshold: absolute z threshold in meters (default 0.3m)
        robot_base_height_estimate: estimated height of robot base/pelvis in meters
        
    Returns:
        bool: True if box absolute z fell below threshold at any point
        min_z_absolute: minimum absolute z value observed
        min_z_relative: minimum relative z value observed
    """
    if box_pose_gt is None or len(box_pose_gt) == 0:
        return False, None, None
    
    # Extract z positions (column index 3, after timestamp, x, y)
    z_positions_relative = box_pose_gt[:, 3]
    min_z_relative = np.min(z_positions_relative)
    
    # Convert to absolute z by adding estimated robot base height
    z_positions_absolute = z_positions_relative + robot_base_height_estimate
    min_z_absolute = np.min(z_positions_absolute)
    
    # Check if absolute z fell below threshold
    fell_below = min_z_absolute < threshold
    
    return fell_below, min_z_absolute, min_z_relative

def process_npz_file(npz_path):
    """
    Process a single NPZ file and extract metrics.
    
    Returns:
        dict with metrics: filename, seed, mass, dims, friction, 
                          first_contact_time, success_rate, box_fell_below, min_z
    """
    data = np.load(npz_path, allow_pickle=True)
    
    # Extract metadata
    metadata = {}
    for key in data.files:
        if key.startswith('metadata_'):
            metadata_key = key.replace('metadata_', '')
            metadata[metadata_key] = data[key]
    
    # Extract filename info
    filename = Path(npz_path).stem
    # Format: sim_data_seed{seed}_{mass}kg_{dims}_fric{...}_{timestamp}
    match = re.match(r'sim_data_seed(\d+)_([\d.]+)kg_(\d+x\d+x\d+cm)_fric([\d._]+)_', filename)
    if match:
        seed = int(match.group(1))
        mass = float(match.group(2))
        dims = match.group(3)
        friction_full = match.group(4)
        # Extract only the first friction value (slide component) and convert to float
        friction_first = friction_full.split('_')[0] if '_' in friction_full else friction_full
        friction_str = float(friction_first) if friction_first else None
    else:
        seed = metadata.get('seed', [None])[0] if 'seed' in metadata else None
        mass = metadata.get('box_mass', [None])[0] if 'box_mass' in metadata else None
        dims = None
        friction_str = None
    
    # Get contact data
    contact_data = None
    if 'box_hand_contact' in data:
        contact_array = data['box_hand_contact']
        # npz saves dicts as object arrays, need to extract
        if contact_array.dtype == object:
            if contact_array.shape == ():  # Scalar object array
                contact_data = contact_array.item()
            elif len(contact_array) > 0:
                contact_data = contact_array.item()
        elif isinstance(contact_array, dict):
            contact_data = contact_array

    # Get manipulation step counter log: shape (N, 2) -> [timestamp, manip_count]
    manip_count_arr = None
    if 'manip_count' in data:
        manip_count_arr = data['manip_count']
    
    # Find first contact time
    first_contact_time = None
    first_contact_hand = None
    if contact_data:
        first_contact_time, first_contact_hand = find_first_contact(contact_data)
    
    # Compute retrying behaviour: number of contact episodes per hand (min over hands)
    num_contacts_left = None
    num_contacts_right = None
    retrying_behaviour = None
    if contact_data:
        if 'left_wrist_yaw_link' in contact_data:
            num_contacts_left = count_contact_episodes(contact_data['left_wrist_yaw_link'])
        if 'right_wrist_yaw_link' in contact_data:
            num_contacts_right = count_contact_episodes(contact_data['right_wrist_yaw_link'])

        candidates = [c for c in (num_contacts_left, num_contacts_right) if c is not None]
        if candidates:
            retrying_behaviour = min(candidates)

    # ----- Stage-based metrics (Stage 1: manip_count < 250, Stage 2: >= 250) -----
    stage_split_threshold = 200
    t_stage_split = None
    if manip_count_arr is not None and len(manip_count_arr) > 0:
        mc = np.asarray(manip_count_arr)
        mc_times = mc[:, 0].astype(float)
        mc_counts = mc[:, 1].astype(float)
        # First time manip_count reaches or exceeds the threshold
        idx_split = np.where(mc_counts >= stage_split_threshold)[0]
        if len(idx_split) > 0:
            t_stage_split = mc_times[idx_split[0]]
        else:
            # Never reached threshold; treat entire run as stage 1
            t_stage_split = mc_times[-1]

    # Helper: split contact_data into stage1 (t <= t_stage_split) and stage2 (t > t_stage_split)
    stage1_contact_data = None
    stage2_contact_data = None
    if contact_data and t_stage_split is not None:
        stage1_contact_data = {}
        stage2_contact_data = {}
        for key, value in contact_data.items():
            arr = np.asarray(value, dtype=float)
            if arr.ndim != 2 or arr.shape[1] < 2:
                continue
            times = arr[:, 0]
            mask_stage1 = times <= t_stage_split
            mask_stage2 = times > t_stage_split
            if np.any(mask_stage1):
                stage1_contact_data[key] = arr[mask_stage1]
            if np.any(mask_stage2):
                stage2_contact_data[key] = arr[mask_stage2]

    # Per-stage first contact
    first_contact_time_stage1 = None
    first_contact_hand_stage1 = None
    first_contact_time_stage2 = None
    first_contact_hand_stage2 = None
    if stage1_contact_data:
        first_contact_time_stage1, first_contact_hand_stage1 = find_first_contact(stage1_contact_data)
    if stage2_contact_data:
        first_contact_time_stage2, first_contact_hand_stage2 = find_first_contact(stage2_contact_data)

    # Per-stage retrying behaviour (number of contact episodes per hand, then min over hands)
    num_contacts_left_stage1 = None
    num_contacts_right_stage1 = None
    retrying_behaviour_stage1 = None
    num_contacts_left_stage2 = None
    num_contacts_right_stage2 = None
    retrying_behaviour_stage2 = None

    if stage1_contact_data:
        if 'left_wrist_yaw_link' in stage1_contact_data:
            num_contacts_left_stage1 = count_contact_episodes(stage1_contact_data['left_wrist_yaw_link'])
        if 'right_wrist_yaw_link' in stage1_contact_data:
            num_contacts_right_stage1 = count_contact_episodes(stage1_contact_data['right_wrist_yaw_link'])
        candidates = [c for c in (num_contacts_left_stage1, num_contacts_right_stage1) if c is not None]
        if candidates:
            retrying_behaviour_stage1 = min(candidates)

    if stage2_contact_data:
        if 'left_wrist_yaw_link' in stage2_contact_data:
            num_contacts_left_stage2 = count_contact_episodes(stage2_contact_data['left_wrist_yaw_link'])
        if 'right_wrist_yaw_link' in stage2_contact_data:
            num_contacts_right_stage2 = count_contact_episodes(stage2_contact_data['right_wrist_yaw_link'])
        candidates = [c for c in (num_contacts_left_stage2, num_contacts_right_stage2) if c is not None]
        if candidates:
            retrying_behaviour_stage2 = min(candidates)

    # ----- Global box pose / fall metrics -----
    # Get box pose data to check if it fell
    box_pose_gt = None
    if 'box_pose_gt' in data:
        box_pose_gt = data['box_pose_gt']
    
    box_fell_below, min_z_absolute, min_z_relative = check_box_fell_below_threshold(box_pose_gt)

    # ----- Per-stage steps-after-contact and success rates -----
    steps_after_contact_stage1 = None
    steps_after_contact_stage2 = None
    carry_count_stage1 = None
    carry_count_stage2 = None
    success_rate_stage1 = None
    success_rate_stage2 = None

    if (
        manip_count_arr is not None
        and len(manip_count_arr) > 0
        and t_stage_split is not None
        and box_pose_gt is not None
        and len(box_pose_gt) > 0
    ):
        mc = np.asarray(manip_count_arr)
        mc_times = mc[:, 0].astype(float)

        # Box absolute height over time (from pelvis frame)
        box_pose_gt = np.asarray(box_pose_gt, dtype=float)
        box_times = box_pose_gt[:, 0].astype(float)
        z_rel = box_pose_gt[:, 3].astype(float)
        robot_base_height_estimate = 0.8
        z_abs = z_rel + robot_base_height_estimate
        carry_height_threshold = 0.75

        def count_stage_success(first_contact_time_stage, mask_stage, mc_times, z_abs, box_times):
            """
            Count steps and 'carry' steps (z_abs > threshold) for a given stage
            starting from its first contact time.
            """
            if first_contact_time_stage is None:
                return None, None

            # Steps in this stage occurring after (or at) first contact
            mask_after_contact = (mc_times >= first_contact_time_stage) & mask_stage
            step_indices = np.where(mask_after_contact)[0]
            if len(step_indices) == 0:
                return 0, 0

            steps = len(step_indices)
            carry_steps = 0

            for idx in step_indices:
                t_step = mc_times[idx]
                # Nearest-neighbour lookup in box_times
                j = np.searchsorted(box_times, t_step, side="left")
                if j == 0:
                    nearest_idx = 0
                elif j >= len(box_times):
                    nearest_idx = len(box_times) - 1
                else:
                    # Choose closer of j-1 and j
                    if abs(box_times[j] - t_step) < abs(box_times[j - 1] - t_step):
                        nearest_idx = j
                    else:
                        nearest_idx = j - 1

                if z_abs[nearest_idx] > carry_height_threshold:
                    carry_steps += 1

            return steps, carry_steps

        # Stage 1: mc_times <= t_stage_split, Stage 2: mc_times > t_stage_split
        mask_stage1_mc = mc_times <= t_stage_split
        mask_stage2_mc = mc_times > t_stage_split

        if np.any(mask_stage1_mc):
            steps_after_contact_stage1, carry_count_stage1 = count_stage_success(
                first_contact_time_stage1, mask_stage1_mc, mc_times, z_abs, box_times
            )

        if np.any(mask_stage2_mc):
            steps_after_contact_stage2, carry_count_stage2 = count_stage_success(
                first_contact_time_stage2, mask_stage2_mc, mc_times, z_abs, box_times
            )

        if steps_after_contact_stage1 not in (None, 0) and carry_count_stage1 is not None:
            success_rate_stage1 = carry_count_stage1 / steps_after_contact_stage1
        if steps_after_contact_stage2 not in (None, 0) and carry_count_stage2 is not None:
            success_rate_stage2 = carry_count_stage2 / steps_after_contact_stage2

    # ----- Global success rate from first contact -----
    # Calculate success rate from first contact
    # We need to get total_count and carry_count from metadata
    # Note: These counts are already logged only when manip_count > 0 (i.e., after approaching box)
    # So they should already represent counts from when manipulation started
    success_rate = None
    total_count_after_contact = None
    carry_count_after_contact = None
    steps_after_contact = None
    
    total_count = metadata.get('total_count', [None])[0] if 'total_count' in metadata else None
    carry_count = metadata.get('carry_count', [None])[0] if 'carry_count' in metadata else None

    if total_count is not None and carry_count is not None:
        # These counts are already from manipulation phase (when close to box)
        total_count_after_contact = int(total_count)
        carry_count_after_contact = int(carry_count)

        # Estimate how many manipulation steps happened after first contact:
        # use manip_count log to find manip_count value at first contact time,
        # then steps_after_contact ≈ total_count - manip_count_at_first_contact.
        if first_contact_time is not None and manip_count_arr is not None and len(manip_count_arr) > 0:
            try:
                mc = np.asarray(manip_count_arr)
                times = mc[:, 0].astype(float)
                counts = mc[:, 1].astype(float)
                # Find first index where manip_count timestamp >= first_contact_time
                idx = np.searchsorted(times, first_contact_time, side="left")
                if idx < len(counts):
                    manip_count_at_contact = counts[idx]
                    steps_after_contact = max(int(total_count_after_contact - manip_count_at_contact), 0)
            except Exception:
                steps_after_contact = None

        # Use steps_after_contact as denominator for success_rate if available,
        # otherwise fall back to total_count.
        if steps_after_contact is not None and steps_after_contact > 0:
            success_rate = carry_count_after_contact / steps_after_contact
        elif total_count_after_contact > 0:
            success_rate = carry_count_after_contact / total_count_after_contact
    # import ipdb; ipdb.set_trace()
    result = {
        'filename': Path(npz_path).name,
        'seed': seed,
        'mass_kg': mass,
        'dims_cm': dims,
        'friction': friction_str,
        'first_contact_time': first_contact_time,
        'first_contact_hand': first_contact_hand,
        'success_rate': success_rate,
        'total_count': total_count_after_contact,
        'carry_count': carry_count_after_contact,
        'steps_after_contact': steps_after_contact,
        'box_fell_below_0.3m': box_fell_below,
        'min_z_absolute': min_z_absolute,
        'min_z_relative': min_z_relative,
        'num_contacts_left': num_contacts_left,
        'num_contacts_right': num_contacts_right,
        'retrying_behaviour': retrying_behaviour,
        'metadata_success': metadata.get('success', [None])[0] if 'success' in metadata else None,
        # Stage-wise metrics
        'success_rate_stage1': success_rate_stage1,
        'carry_count_stage1': carry_count_stage1,
        'first_contact_time_stage1': first_contact_time_stage1,
        'first_contact_hand_stage1': first_contact_hand_stage1,
        'num_contacts_left_stage1': num_contacts_left_stage1,
        'num_contacts_right_stage1': num_contacts_right_stage1,
        'retrying_behaviour_stage1': retrying_behaviour_stage1,
        'steps_after_contact_stage1': steps_after_contact_stage1,
        'success_rate_stage2': success_rate_stage2,
        'carry_count_stage2': carry_count_stage2,
        'first_contact_time_stage2': first_contact_time_stage2,
        'first_contact_hand_stage2': first_contact_hand_stage2,
        'num_contacts_left_stage2': num_contacts_left_stage2,
        'num_contacts_right_stage2': num_contacts_right_stage2,
        'retrying_behaviour_stage2': retrying_behaviour_stage2,
        'steps_after_contact_stage2': steps_after_contact_stage2,
    }
    
    return result

def process_experiment_directory(results_dir):
    """
    Process all NPZ files in an experiment results directory.
    
    Args:
        results_dir: Path to experiment results directory
        
    Returns:
        pd.DataFrame with all processed results
    """
    results_dir = Path(results_dir)
    npz_files = list(results_dir.glob('sim_data_*.npz'))
    
    print(f"Found {len(npz_files)} NPZ files in {results_dir}")
    
    all_results = []
    for npz_file in sorted(npz_files):
        try:
            result = process_npz_file(npz_file)
            all_results.append(result)
        except Exception as e:
            print(f"Error processing {npz_file.name}: {e}")
            continue
    
    df = pd.DataFrame(all_results)
    return df

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Process large-scale experiment NPZ files')
    parser.add_argument('results_dir', type=str, help='Path to experiment results directory')
    parser.add_argument('--output', type=str, default=None, help='Output CSV file path (default: results_dir/processed_results.csv)')
    parser.add_argument('--summary', action='store_true', help='Generate summary statistics')
    
    args = parser.parse_args()
    
    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        print(f"Error: Results directory {results_dir} does not exist")
        return
    
    # Process all NPZ files
    df = process_experiment_directory(results_dir)
    
    if len(df) == 0:
        print("No results to process")
        return
    
    # Save to CSV
    output_path = args.output if args.output else results_dir / 'processed_results.csv'
    df.to_csv(output_path, index=False)
    print(f"\nProcessed {len(df)} files")
    print(f"Results saved to: {output_path}")
    
    # Generate summary if requested
    if args.summary:
        print("\n" + "="*80)
        print("SUMMARY STATISTICS")
        print("="*80)
        
        # Summary 1: Per configuration (grouped by mass, dims, friction)
        if 'mass_kg' in df.columns and 'dims_cm' in df.columns and 'friction' in df.columns:
            grouped = df.groupby(['mass_kg', 'dims_cm', 'friction'])
            
            config_summary_stats = []
            for (mass, dims, friction), group in grouped:
                config_summary_stats.append({
                    'mass_kg': mass,
                    'dims_cm': dims,
                    'friction': friction,
                    'num_runs': len(group),
                    'mean_success_rate': group['success_rate'].mean() if 'success_rate' in group.columns and not group['success_rate'].isna().all() else None,
                    'std_success_rate': group['success_rate'].std() if 'success_rate' in group.columns and not group['success_rate'].isna().all() else None,
                    'mean_success_rate_stage1': group['success_rate_stage1'].mean() if 'success_rate_stage1' in group.columns and not group['success_rate_stage1'].isna().all() else None,
                    'std_success_rate_stage1': group['success_rate_stage1'].std() if 'success_rate_stage1' in group.columns and not group['success_rate_stage1'].isna().all() else None,
                    'mean_success_rate_stage2': group['success_rate_stage2'].mean() if 'success_rate_stage2' in group.columns and not group['success_rate_stage2'].isna().all() else None,
                    'std_success_rate_stage2': group['success_rate_stage2'].std() if 'success_rate_stage2' in group.columns and not group['success_rate_stage2'].isna().all() else None,
                    'num_fell_below': int(group['box_fell_below_0.3m'].sum()) if 'box_fell_below_0.3m' in group.columns and not group['box_fell_below_0.3m'].isna().all() else None,
                    'fall_rate': group['box_fell_below_0.3m'].mean() if 'box_fell_below_0.3m' in group.columns and not group['box_fell_below_0.3m'].isna().all() else None,
                    'mean_retrying_behaviour': group['retrying_behaviour'].mean() if 'retrying_behaviour' in group.columns and not group['retrying_behaviour'].isna().all() else None,
                    'std_retrying_behaviour': group['retrying_behaviour'].std() if 'retrying_behaviour' in group.columns and not group['retrying_behaviour'].isna().all() else None,
                    'mean_retrying_behaviour_stage1': group['retrying_behaviour_stage1'].mean() if 'retrying_behaviour_stage1' in group.columns and not group['retrying_behaviour_stage1'].isna().all() else None,
                    'std_retrying_behaviour_stage1': group['retrying_behaviour_stage1'].std() if 'retrying_behaviour_stage1' in group.columns and not group['retrying_behaviour_stage1'].isna().all() else None,
                    'mean_retrying_behaviour_stage2': group['retrying_behaviour_stage2'].mean() if 'retrying_behaviour_stage2' in group.columns and not group['retrying_behaviour_stage2'].isna().all() else None,
                    'std_retrying_behaviour_stage2': group['retrying_behaviour_stage2'].std() if 'retrying_behaviour_stage2' in group.columns and not group['retrying_behaviour_stage2'].isna().all() else None,
                })
            
            config_summary_df = pd.DataFrame(config_summary_stats)
            config_summary_path = results_dir / 'processed_summary_by_config.csv'
            config_summary_df.to_csv(config_summary_path, index=False)
            print(f"\nPer-configuration summary saved to: {config_summary_path}")
            print("\nPer-configuration summary:")
            per_config_lines = []
            for _, row in config_summary_df.iterrows():
                header = f"Config mass={row['mass_kg']}kg, dims={row['dims_cm']}, friction={row['friction']}:"
                overall_line = (
                    f"  Overall: mean_success={row['mean_success_rate']}, std_success={row.get('std_success_rate', None)}, "
                    f"mean_retry={row.get('mean_retrying_behaviour', None)}, std_retry={row.get('std_retrying_behaviour', None)}"
                )
                stage1_line = (
                    f"  Stage 1: mean_success={row.get('mean_success_rate_stage1', None)}, std_success={row.get('std_success_rate_stage1', None)}, "
                    f"mean_retry={row.get('mean_retrying_behaviour_stage1', None)}, std_retry={row.get('std_retrying_behaviour_stage1', None)}"
                )
                stage2_line = (
                    f"  Stage 2: mean_success={row.get('mean_success_rate_stage2', None)}, std_success={row.get('std_success_rate_stage2', None)}, "
                    f"mean_retry={row.get('mean_retrying_behaviour_stage2', None)}, std_retry={row.get('std_retrying_behaviour_stage2', None)}"
                )
                print(header)
                print(overall_line)
                print(stage1_line)
                print(stage2_line)
                per_config_lines.extend([header, overall_line, stage1_line, stage2_line, ""])
        
        # Summary 2: Combined across all experiments
        combined_summary = {
            'total_experiments': len(df),
            'num_configurations': len(df.groupby(['mass_kg', 'dims_cm', 'friction'])) if all(col in df.columns for col in ['mass_kg', 'dims_cm', 'friction']) else None,
            'mean_success_rate': df['success_rate'].mean() if 'success_rate' in df.columns and not df['success_rate'].isna().all() else None,
            'std_success_rate': df['success_rate'].std() if 'success_rate' in df.columns and not df['success_rate'].isna().all() else None,
            'mean_success_rate_stage1': df['success_rate_stage1'].mean() if 'success_rate_stage1' in df.columns and not df['success_rate_stage1'].isna().all() else None,
            'std_success_rate_stage1': df['success_rate_stage1'].std() if 'success_rate_stage1' in df.columns and not df['success_rate_stage1'].isna().all() else None,
            'mean_success_rate_stage2': df['success_rate_stage2'].mean() if 'success_rate_stage2' in df.columns and not df['success_rate_stage2'].isna().all() else None,
            'std_success_rate_stage2': df['success_rate_stage2'].std() if 'success_rate_stage2' in df.columns and not df['success_rate_stage2'].isna().all() else None,
            'total_fell_below': int(df['box_fell_below_0.3m'].sum()) if 'box_fell_below_0.3m' in df.columns and not df['box_fell_below_0.3m'].isna().all() else None,
            'overall_fall_rate': df['box_fell_below_0.3m'].mean() if 'box_fell_below_0.3m' in df.columns and not df['box_fell_below_0.3m'].isna().all() else None,
            'mean_retrying_behaviour': df['retrying_behaviour'].mean() if 'retrying_behaviour' in df.columns and not df['retrying_behaviour'].isna().all() else None,
            'std_retrying_behaviour': df['retrying_behaviour'].std() if 'retrying_behaviour' in df.columns and not df['retrying_behaviour'].isna().all() else None,
            'mean_retrying_behaviour_stage1': df['retrying_behaviour_stage1'].mean() if 'retrying_behaviour_stage1' in df.columns and not df['retrying_behaviour_stage1'].isna().all() else None,
            'std_retrying_behaviour_stage1': df['retrying_behaviour_stage1'].std() if 'retrying_behaviour_stage1' in df.columns and not df['retrying_behaviour_stage1'].isna().all() else None,
            'mean_retrying_behaviour_stage2': df['retrying_behaviour_stage2'].mean() if 'retrying_behaviour_stage2' in df.columns and not df['retrying_behaviour_stage2'].isna().all() else None,
            'std_retrying_behaviour_stage2': df['retrying_behaviour_stage2'].std() if 'retrying_behaviour_stage2' in df.columns and not df['retrying_behaviour_stage2'].isna().all() else None,
        }
        
        # Add per-mass statistics if available
        if 'mass_kg' in df.columns:
            for mass in sorted(df['mass_kg'].dropna().unique()):
                mass_df = df[df['mass_kg'] == mass]
                combined_summary[f'mass_{mass}kg_mean_success'] = mass_df['success_rate'].mean() if 'success_rate' in mass_df.columns and not mass_df['success_rate'].isna().all() else None
                combined_summary[f'mass_{mass}kg_std_success'] = mass_df['success_rate'].std() if 'success_rate' in mass_df.columns and not mass_df['success_rate'].isna().all() else None
        
        # Add per-friction statistics if available
        if 'friction' in df.columns:
            for friction in sorted(df['friction'].dropna().unique()):
                friction_df = df[df['friction'] == friction]
                combined_summary[f'friction_{friction}_mean_success'] = friction_df['success_rate'].mean() if 'success_rate' in friction_df.columns and not friction_df['success_rate'].isna().all() else None
                combined_summary[f'friction_{friction}_std_success'] = friction_df['success_rate'].std() if 'success_rate' in friction_df.columns and not friction_df['success_rate'].isna().all() else None
        
        combined_summary_df = pd.DataFrame([combined_summary])
        combined_summary_path = results_dir / 'processed_summary_combined.csv'
        combined_summary_df.to_csv(combined_summary_path, index=False)
        print(f"\nCombined summary saved to: {combined_summary_path}")
        print("\nCombined summary:")
        overall_line = (
            f"Overall: mean_success={combined_summary.get('mean_success_rate', None)}, "
            f"std_success={combined_summary.get('std_success_rate', None)}, "
            f"mean_retry={combined_summary.get('mean_retrying_behaviour', None)}, "
            f"std_retry={combined_summary.get('std_retrying_behaviour', None)}"
        )
        stage1_line = (
            f"Stage 1: mean_success={combined_summary.get('mean_success_rate_stage1', None)}, "
            f"std_success={combined_summary.get('std_success_rate_stage1', None)}, "
            f"mean_retry={combined_summary.get('mean_retrying_behaviour_stage1', None)}, "
            f"std_retry={combined_summary.get('std_retrying_behaviour_stage1', None)}"
        )
        stage2_line = (
            f"Stage 2: mean_success={combined_summary.get('mean_success_rate_stage2', None)}, "
            f"std_success={combined_summary.get('std_success_rate_stage2', None)}, "
            f"mean_retry={combined_summary.get('mean_retrying_behaviour_stage2', None)}, "
            f"std_retry={combined_summary.get('std_retrying_behaviour_stage2', None)}"
        )
        print(overall_line)
        print(stage1_line)
        print(stage2_line)

        # Save a human-readable text summary (non-CSV) alongside the CSVs
        human_summary_path = results_dir / 'processed_summary_human_readable.txt'
        with human_summary_path.open('w') as f:
            f.write("PER-CONFIGURATION SUMMARY (one config per line):\n")
            for line in per_config_lines:
                f.write(line + "\n")
            f.write("\nCOMBINED SUMMARY:\n")
            f.write(overall_line + "\n")
            f.write(stage1_line + "\n")
            f.write(stage2_line + "\n")
        print(f"\nHuman-readable summary saved to: {human_summary_path}")

if __name__ == '__main__':
    main()

