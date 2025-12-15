# Sim2Sim

A simulation-to-simulation transfer to mujoco

## Overview

This repository contains code for transferring policies and models between different simulation environments and robot configurations.

## Structure

- `configs/` - Configuration files for different robot setups and transfer scenarios
- `models/` - Trained model checkpoints
- `resources/` - Robot URDF files and scene descriptions
- `utils/` - Utility functions for observations, buffers, and controllers

## Setup

### Prerequisites

- [Conda](https://docs.conda.io/en/latest/miniconda.html) or [Miniconda](https://docs.conda.io/en/latest/miniconda.html) installed

### Installation

1. Clone this repository:
   ```bash
   git clone git@github.com:Kartikgar/sim2sim.git
   cd sim2sim
   ```

2. Create and activate the conda environment from the YAML file:
   ```bash
   conda env create -f humanoid.yml
   conda activate humanoid
   ```

## Usage

### Configuration

The configuration file (e.g., `g1_mg.yaml`) contains all the settings for running the simulation, including:

- **Model paths**: Policy models, manipulation policies, and estimator models
- **Noise settings**: Observation noise parameters (angular velocity, command, DOF position/velocity, etc.)
- **Domain randomization (DR)**: PD controller gain noise scales (kp_noise_scale, kd_noise_scale)

You can modify these settings by editing the YAML configuration file before running the simulation.

### Running the Simulation

To run the simulation with a configuration file:

```bash
python deploy_mujoco_mg_manip.py g1_mg.yaml
```

### Saving Video Output

To run the simulation and save a video:

```bash
python deploy_mujoco_mg_manip.py g1_mg.yaml --save_video --video_filename "loco_with_noise.mp4"
```

You can customize the video filename by changing the `--video_filename` argument.

## Large-Scale Experiments

The repository includes tools for running large-scale experiments across multiple parameter configurations and processing the results.

### Running Large-Scale Experiments

The `run_large_experiments.sh` script automates running simulations across multiple parameter combinations (masses, dimensions, frictions, and random seeds).

#### Usage

```bash
./run_large_experiments.sh [config_file]
```

**Arguments:**
- `config_file` (optional): Configuration file to use (default: `g1_mg.yaml`)

**What it does:**
1. **XML Backup**: Before starting experiments, creates a backup of the original XML scene file (`resources/robots/g1_description/scene_g1_table.xml.backup`) if it doesn't already exist
2. Iterates through all combinations of:
   - **Masses**: 0.5, 0.75, 1.0, 1.25, 1.5 kg (configurable in script)
   - **Dimensions**: 5 different X×Y combinations with Z=20cm (configurable in script)
   - **Frictions**: Box sliding friction values (default: 1.0, configurable in script)
   - **Seeds**: Random seeds 1-10 (configurable in script)
3. For each combination:
   - Updates the XML scene file with the current parameters (mass, dimensions, friction)
   - Runs the simulation with video recording
   - Saves simulation logs and results
4. **XML Restoration**: After all experiments complete, automatically restores the original XML configuration from the backup file, ensuring the scene file returns to its initial state

#### Customizing Experiment Parameters

You can modify the number and values of experiments by editing the parameter arrays in `run_large_experiments.sh`. Open the script and modify the following sections:

**Changing the number of seeds:**
```bash
# Default: 10 seeds (1-10)
SEEDS=(1 2 3 4 5 6 7 8 9 10)

# Example: Use only 5 seeds
SEEDS=(1 2 3 4 5)

# Example: Use specific seeds
SEEDS=(1 5 10 15 20)
```

**Changing the masses:**
```bash
# Default: 5 masses
MASSES=(0.5 0.75 1.0 1.25 1.5)

# Example: Use only 3 masses
MASSES=(0.5 1.0 1.5)

# Example: Use different mass values
MASSES=(0.3 0.6 0.9 1.2)
```

**Changing the dimensions:**
```bash
# Default: 5 dimension combinations (X Y in cm, Z=20cm fixed)
DIMENSIONS=(
  "20 20"
  "20 25"
  "20 30"
  "25 20"
  "30 20"
)

# Example: Use only 2 dimension combinations
DIMENSIONS=(
  "20 20"
  "30 30"
)

# Note: Z_HEIGHT_CM=20 sets the fixed Z dimension
```

**Changing the friction values:**
```bash
# Default: Single friction value
FRICTIONS=(1.0)

# Example: Multiple friction values
FRICTIONS=(0.3 0.5 0.8 1.0)

# Example: Single different value
FRICTIONS=(0.5)
```

**Total number of experiments:**
The total number of experiments is calculated as:
```
Total = (number of masses) × (number of dimensions) × (number of frictions) × (number of seeds)
```

For example, with the default settings:
- 5 masses × 5 dimensions × 1 friction × 10 seeds = **250 experiments**

**Note**: The results directory name automatically reflects the number of parameter values (e.g., `masses5_dims5_fric1_seeds10_...`), so you can easily identify the experiment configuration from the folder name.

#### Folder Structure Created

The script creates a results directory with the following structure:

```
large_experiment_results/
└── masses{N}_dims{N}_fric{N}_seeds{N}_{timestamp}/
    ├── videos/
    │   ├── success/
    │   │   └── experiment_seed{seed}_{mass}kg_{dims}_fric{...}_{timestamp}.mp4
    │   └── failure/
    │       └── experiment_seed{seed}_{mass}kg_{dims}_fric{...}_{timestamp}.mp4
    ├── sim_data_seed{seed}_{mass}kg_{dims}_fric{...}_{timestamp}.npz
    ├── sim_log_{dims}_{mass}kg_f{friction}_seed{seed}_{timestamp}.txt
    ├── simulation_results_{dims}_{mass}kg_f{friction}.txt
    └── large_experiment_summary.txt
```

**Directory naming**: `masses{N}_dims{N}_fric{N}_seeds{N}_{timestamp}` encodes the number of parameter values and includes a timestamp.

**Files created:**
- **NPZ files**: Each simulation run creates a `.npz` file containing:
  - `manip_obs`, `manip_obs_clean`: Manipulation observations (with/without noise)
  - `loco_obs`, `loco_obs_clean`: Locomotion observations (with/without noise)
  - `box_hand_contact`: Contact logs for left/right hands and wrist links
  - `hand_pose`: Hand pose logs
  - `box_pose_gt`, `box_pose_est`: Ground truth and estimated box poses
  - `manip_count`: Manipulation step counter
  - `metadata_*`: Success flags, counts, box parameters, etc.
- **Video files**: Organized into `success/` and `failure/` subdirectories based on final outcome
- **Simulation logs**: Text files with console output for each run
- **Results files**: Per-configuration summary files with statistics across seeds
- **Summary file**: Overall summary across all configurations

### Processing Experiment Results

The `process_large_experiments.py` script processes the NPZ files generated by `run_large_experiments.sh` to compute detailed metrics and statistics.

#### Usage

```bash
python process_large_experiments.py <results_dir> [--output OUTPUT_CSV] [--summary]
```

**Arguments:**
- `results_dir` (required): Path to the experiment results directory (e.g., `large_experiment_results/masses5_dims5_fric1_seeds10_20251204_033241`)
- `--output` (optional): Custom output CSV path (default: `results_dir/processed_results.csv`)
- `--summary` (optional): Generate summary statistics files

**What it computes:**
- **Contact metrics**: First contact time, number of contact episodes, retrying behavior
- **Success rates**: Overall and per-stage (Stage 1: manip_count < 250, Stage 2: manip_count >= 250)
- **Box fall detection**: Whether box fell below 0.3m threshold
- **Stage-wise analysis**: Separate metrics for early vs. late manipulation phases

#### Output Files Created

When run with `--summary`, the script creates:

```
<results_dir>/
├── processed_results.csv              # Detailed per-run metrics
├── processed_summary_by_config.csv    # Per-configuration statistics
├── processed_summary_combined.csv     # Overall statistics
└── processed_summary_human_readable.txt  # Human-readable summary
```

**File contents:**

1. **`processed_results.csv`**: One row per simulation run with columns:
   - Basic info: `filename`, `seed`, `mass_kg`, `dims_cm`, `friction`
   - Contact metrics: `first_contact_time`, `first_contact_hand`, `num_contacts_left/right`, `retrying_behaviour`
   - Success metrics: `success_rate`, `total_count`, `carry_count`, `steps_after_contact`
   - Box fall: `box_fell_below_0.3m`, `min_z_absolute`, `min_z_relative`
   - **Stage 1 metrics**: `success_rate_stage1`, `carry_count_stage1`, `retrying_behaviour_stage1`, etc.
   - **Stage 2 metrics**: `success_rate_stage2`, `carry_count_stage2`, `retrying_behaviour_stage2`, etc.

2. **`processed_summary_by_config.csv`**: Aggregated statistics per configuration (mass×dims×friction):
   - `num_runs`: Number of runs for this configuration
   - `mean_success_rate`, `std_success_rate`: Overall success statistics
    - `mean_success_rate_stage1/2`, `std_success_rate_stage1/2`: Stage-wise success
   - `mean_retrying_behaviour`, `std_retrying_behaviour`: Overall retry statistics
   - `mean_retrying_behaviour_stage1/2`, `std_retrying_behaviour_stage1/2`: Stage-wise retry statistics
   - `num_fell_below`, `fall_rate`: Box fall statistics

3. **`processed_summary_combined.csv`**: Overall statistics across all experiments

4. **`processed_summary_human_readable.txt`**: Human-readable text format with:
   - Per-configuration summaries (3 lines per config: Overall, Stage 1, Stage 2)
   - Combined summary (3 lines: Overall, Stage 1, Stage 2)
   - All metrics include mean and standard deviation

#### Example Workflow

```bash
# 1. Run large-scale experiments
./run_large_experiments.sh g1_mg.yaml

# 2. Process results (basic)
python process_large_experiments.py large_experiment_results/masses5_dims5_fric1_seeds10_20251204_033241

# 3. Process results with summary statistics
python process_large_experiments.py large_experiment_results/masses5_dims5_fric1_seeds10_20251204_033241 --summary
```

The summary files provide comprehensive analysis of experiment performance, including stage-wise breakdowns to understand how manipulation behavior changes over time (early vs. late manipulation phases).



