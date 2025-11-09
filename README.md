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



