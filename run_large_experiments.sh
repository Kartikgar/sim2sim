#!/bin/bash

# Large-scale experiment suite: masses x dimensions x frictions x seeds
# Uses deploy_mujoco_mg_manip.py and updates scene_g1_table.xml

CONFIG_FILE="${1:-g1_mg.yaml}"
XML_FILE="resources/robots/g1_description/scene_g1_table.xml"
BACKUP_XML="${XML_FILE}.backup"

# Masses in kg (5 settings)
MASSES=(0.5 0.75 1.0 1.25 1.5)
# MASSES=(1.25 1.5)
# Dimensions as "X Y" pairs in cm (Z stays at 20cm) – 5 settings
DIMENSIONS=(
  "20 20"
  "20 25"
  "20 30"
  "25 20"
  "30 20"
)

Z_HEIGHT_CM=20

# Friction settings (slide friction for box_geom)
# FRICTIONS=(0.3 0.5 0.8)
FRICTIONS=(1.0)

# Seeds per configuration
SEEDS=(1 2 3 4 5 6 7 8 9 10)

# Build a results directory name that encodes the parameter counts and date
RESULTS_ROOT="large_experiment_results"
num_masses=${#MASSES[@]}
num_dims=${#DIMENSIONS[@]}
num_fric=${#FRICTIONS[@]}
num_seeds=${#SEEDS[@]}
DATE_TAG=$(date +%Y%m%d_%H%M%S)
RESULTS_DIR="${RESULTS_ROOT}/masses${num_masses}_dims${num_dims}_fric${num_fric}_seeds${num_seeds}_${DATE_TAG}"
# Base video filename inside this experiment's results folder
VIDEO_BASE="${RESULTS_DIR}/videos/experiment.mp4"

# Create results directory
mkdir -p "$RESULTS_DIR"

# Backup original XML once
if [ ! -f "$BACKUP_XML" ]; then
  cp "$XML_FILE" "$BACKUP_XML"
  echo "Created backup: $BACKUP_XML"
fi

# Function to update XML (mass, dimensions, and box friction)
update_xml() {
  local mass_kg=$1
  local x_cm=$2
  local y_cm=$3
  local z_cm=$4
  local friction_slide=$5

  python3 << EOF
import xml.etree.ElementTree as ET

xml_file = "$XML_FILE"
mass = $mass_kg
x_cm = $x_cm
y_cm = $y_cm
z_cm = $z_cm
friction_slide = $friction_slide

# Convert cm to meters and calculate half-extents
x_half = (x_cm / 100.0) / 2.0
y_half = (y_cm / 100.0) / 2.0
z_half = (z_cm / 100.0) / 2.0

tree = ET.parse(xml_file)
root = tree.getroot()

for body in root.findall('.//body[@name="box"]'):
    # Update inertial mass
    inertial = body.find('inertial')
    if inertial is not None:
        inertial.set('mass', str(mass))

    # Update geom size
    geom = body.find('geom[@name="box_geom"]')
    if geom is not None:
        geom.set('size', f"{x_half} {y_half} {z_half}")
        # Update friction: adjust slide component, keep spin/roll if present
        fr_attr = geom.get('friction', '0.5 0.005 0.0001')
        parts = fr_attr.split()
        if len(parts) < 3:
            parts = [str(friction_slide), "0.005", "0.0001"]
        else:
            parts[0] = str(friction_slide)
        geom.set('friction', " ".join(parts[:3]))

    # Update AprilTag face size (swap X/Y due to orientation)
    apriltag_geom = body.find('geom[@name="apriltag_face"]')
    if apriltag_geom is not None:
        apriltag_x_half = y_half  # Box Y becomes AprilTag X
        apriltag_y_half = x_half  # Box X becomes AprilTag Y
        apriltag_geom.set('size', f"{apriltag_x_half} {apriltag_y_half} 0.001")

tree.write(xml_file, encoding='utf-8', xml_declaration=True)
EOF

  echo "Updated XML: mass=${mass_kg}kg, dims=${x_cm}x${y_cm}x${z_cm}cm, friction=${friction_slide}"
}

# Compute total experiments
total_experiments=$((num_masses * num_dims * num_fric * num_seeds))
current_exp=0

echo "========================================="
echo "Large-Scale Experiment Suite"
echo "========================================="
echo "Masses:        ${MASSES[@]} kg"
echo "Dimensions:    ${DIMENSIONS[@]} (X Y in cm, Z=${Z_HEIGHT_CM}cm)"
echo "Frictions:     ${FRICTIONS[@]} (slide component for box_geom)"
echo "Seeds:         ${SEEDS[@]}"
echo "Total runs:    $total_experiments"
echo "Results dir:   $RESULTS_DIR"
echo "========================================="
echo ""

# Main loops
for mass in "${MASSES[@]}"; do
  for dim_pair in "${DIMENSIONS[@]}"; do
    read -r x_cm y_cm <<< "$dim_pair"
    dim_str="${x_cm}x${y_cm}x${Z_HEIGHT_CM}cm"

    for friction in "${FRICTIONS[@]}"; do
      # Per-config+friction results file (aggregated over seeds)
      results_file="${RESULTS_DIR}/simulation_results_${dim_str}_${mass}kg_f${friction}.txt"

      # Init results file
      echo "Run | Seed | Success | Total Count | Carry Count | Ratio" > "$results_file"
      echo "----|------|---------|-------------|------------|------" >> "$results_file"

      SUCCESS_VALUES=()
      RATIO_VALUES=()

      for seed in "${SEEDS[@]}"; do
        current_exp=$((current_exp + 1))
        echo ""
        echo "Config: mass=${mass}kg, dims=${dim_str}, friction=${friction}, seed=${seed}"
        echo "Experiment $current_exp / $total_experiments"
        echo "-----------------------------------------"

        # Update XML for this configuration
        update_xml "$mass" "$x_cm" "$y_cm" "$Z_HEIGHT_CM" "$friction"

        # Run simulation, passing seed and video path through to deploy_mujoco_mg_manip.py
        OUTPUT=$(python deploy_mujoco_mg_manip.py "$CONFIG_FILE" --save_video --video_filename "$VIDEO_BASE" --run_id "$seed" --seed "$seed" 2>&1)
        EXIT_CODE=$?

        # Save full sim log with requested naming pattern (+ seed to distinguish)
        DATE_STR=$(date +%Y%m%d_%H%M%S)
        sim_log_file="${RESULTS_DIR}/sim_log_${dim_str}_${mass}kg_f${friction}_seed${seed}_${DATE_STR}.txt"
        echo "$OUTPUT" > "$sim_log_file"
        echo "Saved sim log to: $sim_log_file"

        # Parse RUN_STATS line
        STATS_LINE=$(echo "$OUTPUT" | grep "RUN_STATS:")
        if [ -n "$STATS_LINE" ]; then
          SUCCESS=$(echo "$STATS_LINE" | sed -n 's/.*success=\([0-9]*\).*/\1/p')
          TOTAL_COUNT=$(echo "$STATS_LINE" | sed -n 's/.*total_count=\([0-9]*\).*/\1/p')
          CARRY_COUNT=$(echo "$STATS_LINE" | sed -n 's/.*carry_count=\([0-9]*\).*/\1/p')

          if [ "$TOTAL_COUNT" -gt 0 ]; then
            RATIO=$(python3 -c "print($CARRY_COUNT / $TOTAL_COUNT)")
          else
            RATIO="0.0000"
          fi

          SUCCESS_VALUES+=("$SUCCESS")
          RATIO_VALUES+=("$RATIO")

          printf "%3d | %4d | %7d | %11d | %11d | %5.4f\n" \
            "$(( ${#SUCCESS_VALUES[@]} ))" "$seed" "$SUCCESS" "$TOTAL_COUNT" "$CARRY_COUNT" "$RATIO" \
            >> "$results_file"
        else
          printf "%3d | %4d | %7s | %11s | %11s | %5s\n" \
            "$(( ${#SUCCESS_VALUES[@]}+1 ))" "$seed" "ERROR" "N/A" "N/A" "N/A" \
            >> "$results_file"
        fi
      done

      # Aggregate statistics over seeds for this config+friction
      if [ ${#SUCCESS_VALUES[@]} -gt 0 ]; then
        SUCCESS_STR=$(IFS=','; echo "${SUCCESS_VALUES[*]}")
        RATIO_STR=$(IFS=','; echo "${RATIO_VALUES[*]}")

        SUCCESS_STATS=$(python3 << EOF
import numpy as np
success_values = np.array([$SUCCESS_STR], dtype=float)
print(f"{np.mean(success_values):.4f} {np.std(success_values):.4f}")
EOF
)
        MEAN_SUCCESS=$(echo "$SUCCESS_STATS" | awk '{print $1}')
        STD_SUCCESS=$(echo "$SUCCESS_STATS" | awk '{print $2}')

        RATIO_STATS=$(python3 << EOF
import numpy as np
ratio_values = np.array([$RATIO_STR], dtype=float)
print(f"{np.mean(ratio_values):.4f} {np.std(ratio_values):.4f}")
EOF
)
        MEAN_RATIO=$(echo "$RATIO_STATS" | awk '{print $1}')
        STD_RATIO=$(echo "$RATIO_STATS" | awk '{print $2}')

        {
          echo ""
          echo "========================================="
          echo "Success Statistics over ${#SUCCESS_VALUES[@]} seeds:"
          echo "Mean Success: $MEAN_SUCCESS"
          echo "Std Success:  $STD_SUCCESS"
          echo ""
          echo "Ratio Statistics (Carry/Total):"
          echo "Mean Ratio:   $MEAN_RATIO"
          echo "Std Ratio:    $STD_RATIO"
          echo "========================================="
        } >> "$results_file"

        echo "  Stats: Mean Success=$MEAN_SUCCESS, Mean Ratio=$MEAN_RATIO"
        echo "  Results saved to: $results_file"
      fi

    done
  done
done

# Restore original XML
if [ -f "$BACKUP_XML" ]; then
  cp "$BACKUP_XML" "$XML_FILE"
  echo "Restored original XML from backup"
fi

# Build summary across all configs (similar to run_experiment_suite.sh)
SUMMARY_FILE="${RESULTS_DIR}/large_experiment_summary.txt"
echo "Generating summary file: $SUMMARY_FILE"

python3 << EOF
import os
import re
from collections import defaultdict

results_dir = "$RESULTS_DIR"
summary_file = "$SUMMARY_FILE"

masses = [0.5, 0.75, 1.0, 1.25, 1.5]
dimensions = [
    (20, 20),
    (20, 25),
    (20, 30),
    (25, 20),
    (30, 20),
]
frictions = [0.3, 0.5, 0.8]

# data[fric]['success'][dim_key][mass] = (mean, std)
data = {
    f: {
        "success": defaultdict(dict),
        "ratio": defaultdict(dict),
    }
    for f in frictions
}

for filename in os.listdir(results_dir):
    if not filename.startswith("simulation_results_") or not filename.endswith(".txt"):
        continue
    # simulation_results_{x}x{y}x{z}cm_{mass}kg_f{fric}.txt
    m = re.match(r"simulation_results_(\d+)x(\d+)x(\d+)cm_([\d.]+)kg_f([\d.]+)\.txt", filename)
    if not m:
        continue
    x_cm, y_cm, z_cm, mass_str, fric_str = m.groups()
    x_cm, y_cm, z_cm = int(x_cm), int(y_cm), int(z_cm)
    mass = float(mass_str)
    fric = float(fric_str)
    dim_key = f"{x_cm}x{y_cm}"
    filepath = os.path.join(results_dir, filename)

    with open(filepath, "r") as f:
        content = f.read()

    import re as _re
    ms = _re.search(r"Mean Success:\s*([\d.]+)", content)
    ss = _re.search(r"Std Success:\s*([\d.]+)", content)
    mr = _re.search(r"Mean Ratio:\s*([\d.]+)", content)
    sr = _re.search(r"Std Ratio:\s*([\d.]+)", content)

    if ms and ss:
        mean_s = float(ms.group(1))
        std_s = float(ss.group(1))
        data[fric]["success"][dim_key][mass] = (mean_s, std_s)
    if mr and sr:
        mean_r = float(mr.group(1))
        std_r = float(sr.group(1))
        data[fric]["ratio"][dim_key][mass] = (mean_r, std_r)

with open(summary_file, "w") as f:
    f.write("="*100 + "\\n")
    f.write("LARGE-SCALE EXPERIMENT SUMMARY\\n")
    f.write("="*100 + "\\n\\n")

    for fric in frictions:
        f.write(f"Friction (slide) = {fric}\\n")
        f.write("-"*100 + "\\n\\n")

        # Success table
        f.write("TABLE: Success (Mean ± Std)\\n")
        f.write("Dimensions in cm (X x Y), Z=20cm, Mass in kg\\n\\n")
        f.write(f"{'Dimensions':<15}")
        for mval in masses:
            f.write(f"{mval:>12}kg")
        f.write("\\n")
        f.write("-"*100 + "\\n")
        for x_cm, y_cm in dimensions:
            dim_key = f"{x_cm}x{y_cm}"
            f.write(f"{dim_key:<15}")
            for mval in masses:
                if mval in data[fric]["success"][dim_key]:
                    mean, std = data[fric]["success"][dim_key][mval]
                    f.write(f"{mean:>6.4f}±{std:>5.4f}")
                else:
                    f.write(f"{'N/A':>12}")
            f.write("\\n")
        f.write("\\n")

        # Ratio table
        f.write("TABLE: Carry/Total Ratio (Mean ± Std)\\n")
        f.write("Dimensions in cm (X x Y), Z=20cm, Mass in kg\\n\\n")
        f.write(f"{'Dimensions':<15}")
        for mval in masses:
            f.write(f"{mval:>12}kg")
        f.write("\\n")
        f.write("-"*100 + "\\n")
        for x_cm, y_cm in dimensions:
            dim_key = f"{x_cm}x{y_cm}"
            f.write(f"{dim_key:<15}")
            for mval in masses:
                if mval in data[fric]["ratio"][dim_key]:
                    mean, std = data[fric]["ratio"][dim_key][mval]
                    f.write(f"{mean:>6.4f}±{std:>5.4f}")
                else:
                    f.write(f"{'N/A':>12}")
            f.write("\\n")
        f.write("\\n" + "="*100 + "\\n\\n")

print(f"Summary written to: {summary_file}")
EOF

echo "========================================="
echo "All large-scale experiments completed!"
echo "Total experiments run: $total_experiments"
echo "Results dir: $RESULTS_DIR"
echo "Summary file: $SUMMARY_FILE"
echo "========================================="


