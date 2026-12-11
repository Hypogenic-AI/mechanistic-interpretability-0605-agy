#!/bin/bash
#SBATCH --job-name=spirenet_distill
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err

set -euo pipefail
.venv/bin/python -u src/distill_and_eval.py
