#!/bin/bash
#SBATCH --job-name=spirenet_refit_fe
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:25:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err

set -euo pipefail
nvidia-smi --query-gpu=name,memory.total --format=csv
.venv/bin/python -u src/mechanistic_decomp.py --refit-effects-only
