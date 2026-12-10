#!/bin/bash
#SBATCH --job-name=spirenet_cases
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err

set -euo pipefail
nvidia-smi --query-gpu=name,memory.total --format=csv
.venv/bin/python -u src/case_studies_patching.py
