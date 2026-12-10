#!/bin/bash
#SBATCH --job-name=spirenet_distill_probes
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err

set -euo pipefail
.venv/bin/python -u src/distill_and_eval.py --probe-only
