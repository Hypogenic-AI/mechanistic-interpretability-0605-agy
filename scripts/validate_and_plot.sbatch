#!/bin/bash
#SBATCH --job-name=spirenet_plot_val
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err

set -euo pipefail
.venv/bin/python -u src/make_figures.py
.venv/bin/python -u src/validate_all.py
