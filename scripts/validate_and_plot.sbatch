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
.venv/bin/python -u -c "import sys, json; sys.path.insert(0, 'src'); import make_figures as mf; mf.setup_style(); harv = json.loads((mf._RES/'harvest_and_baselines.json').read_text()); auto = json.loads((mf._RES/'autoresearch_iterations.json').read_text()); mf.fig3_developmental_emergence(harv, auto)"
.venv/bin/python -u src/validate_all.py
