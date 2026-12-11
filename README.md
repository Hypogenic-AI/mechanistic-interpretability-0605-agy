# Mechanistic Interpretability & Strategic Hypothesis Generation in SpireNet (*Slay the Spire 2*)

This repository extracts causally verified, human-readable strategic hypotheses from **SpireNet `v2.2`** (~91.8% Ascension-10 RL agents across all 6 *Slay the Spire 2* characters) using TopK Sparse Autoencoders, Skip Transcoders, Sparse Crosscoders, live residual-stream steering, and local `agy` CLI verbalization—and distills them into a **standalone, zero-PyTorch non-neural advisor** (`src/non_neural_advisor.py` + `results/rulebook.json`) with zero Steam/`sts2.dll` or paid external LLM API dependencies.

## Key Findings (Internal Held-Out Benchmark)

- **Counter-Intuitive Decision Fidelity**: Across 5 AutoResearch iterations on our zero-leakage held-out test set (`n = 4,298` overall; `n = 2,072` Counter-Intuitive states where SpireNet `v2.2` strongly disagrees with human heuristics), our 54-rule zero-PyTorch advisor reaches **69.85%** overall Top-1 agreement (KL **0.4466**) and **64.82%** Counter-Intuitive Top-1 agreement (KL **0.5720**)—beating the static human heuristic (**+64.82 pp** CI Top-1, **$-0.965$ nats** KL, paired bootstrap $p < 0.0005$) and hand-crafted additive regression (**+38.27 pp** CI Top-1, $p < 0.0005$).
- **Live Causal Control**: All **18 extracted TopK SAE residual-stream concept directions** (3 per character across all 6 roles) exert statistically significant causal shifts over $8\times$ matched-norm orthogonal random controls ($1.44\times$–$10.81\times$ action-logit norm; up to **$27.55\times$** $\Delta P(\text{Win})$, Wilcoxon $p \le 1.9 \times 10^{-17}$) and reveal clean linear separation between value (`P(Win)`) and policy (`SKIP`/`HEAL`) circuits.
- **Superhuman Strategy vs. RL Artifact Separation**: Multi-generation analysis across 18 checkpoints (`v1.1` 4M $\to$ `v2.2` 28M/12L) shows strictly monotonic policy emergence alongside automatic recovery of both **exact `DECK_ENCHANT` neural blindness** ($\Delta\text{logit } L_1 = 0.000000$ across all 6 roles) and **`DOLLYS_MIRROR` vs. `DECK_REMOVAL` polarity collapse** ($r = +0.91$ to $+0.99$ across 5/6 roles). Our zero-PyTorch diagnostic classifier achieves **1.000 macro-F1** and **$\rho = 0.777$** developmental emergence correlation on 204 held-out probes.
- **Automatic Discovery of Counter-Intuitive Strategic Principles**: Unsupervised distillation independently rediscovers Silent's Shiv suppression (`FAN_OF_KNIVES = -2.06`, `ACCURACY = -2.05` despite 4/5 human ratings), Defect's Frost-Energy core (`HIBERNATE = +2.23`, `ENERGY_SURGE = +1.69` despite 0/5 human ratings), and Act 3 survival-healing frontiers (healing at 58%–64% HP before late bosses).

## Quick Start & Reproducibility

### Use the Standalone Zero-PyTorch Non-Neural Advisor (No GPU / No PyTorch Required)
```python
import importlib.util

spec = importlib.util.spec_from_file_location("non_neural_advisor", "src/non_neural_advisor.py")
advisor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(advisor)

pred = advisor.predict(state)                              # action_scores + predicted_pwin
eff = advisor.predict_feature_effect("silent_L5_rest_survival", state)
diag = advisor.classify_diagnostic_probe(probe)
```

### Reproduce Full Slurm GPU Pipeline
```bash
# 1. Verify environment (.venv managed by pyproject.toml)
source .venv/bin/activate

# 2. Generate benchmark & smoke-test all 6 SpireNet v2.2 models
bash scripts/run_slurm_job.sh scripts/smoke.sbatch "Smoke test" 10

# 3. Harvest v2.2 activations, 18-ckpt developmental outputs & baselines
bash scripts/run_slurm_job.sh scripts/harvest.sbatch "Harvest & baselines" 20

# 4. Train TopK SAEs, Skip Transcoders, Crosscoders & live causal steering
bash scripts/run_slurm_job.sh scripts/mech_decomp.sbatch "Mechanistic decomposition" 15

# 5. Automated feature verbalization via local agy CLI
.venv/bin/python -u src/agy_verbalize.py

# 6. Run 5-iteration AutoResearch distillation & protocol audit
bash scripts/run_slurm_job.sh scripts/distill.sbatch "5-iter distillation" 15

# 7. Concrete activation-patching case studies, figures & full validation
bash scripts/run_slurm_job.sh scripts/case_studies.sbatch "Case studies" 10
MPLCONFIGDIR=/tmp/mpl_cache .venv/bin/python -u src/make_figures.py
.venv/bin/python -u src/validate_all.py
```

## Project Structure

- [`REPORT.md`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/mechanistic-interpretability-0605-agy/REPORT.md): Full scientific report, quantitative tables, figures, and 8 concrete step-by-step mechanistic case studies.
- [`src/non_neural_advisor.py`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/mechanistic-interpretability-0605-agy/src/non_neural_advisor.py): Standalone zero-PyTorch advisor (`predict`, `predict_feature_effect`, `classify_diagnostic_probe`).
- [`results/rulebook.json`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/mechanistic-interpretability-0605-agy/results/rulebook.json): 54 compact human-readable strategic rules, card/relic/upgrade tier sheets, and verified feature effect weights (136.7 KB).
- [`results/mechanistic_features.json`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/mechanistic-interpretability-0605-agy/results/mechanistic_features.json): 18 causally verified 384-d residual-stream concept directions spanning all 6 characters.
- `src/`: Frame builder, stratified state/probe generator, GPU harvesting, TopK SAE / Skip Transcoder / Crosscoder & live steering, `agy` verbalizer, 5-iteration distiller, case-study patcher, figure renderer, and protocol validator.
- `figures/`: 5 publication-grade figures (`.pdf` + 300 dpi `.png` + `figures/data/*.json`).
- `dsi-slurm-artifacts/`: Complete Slurm logs and `job.json` accounting bundles for every submitted job.

<!-- neurico:hf-dataset:start -->
## Data on Hugging Face

Data produced by this research is published on Hugging Face: [ChicagoHAI/mechanistic-interpretability-0605-agy](https://huggingface.co/datasets/ChicagoHAI/mechanistic-interpretability-0605-agy)
<!-- neurico:hf-dataset:end -->
