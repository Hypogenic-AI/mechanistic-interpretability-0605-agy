# Downloaded Datasets & Model Checkpoints

This directory contains all downloaded datasets, multi-generation SpireNet EMA checkpoints, and official evaluation evidence archives for the research project. Large binary data and `.pt` checkpoints are excluded from git via `datasets/.gitignore`; small reference samples live in `datasets/samples/`.

---

## Dataset 1: Multi-Generation SpireNet EMA Checkpoints (`datasets/checkpoints/`)

### Overview
- **Source**: [YuuLuo/spirenet GitHub Releases](https://github.com/YuuLuo/spirenet/releases) (`v1.1`, `v2.0`, `v2.1`, `v2.2`)
- **Size**: 20 `.pt` files (~1.47 GB total)
- **Format**: PyTorch slimmed EMA checkpoints (`weights_only=True` safe; contains `ema`, `extra.model_config`, `extra.tokenizer_config`, `extra.actor_reset_flags`, `config`)
- **Task**: White-box mechanistic interpretability (SAE/Transcoder/Crosscoder decomposition, probing, attention circuits, activation patching, developmental checkpoint diffing)
- **License**: MIT (`YuuLuo/spirenet`)

### Inventory (20 Verified Checkpoints)

| Release | Character | File | Params | Arch (`d, L, H`) | Value Head | Special Flags | A10 Win Rate |
|---|---|---|---:|---|---:|---|---:|
| `v2.2` | Defect | `v2.2/DEFECT-s48d12-h15-v104813-ema.pt` | 27.86M | `384, 12, 8` | 51-bin HL-Gauss | `defect_detail_v1`, `orb_control_v1`, `calc6_inputs`, `macro_obs_v1`, `plan=1` | **95.60%** |
| `v2.2` | Silent | `v2.2/SILENT-s59r4-h18-v244774-ema.pt` | 20.39M | `384, 8, 8` | 51-bin HL-Gauss | `silent_control_v1+v2`, `calc6_inputs`, `macro_obs_v1`, `plan=1` | **94.30%** |
| `v2.2` | Regent | `v2.2/REGENT-s58r4-h15-v64618-ema.pt` | 20.35M | `384, 8, 8` | 51-bin HL-Gauss | **`random_ban_input`**, `regent_control_v1`, `calc6_inputs`, `plan=1` | **93.40%** |
| `v2.2` | Necrobinder | `v2.2/NECROBINDER-s50r4-h12-v107696-ema.pt` | 20.40M | `384, 8, 8` | 51-bin HL-Gauss | `necro_control_v1+v2`, `calc6_inputs`, `macro_obs_v1`, `plan=1` | **92.10%** |
| `v2.2` | Ironclad | `v2.2/IRONCLAD-s49r4-h18-v97070-ema.pt` | 20.43M | `384, 8, 8` | 51-bin HL-Gauss | `ironclad_control_v1+v2`, `calc6_inputs`, `macro_obs_v1`, `plan=1` | **91.90%** |
| `v2.2` | Fool | `v2.2/FOOL-s44fr4-h15-v255133-ema.pt` | 20.43M | `384, 8, 8` | 51-bin HL-Gauss | `fool_control_v1`, `fool_mech`, `calc6_inputs`, `plan=1` | **83.70%** |
| `v2.1` | Defect | `v2.1/DEFECT-S48-v31332-ema.pt` | 19.02M | `384, 8, 8` | 51-bin HL-Gauss | `structured_obs`, `relic/class/tactical_mech` | **90.40%** |
| `v2.1` | Silent | `v2.1/SILENT-S35v3-v133333-ema.pt` | 18.45M | `384, 8, 8` | 51-bin HL-Gauss | `relic/class/tactical_mech` (`rf=795`) | **89.86%** |
| `v2.1` | Ironclad | `v2.1/IRONCLAD-S49-v41954-ema.pt` | 19.44M | `384, 8, 8` | 51-bin HL-Gauss | `public_inputs_v2`, `structured_obs`, `plan=1` | **87.60%** |
| `v2.1` | Regent | `v2.1/REGENT-S58-v8515-ema.pt` | 19.44M | `384, 8, 8` | 51-bin HL-Gauss | **`random_ban_input`**, `public_inputs_v2`, `structured_obs` | **86.80%** |
| `v2.1` | Necrobinder | `v2.1/NECROBINDER-S50-v43692-ema.pt` | 19.43M | `384, 8, 8` | 51-bin HL-Gauss | `public_inputs_v2`, `structured_obs` | **81.65%** |
| `v2.1` | Fool | `v2.1/FOOL-S44f-v186154-ema.pt` | 19.47M | `384, 8, 8` | 51-bin HL-Gauss | `fool_mech`, `public_inputs_v2`, `plan=1` | **72.60%** |
| `v2.0` | Ironclad | `v2.0/ironclad-4m-ema.pt` | 4.18M | `224, 4, 7` | Scalar | Base 4M teacher (v0.114.0) | ~74%+ |
| `v2.0` | Defect | `v2.0/defect-19m-ema.pt` | 18.45M | `384, 8, 8` | 51-bin HL-Gauss | Early 19M post-kickstart | ~87%+ |
| `v2.0` | Silent | `v2.0/silent-19m-ema.pt` | 18.45M | `384, 8, 8` | 51-bin HL-Gauss | Earlier 19M (`v126177`) | ~89% |
| `v2.0` | Fool | `v2.0/fool-19m-ema.pt` | 18.45M | `384, 8, 8` | 51-bin HL-Gauss | Post-rework 19M, `plan=1` | ~72% |
| `v1.1` | Defect | `v1.1/defect-4m-ema.pt` | 4.18M | `224, 4, 7` | Scalar | 4M teacher (v0.113.1 vocab) | **80.00%** |
| `v1.1` | Ironclad | `v1.1/ironclad-4m-ema.pt` | 4.18M | `224, 4, 7` | Scalar | 4M teacher (v0.113.1 vocab) | **74.10%** |
| `v1.1` | Silent | `v1.1/silent-19m-ema.pt` | 18.22M | `384, 8, 8` | Scalar | Early 19M (v0.113.1 vocab) | **85.40%** |
| `v1.1` | Fool | `v1.1/fool-19m-ema.pt` | 18.22M | `384, 8, 8` | Scalar | Pre-rework 19M (v0.113.1 vocab) | **71.50%** |

> **Important Note on Dread Weights & `DECK_ENCHANT`**:
> - `YuuLuo/spirenet` has **not publicly released Dread-mode `.pt` weights** as of `v2.2`.
> - None of the released `v2.1` or `v2.2` checkpoints include `enchant_select_v1` (introduced later in `Calc6r6` / `SpireAdvisor v1.8.0`), meaning the `DECK_ENCHANT` neural blindspot is authentically present inside `v2.1`/`v2.2` as a ground-truth artifact benchmark.

### Download Instructions
```bash
bash datasets/checkpoints/download.sh
```

### Loading Example (Pure Python, No `sts2.dll` Required)
```python
import sys, torch
from pathlib import Path
sys.path.insert(0, "code/spire-advisor/server")
from infer import load_model

m = load_model(
    Path("datasets/checkpoints/v2.2/SILENT-s59r4-h18-v244774-ema.pt"),
    device=torch.device("cpu"),  # or torch.device("cuda")
    vocab_dir=Path("code/spire-advisor/vocab"),
)
```
For `v1.1` checkpoints (game `v0.113.1`), pass `vocab_dir=Path("code/spire-advisor/vocab/v01131")`.

---

## Dataset 2: SpireNet System Evidence Archive (`datasets/spirenet-system-evidence/`)

### Overview
- **Source**: ArXiv ancillary archive for Huang (2026), `arXiv:2612.14299v1` (`https://arxiv.org/src/2612.14299v1/anc/SpireNet-system-evidence.zip`)
- **Size**: 45 files (0.59 MB compressed)
- **Format**: JSON, gzipped CSV/JSONL, and Python verification scripts (`verify_all.py`)
- **Key Contents**:
  - `release-v22.json`: Official SHA-256 checksums, parameter counts, and A10 win rates for all 6 `v2.2` weights.
  - `release-v22-episodes.csv.gz`: 6,000 paired seed-level outcomes (previous vs. v2.2 across all 6 roles).
  - `release-terminal-rooms.csv.gz`: Exact terminal room, act, and bosses defeated for all 6,000 runs (490 losses; 375 at bosses).
  - `decision-horizons.csv.gz`: Logged decision counts across 6,000 runs (5,274,585 total decisions; median 880/run).
  - `steering-counts.json`: Exact 15 Shiv-family cards, payoff/generator criteria, and +0/+2/+4/+6/+8 logit-steering outcomes over 2,000 Silent starts.
  - `accuracy-rewards.csv.gz`: Per-seed offer & pick counts for Silent `Accuracy` (~0.7% organic uptake).
  - `defect-localization-6000.csv.gz` & `event-text-pairs.json`: 6,000-seed paired Defect ablation of `fair-localization-eng.json` (31.3% runs flip initial event screen action).
  - `community-aggregate.json`: Spire Codex voluntary human upload stats on v0.114.0 (10,394 A10 runs, 11.8% win rate; 15.2% non-abandoned).
  - `input-package-pairs.jsonl.gz`: 11 paired feature-revision experiments (including 2 Silent Dread-mode pairs).

### Download & Verification Instructions
```bash
curl -fL -o datasets/spirenet-system-evidence.zip \
  https://arxiv.org/src/2612.14299v1/anc/SpireNet-system-evidence.zip
unzip -o datasets/spirenet-system-evidence.zip -d datasets/spirenet-system-evidence/
(cd datasets/spirenet-system-evidence && ../../.venv/bin/python -B verify_all.py --weights ../checkpoints/v2.2)
```
*(Verified: `All six release weight files matched the published SHA-256 digests.` and `All numerical checks passed.`)*

---

## Dataset 3: Static Game Catalog, Vocabulary, Localization, Human Priors & Seed Panels

Already staged inside the cloned repositories (verified intact):
- **`code/spire-advisor/vocab/vocab.json`** (103 KB): 57 entity/enum vocab categories for STS2 `v0.114.0` (`vocab_hash = 0x82D83FD5`), plus `v01131/` for `v1.1` checkpoints.
- **`code/spire-advisor/vocab/catalog.json`** (1.6 MB): 13 static entity catalogs (all cards, relics, potions, powers, monsters, enchantments, events, etc.; `catalog_hash = 0x94BE17D6`).
- **`code/spire-advisor/vocab/fair-localization-eng.json`** (637 KB): Complete English localization text used by SpireNet's mechanism encoders (`relic_mech`, `class_mech`, `tactical_mech`, `macro_obs_v1`, etc.).
- **`code/spire-advisor/vocab/removal-ratings.json`** (14 KB): Human-heuristic static card ratings (0–5 scale) across **700 STS2 cards** (`0: 61, 1: 7, 2: 89, 3: 369, 4: 142, 5: 32`) — primary human baseline for identifying "absurd-looking" counter-intuitive SpireNet disagreements!
- **`code/spirenet/eval/panels/`**: 18 JSON seed panels (1,000 seeds each for `dev`, `blind`, and `dread` across all 6 characters).

### Sample Data
Small inspection samples are saved in `datasets/samples/`:
- `datasets/samples/vocab_catalog_sample.json`
- `datasets/samples/release_v22_episodes_sample.csv`
