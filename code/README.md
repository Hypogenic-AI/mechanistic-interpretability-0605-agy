# Cloned Repositories

## 1. `code/spire-advisor` *(User-Specified — Primary Inference Runtime)*
- **URL**: https://github.com/YuuLuo/spire-advisor
- **Tag / Version**: `v1.8.0` (STS2 `v0.114.0`)
- **Purpose**: Pure-Python `SpireNet` inference stack supporting ALL checkpoint generations (`v1.0`/`v1.1` through `v2.2` 1207-control and `Calc6r6`), static vocabulary/catalog/localization tables, and human baseline `removal-ratings.json`.
- **Key Files**:
  - `server/infer.py`: `load_model(...)` checkpoint loader (auto-detects architecture, tokenizer config, reset flags, and loads EMA weights cleanly on CPU/CUDA), `LoadedModel.forward_batch_with_trunk(...)`.
  - `server/spire/model.py`: Full `SpireNet` Entity Transformer (`ids`, `static`, `type_emb`, `in_proj`, `link_own`, `link_rel`, `phi_var`, `phi_kid`, `cond_*`, `blocks[l]` with `ln1`/`qkv`/`proj`/`ln2`/`ff1`/`ff2`/`film`, additive pointer policy head, 51-bin HL-Gauss value head, `pwin_logit`, `floors_pred`, `hp_pred`, plus all 6 character specialist control modules).
  - `server/spire/tokenize.py`, `schema.py`, `proto.py`, `vocab.py`: Pure-Python binary frame parser, tokenizer, and batch collator.
  - `server/spire/enchant_select_v1.py`: Documents the exact `DECK_ENCHANT` neural blindspot across all 22 STS2 v0.114.0 enchantments (absent in `v2.1`/`v2.2`, giving a ground-truth artifact benchmark).
  - `server/tests/test_server.py`: Contains `_pack_obs_frame(...)`, a verified pure-Python programmatic binary frame builder supporting 20-, 27-, and 32-table (`Calc6r4`) observations for arbitrary counterfactual STS2 game states without `sts2.dll`!
  - `vocab/`: `vocab.json`, `catalog.json`, `fair-localization-eng.json`, `removal-ratings.json`, `v01131/`.
- **Verified Capabilities (Smoke-Tested in `.venv`)**:
  - Loaded `SILENT v2.2` (8L, 20.39M), `REGENT v2.2` (8L, 20.35M, `random_ban_input=True`), `DEFECT v2.2` (12L, 27.86M), `SILENT v2.1` (8L, 18.45M), and `IRONCLAD v2.0` (4L, 4.18M) on CPU with zero errors.
  - Tokenized programmatic `_pack_obs_frame` frames (`map_nodes >= 1` required in combat), ran full forward passes, registered PyTorch forward hooks on `m.net.blocks[l]` returning `(B, T, d_model)` residual streams, and verified causal activation steering modifies policy logits, `P(Win)`, and 51-bin HL-Gauss `value`.
- **Dependencies**: `torch>=2.2`, `numpy>=1.26` (already installed in `.venv` via `pyproject.toml`: `torch==2.15.0`, `numpy==2.5.5`).

## 2. `code/spirenet` *(User-Specified — Training Lineage, Configs, Ban Plans, Panels)*
- **URL**: https://github.com/YuuLuo/spirenet
- **Tag / Version**: `v2.2`
- **Purpose**: Official SpireNet training, evaluation, checkpoint migration, synthetic frame generation, and run-configuration repository.
- **Key Files**:
  - `docs/TRAINING.md`: Complete training architecture, PPO/GAE/HL-Gauss/ExIt/kickstart hyperparameters, and checkpoint lineage.
  - `models/manifest.json` & `models/SHA256SUMS`: Full `v2.1` checkpoint metadata & checksums (`v2.2` checksums are in `datasets/spirenet-system-evidence/release-v22.json`).
  - `py/spire/synth.py`: `FrameBuilder` and `FrameGen` for structured synthetic observations across all 12 decision kinds. (Note: `spirenet`'s `FrameGen` defaults to legacy 16-table frames; extend with `spire-advisor`'s `_pack_obs_frame` for 32-table `v2.2` parity.)
  - `py/spire/mechanics.py`, `random_ban.py`, `plans.py`, `removal.py`, `taste.py`: Mechanic groupings parsed from `catalog.json`, `random_ban_input` implementation, ban-plan definitions (e.g., Fool ban-melody), and card-removal/preference utilities.
  - `py/configs/runs/`, `py/configs/fool_ban_melody_v01140.json`, `py/configs/removal-ratings.json`.
  - `eval/panels/`: 18 JSON seed panels (1,000 seeds × dev/blind/dread × 6 characters).
- **Important Limitation**: `host/` requires a proprietary licensed copy of *Slay the Spire 2* `v0.114.0` (`sts2.dll`) to run live game simulations; therefore all automated experiments in this workspace use the verified pure-Python inference stack + programmatic counterfactual state suites + official `SpireNet-system-evidence` logs.

## 3. `code/hypothesaes` *(Reference Baseline Implementation)*
- **URL**: https://github.com/rmovva/HypotheSAEs (shallow clone)
- **Paper**: Movva et al., ICML 2025 (`papers/2502.04382_movva_hypothesaes.pdf`)
- **Purpose**: Reference PyTorch implementation of TopK SAE with dead-latent auxiliary loss (`auxk`), L1-regularized predictive neuron selection (Lasso / logistic regression), LLM natural-language concept verbalization using hard negatives, and held-out F1 fidelity scoring.
- **Key Files**: `hypothesaes/` (SAE training, neuron selection, interpretation & evaluation utilities).

## 4. `code/ppl-tsc` *(Reference Baseline Implementation)*
- **URL**: https://github.com/ForrestXie9/PPL-TSC (shallow clone)
- **Paper**: Xie et al., NeurIPS 2026 (`papers/2611.19951_xie_programmatic_policies_drl.pdf`)
- **Purpose**: Reference implementation of LLM-guided evolutionary programmatic policy distillation (`generate -> review -> calibrate -> evaluate`) for distilling compact, human-readable utility functions from black-box DRL teachers.
- **Key Files**: `src/` (evolutionary program generator, semantic/syntactic reviewer, calibrator, behavioral fidelity evaluator).
