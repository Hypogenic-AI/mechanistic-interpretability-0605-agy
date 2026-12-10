# Resources Catalog

## Summary

This document catalogs all papers, datasets, model checkpoints, evidence archives, and code repositories gathered and verified for **Mechanistic Interpretability for Strategic Hypothesis Generation in Superhuman Slay the Spire 2 RL Agents (SpireNet)**.

- **Environment**: Isolated `uv` virtual environment at `.venv/` managed by `pyproject.toml` (`Python 3.12.16`, `torch 2.15.0+cu132`, `numpy 2.5.5`, `pypdf 7.3.1`, `requests 2.34.2`, `arxiv 4.1.1`, `httpx 0.29.0`). Local `agy` CLI verified at `/net/spaces/scratch/chenhao/bin/agy` (`v1.5.28`).
- **Hardware Note**: Login node is CPU-only (`473 GB` free disk on `/net/spaces`); GPU training/inference for large-scale SAE/Transcoder sweeps should be submitted via Slurm (`dsi-slurm-native` skill).

---

## Papers

Total papers downloaded: **16** (all verified uncorrupted PDFs in `papers/`, with 5 core papers deep-read via `pdf_chunker.py` into `papers/pages/`). See [papers/README.md](papers/README.md) for detailed annotations.

| # | Title | Authors | Year | File | Relevance / Role |
|---:|---|---|---:|---|---|
| 1 | SpireNet: Search-Free RL across Six Characters in STS2 | H. Huang | 2026 | `papers/2612.14299_spirenet_sts2_rl.pdf` | Official target agent paper (91.83% A10, Shiv steering, lineage) |
| 2 | Bridging the Human-AI Knowledge Gap: Concept Discovery & Transfer in AlphaZero *(user-specified)* | L. Schut et al. | 2023 | `papers/2310.16410_schut_alphazero_concept_discovery.pdf` | $(M-H)$ concept discovery, teachability & spectral novelty |
| 3 | Scaling and evaluating sparse autoencoders *(user-specified)* | L. Gao et al. | 2024 | `papers/2406.04093_gao_scaling_evaluating_saes.pdf` | TopK SAE, `auxk`, downstream loss & ablation sparsity metrics |
| 4 | Discovering Programmatic Policies from DRL Traffic Signal Controllers *(user-specified)* | L. Xie et al. | 2026 | `papers/2611.19951_xie_programmatic_policies_drl.pdf` | PPL-TSC: LLM programmatic utility distillation & ABF metric |
| 5 | Sparse Autoencoders for Hypothesis Generation (HypotheSAEs) | R. Movva et al. | 2025 | `papers/2502.04382_movva_hypothesaes.pdf` | Triangle inequality + TopK SAE -> L1 -> LLM hypothesis pipeline |
| 6 | Acquisition of Chess Knowledge in AlphaZero | T. McGrath et al. | 2022 | `papers/2111.09259_mcgrath_alphazero_chess_knowledge.pdf` | Linear probing & developmental emergence across RL checkpoints |
| 7 | Measuring Progress in Dictionary Learning with Board Game Models | A. Karvonen et al. | 2024 | `papers/2408.00113_karvonen_sae_board_game_models.pdf` | Ground-truth SAE catalog coverage & board reconstruction |
| 8 | Contrastive SAEs for Interpreting Planning of Chess-Playing Agents | Y. Poupart | 2024 | `papers/2406.04028_poupart_contrastive_sae_chess.pdf` | Contrastive SAEs for trajectory-level planning concepts |
| 9 | Evidence of Learned Look-Ahead in a Chess-Playing Neural Network | E. Jenner et al. | 2024 | `papers/2406.00877_jenner_learned_lookahead_chess.pdf` | Causal activation patching & attention circuits in search-free Lc0 |
| 10 | Transcoders Find Interpretable LLM Feature Circuits | J. Dunefsky et al. | 2024 | `papers/2406.11944_dunefsky_transcoders_feature_circuits.pdf` | MLP transcoders for input-invariant circuit factorization |
| 11 | Transcoders Beat Sparse Autoencoders for Interpretability | G. Paulo et al. | 2025 | `papers/2501.18823_paulo_transcoders_beat_saes.pdf` | Skip Transcoders Pareto-dominating SAEs on interp & absorption |
| 12 | Understanding On-Policy Distillation via Sparse Crosscoders | Z. Yu et al. | 2026 | `papers/2609.35210_yu_crosscoders_on_policy_distillation.pdf` | BatchTopK Sparse Crosscoders, Swap Readout & MAS checkpoint diffing |
| 13 | Sparse Feature Circuits: Discovering & Editing Causal Graphs | S. Marks et al. | 2024 | `papers/2403.19647_marks_sparse_feature_circuits.pdf` | Attribution patching over sparse features |
| 14 | Stop Regressing: Training Value Functions via Classification | J. Farebrother et al. | 2024 | `papers/2403.03950_farebrother_hlgauss_stop_regressing.pdf` | HL-Gauss categorical value head used in SpireNet v2.0–v2.2 |
| 15 | AlphaDefect: Expert-Level AI for Slay the Spire 2 | Q. Chen et al. | 2026 | `papers/2611.31076_alphadefect_sts2.pdf` | Concurrent STS2 PPO benchmark (62–80% A10) |
| 16 | What an RL agent relearns, retains & overlooks when patched (SpireZero) | D. Wang et al. | 2026 | `papers/2611.37737_spirezero_patched_world.pdf` | Concurrent 5M STS2 RL agent; documents multi-card synergy blindspots |

---

## Datasets & Checkpoints

Total dataset collections staged: **3** (gitignored via `datasets/.gitignore`, with reproducible `download.sh` and small inspection samples in `datasets/samples/`). See [datasets/README.md](datasets/README.md) for full schemas, checksums, and download/loading instructions.

| Name | Source | Size | Task / Role | Location | Verification Status |
|---|---|---|---|---|---|
| Multi-Gen SpireNet EMA Checkpoints (20 `.pt`) | `YuuLuo/spirenet` Releases (`v1.1`, `v2.0`, `v2.1`, `v2.2`) | 1.47 GB (20 files) | Target RL models across 4M -> 19M -> 28M/12L & all 6 roles | `datasets/checkpoints/{v1.1,v2.0,v2.1,v2.2}/` | **Verified**: SHA-256 bit-exact match; 5 models smoke-tested end-to-end with forward passes & residual hooks |
| SpireNet System Evidence Archive | `arXiv:2612.14299v1` ancillary ZIP | 0.59 MB (45 files) | 6,000-game outcomes, Shiv steering counts, Accuracy pick logs, Defect localization ablation, Spire Codex human stats | `datasets/spirenet-system-evidence/` | **Verified**: `verify_all.py --weights ../checkpoints/v2.2` passed 100% |
| Static Game Catalog, Vocab, Localization, Human Priors & Seed Panels | `code/spire-advisor/vocab/` & `code/spirenet/eval/panels/` | ~2.7 MB | 57 vocab categories, 13 static catalogs, English localization, **700 human `removal-ratings.json`**, 18×1000 seed panels | `code/spire-advisor/vocab/`, `code/spirenet/eval/panels/` | **Verified**: JSON schemas inspected & samples saved in `datasets/samples/` |

---

## Code Repositories

Total repositories cloned: **4** (2 mandatory user-specified + 2 high-value baseline implementations). See [code/README.md](code/README.md) for detailed file maps and verified usage.

| Name | URL | Purpose | Location | Notes |
|---|---|---|---|---|
| `spire-advisor` *(user-specified)* | https://github.com/YuuLuo/spire-advisor | Latest pure-Python SpireNet runtime (`v1.0`–`v2.2` + `Calc6r6`), `vocab/`, `removal-ratings.json`, `_pack_obs_frame` builder | `code/spire-advisor/` | **Primary runtime**: smoke-tested on 5 checkpoints across v2.0–v2.2 with causal steering hooks |
| `spirenet` *(user-specified)* | https://github.com/YuuLuo/spirenet | Training code, `docs/TRAINING.md`, `models/manifest.json`, `synth.py`, `mechanics.py`, `random_ban.py`, `plans.py`, `eval/panels/` | `code/spirenet/` | `host/` requires licensed `sts2.dll` (absent); all Python configs/analysis utilities usable directly |
| `hypothesaes` | https://github.com/rmovva/HypotheSAEs | TopK SAE + L1 feature selection + LLM verbalization + F1 fidelity reference implementation | `code/hypothesaes/` | Adapt SAE & hypothesis scoring loop to SpireNet activations + local `agy` CLI |
| `ppl-tsc` | https://github.com/ForrestXie9/PPL-TSC | Evolutionary LLM programmatic utility distillation (`Generate -> Review -> Calibrate -> Evaluate`) | `code/ppl-tsc/` | Adapt utility-program structure & ABF metric for compact SpireNet surrogate baselines |

---

## Resource Gathering Notes

### Search Strategy
1. Cloned both mandatory user-specified repositories (`YuuLuo/spire-advisor`, `YuuLuo/spirenet`) and queried GitHub Releases API to discover all 5 release tags (`v1.0`–`v2.2`).
2. Checked the paper-finder local service (`localhost:8000` not running), then systematically searched arXiv across 5 thematic queries (RL MI in games, SAEs in RL/games, Transcoders/Crosscoders, Auto-Interp/Hypothesis Generation, Slay the Spire 2 RL), uncovering the newly published official `SpireNet` paper (`2612.14299`) plus its arXiv ancillary archive (`SpireNet-system-evidence.zip`) and `HypotheSAEs` (`2502.04382`).
3. Deep-read all 3 user-specified papers + `SpireNet` (`2612.14299`) + `HypotheSAEs` (`2502.04382`) using `pdf_chunker.py`.

### Challenges Encountered & Honest Workarounds
1. **No Public Dread-Mode Checkpoints**: Verified from `code/spirenet/README.md` and GitHub releases that `YuuLuo/spirenet` has not yet released Dread `.pt` weights (only Dread seed panels and 2 Silent Dread paired logs in `input-package-pairs.jsonl.gz` exist). **Workaround**: Use the complete 4-generation Standard developmental ladder (`v1.1` 4M -> `v2.0` -> `v2.1` 19M -> `v2.2` 20M–28M/12L) across all 6 characters, plus `G.GAME_MODE` counterfactual toggling and `random_ban_input` / `plan_slots` counterfactuals.
2. **No Proprietary `sts2.dll` for Live Host Rollouts**: Running `SpireHost` requires a licensed game install. **Workaround**: Verified that `code/spire-advisor/server/infer.py` + `vocab/` + `_pack_obs_frame` runs 100% pure-Python inference on ALL `v1.1`–`v2.2` checkpoints, enabling deterministic, large-scale, semantically controlled counterfactual STS2 state datasets (Card Reward, Shop, Deck Removal, `DECK_ENCHANT`, `DOLLYS_MIRROR`, `random_ban_input`, Combat) with exact white-box residual/attention access.
3. **Cold NFS `import torch` Latency**: First cold load of `libtorch_cuda.so` from `/net/spaces` took ~2 min on the login node; subsequent loads are cached (`<1s`). Submit heavy SAE/Transcoder training jobs to GPU nodes via Slurm (`dsi-slurm-native`).

---

## Recommendations for Experiment Design

1. **Primary State & Activation Datasets**: Build a structured, multi-screen counterfactual STS2 benchmark suite via `_pack_obs_frame` + `catalog.json` + `mechanics.py` + `removal-ratings.json` spanning: (a) **Card Reward & Shop Drafting** (5,000+ diverse act/floor/HP/deck/relic states, explicitly oversampling high-disagreement states where SpireNet disagrees with `removal-ratings.json` or suppresses Shiv cards); (b) **Regent `random_ban_input` Counterfactuals** (paired identical states with card families banned vs. unbanned); (c) **Combat Tactical Micro** (lethal/block/poison/orb/scaling states); and (d) **Artifact Ground-Truth Probes** (`DECK_ENCHANT` across all 22 enchantments where `v2.1/v2.2` lack `enchant_select_v1`, plus `DOLLYS_MIRROR` deck-copy states).
2. **Baseline Methods**: (a) Human heuristic priors (`removal-ratings.json`, static rarity/cost/keyword rules); (b) Black-box input saliency / gradient × input attribution; (c) Non-SAE representation baselines (PCA + Ridge/Lasso, raw residual channels, supervised bottleneck); (d) Black-box programmatic surrogate (`PPL-TSC`-style without SAE features).
3. **Evaluation Metrics**:
   - **Predictive / Surrogate Fidelity**: Held-out Top-1 action agreement (ABF), KL divergence / cross-entropy vs. SpireNet logits, $R^2$ on HL-Gauss $V$ and $P(\text{Win})$, and accuracy specifically on **"absurd-looking" counter-intuitive disagreement states**.
   - **Mechanistic Causal Verification**: Activation-patching restoration score, feature-steering logit/win-rate shift ($\Delta\text{logit}, \Delta P(\text{Win}), \Delta V$), ablation effect sparsity $(L_1/L_2)^2$, and `random_ban_input` causal sensitivity.
   - **Principle vs. Artifact Separation**: Developmental monotonicity score (Spearman $\rho$ / Crosscoder Swap Readout MAS trajectory from `v1.1 4M -> v2.0 -> v2.1 -> v2.2` vs. A10 win rate) and ground-truth recovery of `DECK_ENCHANT` blindspot & `DOLLYS_MIRROR` anomalies.
4. **Code to Adapt/Reuse**: Start directly from `code/spire-advisor/server/infer.py` (`load_model`, `m.net.blocks[l]`), `code/spire-advisor/server/tests/test_server.py:_pack_obs_frame`, `code/spire-advisor/server/spire/enchant_select_v1.py` (ground-truth enchantment mechanics), `code/spirenet/py/spire/mechanics.py` (card archetype families), and `code/hypothesaes` (TopK SAE + L1 selection + LLM verbalization adapted to the local `agy` CLI).
