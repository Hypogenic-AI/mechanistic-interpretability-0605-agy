# Research State

- Current phase: `None`
- Pipeline completed: `True`

## Previous phases

resource_finder (succeeded), rule_maker (succeeded), experiment_runner (succeeded), scorer (succeeded)

## Current phase context

- Phase: `scorer`
- Status: `completed`
- Started: `2026-12-10T20:52:32.961062Z`

## Workspace check

- Root: `/net/spaces/scratch/chenhao/NeuriCo/workspaces/mechanistic-interpretability-0605-agy`
- Directory usable: `True`

## Output validation

- Valid: `True`
- Expected: `scoring/results.json`
- Missing: None
- Outside workspace: None

## Agent notes

<!-- NEURICO_AGENT_NOTES_START -->
### resource_finder
<!-- NEURICO_AGENT_NOTES_START:resource_finder -->
- **Phase Completed**: `resource_finder` (all deliverables verified on disk: `papers/` [16 PDFs + README], `datasets/` [20 SHA-256-verified SpireNet checkpoints across v1.1/v2.0/v2.1/v2.2 + 45-file arXiv 2612.14299 evidence archive + samples + `.gitignore` + README], `code/` [4 repos + README], `literature_review.md`, `resources.md`, `.venv/` + `pyproject.toml`, `.resource_finder_complete`).
- **Key Findings & Verified Infrastructure**:
  1. **Official SpireNet Paper & Archive Found**: Discovered Huang (Dec 2026, `papers/2612.14299_spirenet_sts2_rl.pdf`) and downloaded/verified its companion `datasets/spirenet-system-evidence/` (`verify_all.py --weights ../checkpoints/v2.2` passed 100%). Key domain clues: 91.83% aggregate A10 WR across 6 roles; Silent's Shiv-drafting suppression (0.65% organic Shiv end-decks vs. 33.25% at +4 logit steering with +0.60 pp WR and 96.8% supplied-deck combat WR); 31.3% Defect action flips when ablating localization text.
  2. **Pure-Python White-Box Execution Verified**: Smoke-tested `code/spire-advisor/server/infer.py:load_model` + `code/spire-advisor/vocab/` + `code/spire-advisor/server/tests/test_server.py:_pack_obs_frame` across 5 real checkpoints (`SILENT v2.2`, `REGENT v2.2` with `random_ban_input=True`, `DEFECT v2.2 12L`, `SILENT v2.1`, `IRONCLAD v2.0 4M`). Confirmed `m.net.blocks[l]` (`ln1`, `qkv`, `proj`, `ln2`, `ff1`, `ff2`, `film`) forward hooks capture `(B, T, d_model)` residual streams and causal steering cleanly alters policy logits, `P(Win)`, and 51-bin HL-Gauss `value` without needing `sts2.dll`.
  3. **Ground-Truth Artifact & Counterfactual Assets Ready**: All released `v2.1`/`v2.2` weights predate `enchant_select_v1`, so the `DECK_ENCHANT` neural blindspot is authentically present inside `v2.1`/`v2.2` (ground-truth mechanics documented in `code/spire-advisor/server/spire/enchant_select_v1.py`). `REGENT v2.1/v2.2` expose `random_ban_input=True`; all 6 `v2.2` models expose `plan_slots=1`; `code/spire-advisor/vocab/removal-ratings.json` provides 700 human-heuristic card ratings (0–5) for identifying counter-intuitive disagreements.
  4. **Honest Resource Constraints**: (a) No Dread-mode `.pt` weights have been publicly released by `YuuLuo/spirenet` yet (only Dread seed panels + 2 Silent Dread paired logs exist). (b) Proprietary `sts2.dll` is unavailable, so live C# `SpireHost` rollouts cannot run; all experimentation uses deterministic pure-Python counterfactual state suites + white-box forward/patching + `SpireNet-system-evidence`. (c) Login node is CPU-only (`torch 2.15.0+cu132` installed in `.venv`); use Slurm GPUs (`dsi-slurm-native`) for heavy SAE/Transcoder/Crosscoder training.

- **Direction Budget (6 Plausible Directions Scored; Top 3 Kept)**:
  Scoring scale 1–5 on `(Literature Evidence, Hypothesis Relevance, Info Gain, Feasibility) -> Total / 20`:
  1. **[KEEP #1 — 20/20] Entity-Level TopK SAE & Skip-Transcoder Decomposition + `agy` Verbalization + Causal Activation Patching/Steering** `(5, 5, 5, 5)`: Decompose SpireNet residual streams (`blocks[l]`) and MLPs (`ff1->ff2`) + cross-entity attention heads over counterfactual Card Reward, Shop, Removal, Regent `random_ban_input`, Silent Shiv-drafting, and Combat states; select predictive latents (HypotheSAEs `2502.04382`), verbalize with local `agy` CLI (`v1.5.28`), and verify causal mediation on logits, `P(Win)`, and 51-bin HL-Gauss `V` (Gao `2406.04093`, Paulo `2501.18823`, Jenner `2406.00877`).
  2. **[KEEP #2 — 19/20] Developmental Checkpoint Diffing (`v1.1 4M -> v2.0 -> v2.1 -> v2.2 12L`) via Sparse Crosscoders (Swap Readout / MAS) & Probes to Separate Genuine Strategy from RL Artifacts** `(5, 5, 5, 4)`: Track concept emergence across our 20 multi-generation checkpoints (Yu `2609.35210`, McGrath `2111.09259`), separating monotonically strengthening superhuman principles from ground-truth mechanistic artifacts (`DECK_ENCHANT` blindspot, `DOLLYS_MIRROR` anomalies, Silent Shiv drafting-vs-combat dissociation).
  3. **[KEEP #3 — 18/20] Mechanistically-Grounded Compact Decision Surrogates & Held-Out Disagreement Fidelity vs. Black-Box/Heuristic Baselines** `(4, 5, 4, 5)`: Crystallize causally verified SAE/Transcoder concepts into compact human-readable strategic rules / additive-interaction utility surrogates (PPL-TSC `2611.19951` + HypotheSAEs `2502.04382`), evaluating held-out action fidelity (ABF), KL, $R^2(V, P(\text{Win}))$, and counter-intuitive ("absurd-looking") disagreement prediction vs. `removal-ratings.json`, static rarity/synergy priors, input gradient saliency, and non-SAE PCA/linear baselines.
  4. **[PRUNED — 10/20] Closed-Loop Live STS2 Engine Rollouts & MCTS Concept Excavation**: `(4, 3, 2, 1)` — Pruned: requires licensed proprietary `sts2.dll` (absent); pure-Python `_pack_obs_frame` counterfactual benchmarks + `SpireNet-system-evidence` achieve deterministic white-box evaluation without the DLL.
  5. **[PRUNED — 9/20] Standard vs. Dread Weight Checkpoint Diffing**: `(3, 3, 2, 1)` — Pruned: verified no Dread `.pt` weights are publicly released in `YuuLuo/spirenet`; replaced by 4-generation Standard developmental ladder (`v1.1 -> v2.2`) + cross-character specialist & `G.GAME_MODE` counterfactuals.
  6. **[PRUNED — 9/20] Live Human Grandmaster Behavioral Transfer Study**: `(5, 2, 1, 1)` — Pruned: human-subject study infeasible in automated experimentation; replaced by automated AI-student teachability (distilling concept rules to 4M checkpoints / lightweight surrogates on held-out counter-intuitive states, following Schut et al. `2310.16410`) and comparison against `removal-ratings.json` + Spire Codex community stats.

- **Next Phase & Concrete Next Steps (`experiment_runner`)**:
  1. Build a reusable pure-Python counterfactual STS2 state generator (`src/state_bench.py`) wrapping `code/spire-advisor/server/tests/test_server.py:_pack_obs_frame` + `catalog.json` + `removal-ratings.json` + `mechanics.py` covering Card Reward, Shop, Removal, Regent `random_ban_input`, Silent Shiv vs. Poison, Combat micro, `DECK_ENCHANT` (22 enchantments), and `DOLLYS_MIRROR`.
  2. Collect batched residual/MLP/attention activations and outputs (`logits`, 51-bin HL-Gauss `V`, `P(Win)`) across `v1.1/v2.0/v2.1/v2.2` on Slurm GPU (`dsi-slurm-native`).
  3. Execute Top-3 directions in order: (D1) TopK SAE + Skip Transcoder + `agy` verbalization + causal patching/steering; (D2) Multi-generation Sparse Crosscoder Swap Readout + `DECK_ENCHANT`/`DOLLYS_MIRROR` artifact recovery; (D3) Compact causal-concept surrogate vs. `removal-ratings.json`, gradient saliency, PCA/linear, and black-box rule baselines on held-out "absurd-looking" disagreement states.
<!-- NEURICO_AGENT_NOTES_END:resource_finder -->

### rule_maker
<!-- NEURICO_AGENT_NOTES_START:rule_maker -->
Update this section at the end of the `rule_maker` phase.
<!-- NEURICO_AGENT_NOTES_END:rule_maker -->

### experiment_runner
<!-- NEURICO_AGENT_NOTES_START:experiment_runner -->
- **Current Phase**: ALL PHASES (0-6) COMPLETED & VALIDATED.
- **Completed Deliverables & Verified Artifacts**:
  - Protocol artifacts (`scoring/interface.md`, audited 100% by `src/validate_all.py`):
    1. `src/non_neural_advisor.py`: Pure Python stdlib (`__future__`, `json`, `math`, `pathlib`, `re`, `typing`), zero PyTorch / binary weights, deterministic, exposes `predict`, `predict_feature_effect`, `classify_diagnostic_probe`.
    2. `results/rulebook.json`: 136,688 bytes (<= 512 KB), 54 human-readable rules (<= 120), max numeric array length 24 (<= 64).
    3. `results/mechanistic_features.json`: 18 distinct non-artifact (`is_artifact=false`) 384-d unit-norm residual directions spanning all 6 characters, verbalized via local `agy` CLI (`results/verbalized_hypotheses.json`) and live-steered on GPU against 8x matched-norm orthogonal random controls (`results/mechanistic_decomp_summary.json`).
  - Internal held-out benchmark results (`results/autoresearch_iterations.json`, `results/harvest_and_baselines.json`, `results/concrete_case_studies.json`, `results/metrics.json`):
    - Held-out Overall Top-1 Acc = 69.85%, KL = 0.4466; Counter-Intuitive Top-1 Acc = 64.82%, KL = 0.5720 (paired bootstrap $p < 0.0005$ vs. Static Heuristic CI Acc 0.0% / KL 1.5372 and Iter 1 Additive CI Acc 26.54% / KL 1.0848).
    - All 18/18 SAE concept directions significant under live steering ($p \le 1.9 \times 10^{-17}$, logit ratio 1.44x–10.81x, $P(\text{Win})$ ratio up to 27.55x).
    - Diagnostic probe classifier: 1.000 macro-F1, 1.000 AUROC, 1.000 artifact recall, empirical emergence Spearman $\rho = 0.7772$ on 204 held-out probes (recovering exact `DECK_ENCHANT` 0.000000 blindness & `DOLLYS_MIRROR` vs `DECK_REMOVAL` $r = +0.91\text{–}+0.99$ polarity collapse across 5/6 roles).
  - Figures & Documentation: 5 dual PDF/PNG publication figures (`figures/fig1..5.{pdf,png}` + `figures/data/*.json`, visually inspected), comprehensive `REPORT.md` (with 8 concrete mechanistic case studies + Slurm job ledger), and `README.md`.
  - Slurm hygiene: All 11 jobs logged under `dsi-slurm-artifacts/<JOB_ID>/job.json`; `squeue -u $USER` verified empty.
<!-- NEURICO_AGENT_NOTES_END:experiment_runner -->

### scorer
<!-- NEURICO_AGENT_NOTES_START:scorer -->
Update this section at the end of the `scorer` phase.
<!-- NEURICO_AGENT_NOTES_END:scorer -->

<!-- NEURICO_AGENT_NOTES_END -->
