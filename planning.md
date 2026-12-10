# Research Plan: Mechanistic Interpretability for Strategic Hypothesis Generation in Superhuman Slay the Spire 2 RL Agents (SpireNet)

## Motivation & Novelty Assessment

### Why This Research Matters
Superhuman reinforcement learning (RL) agents such as **SpireNet** (~91.83% Ascension-10 win rate across all six *Slay the Spire 2* characters vs. ~12–15% voluntary human baselines) routinely make strategic decisions that appear counter-intuitive or "absurd" to expert human players—such as skipping high-rated cards, healing instead of smithing at seemingly comfortable HP, ignoring entire archetypes (e.g., Silent's Shiv drafting despite 96.8% supplied-deck combat mastery), or pricing shop removals and relics far outside standard heuristics. Turning these opaque 19M–28M parameter Entity Transformers into **causally verified, human-readable, executable strategic knowledge** bridges the human–AI knowledge gap in imperfect-information sequential decision making and simultaneously protects practitioners from blindly imitating RL training artifacts (such as `DOLLYS_MIRROR` polarity collapse or the `DECK_ENCHANT` neural blindspot).

### Gap in Existing Work
Based on `literature_review.md`, three critical gaps remain unaddressed:
1. **No mechanistic interpretability on imperfect-information deckbuilding RL agents**: Prior game-model MI (`AlphaZero` probes by McGrath et al. 2022 and Schut et al. 2023; `Lc0` look-ahead circuits by Jenner et al. 2024; `Othello/Chess` SAEs by Karvonen et al. 2024) focuses exclusively on perfect-information board games. SpireNet's permutation-equivariant Entity Transformer with dynamic card/relic/option sets, FiLM conditioning, and 51-bin HL-Gauss distributional critic has never been mechanistically dissected.
2. **Correlational vs. causally verified hypothesis generation**: `HypotheSAEs` (Movva et al., 2025) extracts verbalized hypotheses from static embeddings purely correlationally, while `PPL-TSC` (Xie et al., 2026) and `spire-advisor` PR #20 perform black-box behavioral distillation over hand-picked features. Neither verifies that extracted strategic concepts **causally mediate** the policy's internal residual stream (`blocks[l]`) logits and win-probability head ($P(\text{Win})$, HL-Gauss $V$).
3. **No principled separation of superhuman strategy from RL artifacts**: Concurrent STS2 RL papers (`SpireNet` arXiv:2612.14299; `SpireZero` arXiv:2611.37737) reveal that high-WR RL agents harbor severe localized blindspots (`DECK_ENCHANT`, `DOLLYS_MIRROR`, abandoned-synergy traps). Existing interpretability pipelines cannot automatically distinguish monotonically emerging superhuman principles from persistent or inverted RL bugs.

### Our Novel Contribution
We build and validate an end-to-end **Mechanistic Hypothesis Generation & Non-Neural Distillation** pipeline on all six SpireNet `v2.2` characters and four developmental generations (`v1.1` 4M -> `v2.0` -> `v2.1` 19M -> `v2.2` 20M–28M/12L) without requiring Steam or proprietary `sts2.dll`:
1. **Entity-Level Sparse Decomposition + Causal Residual Steering**: We train TopK Sparse Autoencoders (with `auxk` dead-latent loss) and Skip Transcoders on SpireNet's mid-to-late residual streams (`blocks[l]`), extract cross-entity attention and card/relic embedding axes, verbalize top predictive features via the local `agy` CLI, and verify every exported concept direction live via forward-hook steering against matched-norm orthogonal random controls.
2. **Multi-Generation Developmental Diffing & Artifact Discrimination**: We track concept emergence across `v1.1 -> v2.0 -> v2.1 -> v2.2` via BatchTopK Sparse Crosscoders / directional projections and build a zero-PyTorch diagnostic probe classifier (`classify_diagnostic_probe`) that accurately separates genuine late-emerging strategic principles from mechanistic RL artifacts (`DOLLYS_MIRROR` polarity collapse, `DECK_ENCHANT` enchantment blindness, and context-invariant failure modes).
3. **Standalone Zero-PyTorch Non-Neural Strategic Advisor**: Across 5 AutoResearch iterations, we distill the mechanistically discovered concepts and catalog-grounded interaction rules into a compact, readable, zero-PyTorch Python advisor (`src/non_neural_advisor.py`) backed by `results/rulebook.json` ($\le 120$ named rules, no numeric arrays $> 64$ elements) that outperforms static human heuristics, black-box entity ablation, and hand-crafted additive baselines on held-out **Counter-Intuitive ("Absurd-Looking")** decision states.

### Experiment Justification
- **Experiment 1 (Stratified Counterfactual STS2 State Suite & Multi-Gen Inference)**: Needed to generate >=24,000 rules-valid states across all 6 characters (`SILENT`, `IRONCLAD`, `DEFECT`, `REGENT`, `NECROBINDER`, `FOOL`), 4 primary decision screens (`CARD_REWARD`, `SHOP`, `REST`, `DECK_UPGRADE`), plus `DECK_ENCHANT`, `DOLLYS_MIRROR`, `DECK_REMOVAL`, `DECK_TRANSFORM`, and `random_ban_input` counterfactuals, isolating the Counter-Intuitive Subset where SpireNet `v2.2` strongly disagrees with `baselines/static_heuristic_advisor.py`.
- **Experiment 2 (Mechanistic Decomposition: Embeddings, TopK SAEs, Skip Transcoders & Attention Circuits)**: Needed to uncover sparse, monosemantic internal representations inside `m.net.blocks[l]` that predict counter-intuitive choices and $P(\text{Win})$ far better than raw residual channels or PCA.
- **Experiment 3 (Live Causal Faithfulness Verification via Residual-Stream Steering & Patching)**: Needed to prove that the exported concept directions in `results/mechanistic_features.json` causally drive SpireNet's logits and $P(\text{Win})$ far above matched-norm orthogonal random controls and align directionally with `predict_feature_effect(feature_id, state)`.
- **Experiment 4 (Developmental Emergence & Artifact Recovery across `v1.1 -> v2.2`)**: Needed to quantify monotonic emergence of genuine principles vs. static/inverted signatures of `DECK_ENCHANT` blindness and `DOLLYS_MIRROR` polarity collapse, training and validating `classify_diagnostic_probe(probe)`.
- **Experiment 5 (5-Iteration AutoResearch Non-Neural Distillation & Ablation Study)**: Needed to systematically improve `src/non_neural_advisor.py` and `results/rulebook.json` across 5 iterations (from static baseline -> catalog additive -> mechanistic SAE/embedding card & relic valuation -> context/synergy interaction rules -> `agy`-verbalized + calibrated compact rulebook), demonstrating statistically significant gains (paired bootstrap $p < 0.05$) over all baselines.

---

## Direction Budget (Top 3 Kept, 3 Pruned)

Carried forward and refined from `STATE.md`:
1. **[KEEP #1 — 20/20] Entity-Level TopK SAE & Skip-Transcoder Decomposition + `agy` Verbalization + Live Residual-Stream Causal Steering/Patching**
2. **[KEEP #2 — 19/20] Developmental Checkpoint Diffing (`v1.1 -> v2.0 -> v2.1 -> v2.2`) & Diagnostic Artifact Discrimination (`DOLLYS_MIRROR`, `DECK_ENCHANT`)**
3. **[KEEP #3 — 18/20] Mechanistically-Grounded Zero-PyTorch Non-Neural Advisor (`src/non_neural_advisor.py` + `results/rulebook.json`) & 5-Iteration Counter-Intuitive Fidelity Optimization**
- *Pruned*: (4) Closed-loop live `sts2.dll` rollouts (DLL unavailable), (5) Standard vs. Dread `.pt` diffing (no public Dread `.pt` checkpoints released; replaced by 4-generation Standard ladder + `random_ban_input` counterfactuals), (6) Live human grandmaster study (infeasible in automated run; replaced by held-out counter-intuitive fidelity vs. human `removal-ratings.json` baseline).

---

## Research Question & Hypothesis Decomposition

**Research Question**: Can mechanistic interpretability (TopK SAEs, Skip Transcoders, embedding geometry, attention circuits, and multi-generation developmental diffing) combined with local `agy` verbalization extract compact, causally faithful, human-readable strategic concepts from superhuman SpireNet RL agents that (i) reproduce SpireNet's counter-intuitive decisions in a standalone zero-PyTorch advisor and (ii) cleanly distinguish genuine superhuman principles from RL artifacts?

**Testable Sub-Hypotheses**:
- **H1 (Counter-Intuitive Surrogate Fidelity)**: A compact zero-PyTorch non-neural advisor grounded in mechanistically extracted card/relic/context concepts achieves significantly higher Top-1 agreement and lower KL divergence vs. SpireNet `v2.2` on held-out counter-intuitive states than (a) `baselines/static_heuristic_advisor.py`, (b) black-box leave-one-out entity ablation, (c) hand-crafted additive regression, and (d) PCA/linear baselines (paired bootstrap $p < 0.05$).
- **H2 (Causal Faithfulness)**: Exported mechanistic residual-stream directions (`blocks[l]`, `d=384`) induce large, selective shifts in SpireNet `v2.2` action logits and $P(\text{Win})$ relative to matched-norm orthogonal random directions, with high directional alignment against `predict_feature_effect(feature_id, state)`.
- **H3 (Developmental Emergence & Artifact Separation)**: Genuine strategic principles strengthen monotonically with checkpoint A10 win rate from `v1.1` (4M) -> `v2.0` -> `v2.1` -> `v2.2`, whereas `DECK_ENCHANT` blindness (near-zero sensitivity to enchantment swaps) and `DOLLYS_MIRROR` collapse (selecting low-value/basic cards instead of best cards) exhibit distinctive artifact signatures recoverable by `classify_diagnostic_probe(probe)`.

---

## Proposed Methodology & Protocol Adherence

### Strict Protocol Conformance (`scoring/interface.md`)
We will produce the exact required files with exact signatures and constraints:
1. `src/non_neural_advisor.py`: Zero-PyTorch, deterministic, no forbidden imports (`torch`, `tensorflow`, `jax`, `onnxruntime`, `transformers`, `safetensors`, `sklearn.neural_network`, `pickle`, `joblib`, `marshal`), no binary weight loading, exposing:
   - `predict(state: dict) -> {"action_scores": list[float], "predicted_pwin": float}`
   - `predict_feature_effect(feature_id: str, state: dict) -> {"action_deltas": list[float], "pwin_delta": float}`
   - `classify_diagnostic_probe(probe: dict) -> {"label": "principle"|"artifact", "artifact_prob": float, "predicted_emergence_score": float}`
2. `results/rulebook.json`: $\le 512$ KB, `"version": "1.0"`, `"rules"` list with `1 <= len(rules) <= 120`, each rule containing `"rule_id"`, `"hypothesis"`, `"weight"`, `"character"`, `"screen"`, `"feature_id"`, plus compact human-readable symbolic parameters (**no numeric array anywhere in the JSON exceeding 64 elements**).
3. `results/mechanistic_features.json`: `"features"` list containing $\ge 18$ verified non-artifact (`"is_artifact": false`) residual-stream concept directions spanning all 6 characters (plus documented artifact directions with `"is_artifact": true`), each with valid `layer` (`0..11` for `DEFECT`, `0..7` for others), `token_scope` (`"global"`, `"decision"`, or `"all"`), and unit-norm `direction` of length `384`.

### Compute Execution Plan (DSI Slurm Native)
- All heavy PyTorch inference, activation harvesting, TopK SAE / Skip Transcoder / Crosscoder training, activation steering, and evaluation run on DSI Slurm GPU nodes (`--partition=general --account=general_group --gres=gpu:1 --chdir="$PWD"`).
- Every job writes its Slurm logs and `job.json` under `dsi-slurm-artifacts/<JOB_ID>/`.
- Step 1 (Smoke Job, ~2 min): Verify our pure-Python `state_dict -> OBS frame` encoder (`src/frame_builder.py`) across all 6 `v2.2` checkpoints + `v1.1/v2.0/v2.1` on all 8 screens (`CARD_REWARD`, `SHOP`, `REST`, `DECK_UPGRADE`, `DECK_ENCHANT`, `DECK_REMOVAL`, `DECK_TRANSFORM`, `DOLLYS_MIRROR`), verifying valid non-NaN logits, sensible policy shifts, and confirming `DOLLYS_MIRROR` collapse & `DECK_ENCHANT` blindness live!
- Step 2 (Benchmark & Activation Harvest Job, ~6–10 min): Generate 24,000 stratified states (4,000 per character across `CARD_REWARD`, `SHOP`, `REST`, `DECK_UPGRADE`, split 60/20/20 by deck archetype + seed hash with zero deck/combo leakage) + 1,800 diagnostic paired probes (`CARD_REWARD`, `SHOP`, `REST`, `DECK_UPGRADE`, `DECK_ENCHANT`, `DOLLYS_MIRROR`, `DECK_REMOVAL`, `DECK_TRANSFORM`, `random_ban_input`). Run all 6 `v2.2` checkpoints + developmental checkpoints (`v1.1`, `v2.0`, `v2.1`) to record logits, probs, $P(\text{Win})$, HL-Gauss $V$, and `blocks[l]` residual activations (`global`, `decision`, `all` mean). Isolate the Counter-Intuitive Subset (where `v2.2` top-1 disagrees with `baselines/static_heuristic_advisor.py` with high confidence).
- Step 3 (Mechanistic Decomposition & Steering Verification Job, ~8–12 min): Train TopK SAEs (`k=16/32`, `n_latents=1024/2048`, `auxk` loss) and Skip Transcoders on `blocks[l]` across all 6 characters, extract L1-selected counter-intuitive latents, attention head patterns, embedding geometry, and Sparse Crosscoder developmental trajectories (`v1.1 -> v2.2`). Select top causally active directions per character and run live forward-hook steering experiments against 8 matched-norm orthogonal random controls per feature to measure causal effect size, sufficiency, and alignment.
- Step 4 (5-Iteration AutoResearch Distillation & `agy` Verbalization Loop, ~10–15 min):
  - Iter 1: Static heuristic baseline (`baselines/static_heuristic_advisor.py`) + uncalibrated catalog additive baseline.
  - Iter 2: Mechanistic embedding & catalog-property rule extraction (card/relic value axes + upgrade deltas from `catalog.json` + character-specific biases like Silent Shiv suppression).
  - Iter 3: SAE-discovered nonlinear context & interaction rules (HP-ratio × floor × unupgraded-cards for `REST`, deck-size × act × archetype-balance × duplicate decay for `CARD_REWARD`, gold-economy × removal-bloat × relic-tier for `SHOP`, synergy-weighted upgrade value for `DECK_UPGRADE`).
  - Iter 4: Local `agy` CLI automated verbalization of top causally verified SAE latents and attention circuits into explicit named strategic rules + symbolic `predict_feature_effect` formulas aligned with live steering deltas + `classify_diagnostic_probe` trained on multi-gen emergence & artifact signatures.
  - Iter 5: Joint calibration, rule pruning to $\le 120$ crisp human-readable rules (enforcing $\le 64$-element array cap and $\le 512$ KB JSON), and comprehensive held-out validation + paired bootstrap significance tests + concrete case-study activation patching.
- Step 5 (Figures & Final Documentation): Generate publication-grade figures (JSON-backed, Okabe-Ito, 300 dpi PNG + vector PDF via `scientific-figures` rules), write `REPORT.md` (with 8 concrete step-by-step mechanistic case studies + standalone non-neural advisor documentation) and `README.md`, and run full protocol & reproducibility verification.

### Baselines & Statistical Analysis Plan
- **Baselines**: (1) `baselines/static_heuristic_advisor.py`, (2) Unconditional card/action prior, (3) Black-box leave-one-out entity ablation (PR #18 style), (4) Hand-crafted additive regression over basic features (PR #20 style), (5) PCA + linear probe surrogate, (6) Matched-norm orthogonal random steering directions (causal control).
- **Statistical Tests**: Paired bootstrap resampling ($B=2,000$, 95% CIs, two-sided $p < 0.05$) for Top-1 accuracy and KL divergence gains; Wilcoxon signed-rank / paired $t$-tests for steering effect vs. orthogonal random controls; Spearman $\rho$ for developmental emergence monotonicity; macro-F1 & AUROC for artifact vs. principle discrimination.

### Potential Challenges & Mitigations
- **Frame-encoding subtleties across screens**: Mitigated by inspecting exact `schema.py` / `tokenize.py` / `test_server.py` / `macro_obs_v1.py` / `enchant_select_v1.py` conventions and running a Slurm smoke test first that inspects SpireNet's actual output distributions on every screen.
- **Ambiguity in `scoring/interface.md` for `state` encoding**: For optional fields not in `state` (e.g., `act_id`, `relic` counters, `potions`, `map_nodes`), we use standard canonical defaults consistent with `test_server.py` (`act 1 -> OVERGROWTH`, `act 2 -> HIVE`, `act 3 -> GLORY`, ascension 10, solo seat 0) and verify that `SpireNet` produces sharp, realistic, context-sensitive policies on every screen.
- **Time budget (1 hour)**: SpireNet is 19M–28M params; batched GPU inference with `batch_size=128` processes ~2,000–4,000 frames/sec on A100/H100/L40S, keeping total Slurm GPU wall time well under 25 minutes.
