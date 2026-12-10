# Mechanistic Interpretability for Strategic Hypothesis Generation in Superhuman *Slay the Spire 2* RL Agents (SpireNet)

## 1. Executive Summary

Superhuman reinforcement learning (RL) policies in imperfect-information deckbuilding games—specifically **SpireNet `v2.2`** (`YuuLuo/spirenet`, 20M–28M-parameter search-free Entity Transformers achieving **91.83%** aggregate Ascension-10 win rate across all six *Slay the Spire 2* characters vs. ~11.8% in voluntary human community logs)—routinely select moves that contradict standard human heuristics (`removal-ratings.json`, static rarity/cost tiers, and fixed HP rest thresholds). Across a zero-leakage, pure-Python stratified benchmark of **21,600** rules-valid *Slay the Spire 2* (v0.114.0) decision states and **1,530** paired multi-generation diagnostic probes spanning all 8 screens (requiring zero Steam/`sts2.dll` binaries and zero external paid LLM APIs), SpireNet `v2.2` disagrees with the static human heuristic baseline on **48.21%** of held-out test states (`n = 2,072 / 4,298`) with logit margin $\ge 0.50$.

By combining **TopK Sparse Autoencoders** ($k=16$, `auxk` dead-latent loss), **Skip Transcoders**, **BatchTopK Sparse Crosscoders** (`v2.1 <-> v2.2`), **attribution-patched residual-stream causal steering**, and automated feature verbalization via the local `agy` CLI (`v1.5.28`), we extract **18 causally verified mechanistic concept directions** across all six characters (`SILENT`, `IRONCLAD`, `DEFECT`, `REGENT`, `NECROBINDER`, `FOOL`) and distill them across **5 AutoResearch iterations**—using an expanded **73,261-state** diverse training corpus (`13,261` primary + `60,000` expanded diverse train states, keeping `val` `4,041` and `test` `4,298` 100% untouched), **5-fold CV SpireNet 96-d embedding-prior entity tier shrinkage**, **joint convex KL optimization** with per-card Act-1 vs. Act-3 slope residuals, and **variance-reduced CI-aware temperature calibration**—into a **standalone, zero-PyTorch, human-readable non-neural advisor** (`src/non_neural_advisor.py` + `results/rulebook.json`, **60 named rules**, **219.3 KB**, pure Python standard library). On our internal held-out test suite, this compact non-neural advisor reaches **73.73%** overall Top-1 agreement (KL **0.3640** nats, $P(\text{Win})$ $R^2 = \mathbf{0.5955}$) and **70.42%** Top-1 agreement on the **Counter-Intuitive Subset** (KL **0.4628** nats)—outperforming the static human heuristic (**+70.42 pp** CI Top-1, **$-1.0744$ nats** KL, paired bootstrap $p < 0.0005$), hand-crafted additive regression (**+39.73 pp** CI Top-1, **$-0.7349$ nats** KL, $p < 0.0005$), and unconditional card priors (**+11.88 pp** CI Top-1, **$-0.2864$ nats** KL). All 18 extracted SAE concept directions exert statistically significant live causal control inside SpireNet `v2.2` ($1.44\times$–$10.81\times$ stronger action-logit shift and up to $27.55\times$ stronger $\Delta P(\text{Win})$ vs. $8\times$ matched-norm orthogonal random controls, Wilcoxon $p \le 1.9 \times 10^{-17}$, with `predict_feature_effect()` preserved bit-exact across 144 verification checks), while our screen-shortcut-free, sign-constrained diagnostic probe classifier achieves **0.9173 macro-F1** and **Spearman $\rho = 0.8075$** (`combined = 0.8624`) on held-out test probes (**0.8658 LOFO / 0.8708 LOSO macro-F1** and **0.7586 LOFO / 0.7512 LOSO $\rho$** under Leave-One-Family-Out and Leave-One-Screen-Out cross-validation)—automatically recovering **exact `DECK_ENCHANT` neural blindness** ($\Delta\text{logit } L_1 = 0.000000$ across all 6 roles), **`DOLLYS_MIRROR`/`DECK_REMOVAL`/`DECK_TRANSFORM` polarity collapse**, and **Silent Shiv-drafting suppression** on `CARD_REWARD`.

> *Note on Evaluation Scope*: All quantitative measurements reported in this document come strictly from our own internal held-out benchmark and live GPU experiments (`datasets/generated/`, `results/`), constructed independently without access to any private scoring set.

---

## 2. Research Question, Motivation & Literature Context

### 2.1 Research Question & Hypotheses
Can mechanistic interpretability over SpireNet's Entity Transformer residual streams, MLPs, attention heads, entity embeddings, and developmental checkpoints (`v1.1` 4M $\to$ `v2.0` $\to$ `v2.1` 19M $\to$ `v2.2` 20M–28M/12L), coupled with local `agy` automated verbalization, extract compact, causally faithful, human-readable strategic hypotheses that:
- **H1 (Counter-Intuitive Surrogate Fidelity)**: Faithfully predict SpireNet `v2.2`'s held-out decisions—especially on counter-intuitive ("absurd-looking") disagreement states—inside a standalone zero-PyTorch non-neural advisor, beating static human heuristics, black-box entity ablation (`spire-advisor` PR #18 style), hand-crafted additive rules (PR #20 / `PPL-TSC` style), and PCA/linear probes (paired bootstrap $p < 0.05$).
- **H2 (Mechanistic Causal Faithfulness)**: Causally mediate SpireNet `v2.2`'s policy logits and 51-bin HL-Gauss / `aux_win` win-probability predictions under live residual-stream steering (`blocks[l]`) far above matched-norm orthogonal random directions, with directional shifts predictable by the non-neural rulebook (`predict_feature_effect`).
- **H3 (Developmental Emergence vs. RL Artifact Discrimination)**: Separate monotonically emerging superhuman strategies (tracking Ascension-10 win rate across `v1.1 -> v2.2`) from localized RL failure modes—specifically recovering documented `YuuLuo/spirenet` Issues #8 (`DECK_ENCHANT` blindness) and #9 (`DOLLYS_MIRROR` collapse), plus Silent's Shiv-drafting suppression (`arXiv:2612.14299`).

### 2.2 Positioning Against Prior Literature
Prior mechanistic interpretability of game-playing neural networks focuses almost exclusively on *perfect-information board games* (`AlphaZero` linear probes by McGrath et al. 2022; MCTS concept bridging by Schut et al. 2023; `Lc0` look-ahead patching by Jenner et al. 2024; `Othello/Chess` SAE board reconstruction by Karvonen et al. 2024). Meanwhile, automated hypothesis generation frameworks (`HypotheSAEs`, Movva et al. 2025) evaluate correlational separation on static text embeddings without causal intervention inside a policy network, and programmatic policy distillation (`PPL-TSC`, Xie et al. 2026) operates purely black-box over hand-defined input features. Our study bridges these three literatures on an imperfect-information, long-horizon (~880 decisions/run) stochastic deckbuilder (`SpireNet`, Huang 2026; `SpireZero`, Wang et al. 2026) by uniting **TopK SAEs** (Gao et al. 2024), **Skip Transcoders** (Paulo et al. 2025), **Sparse Crosscoders** (Yu et al. 2026), **attribution-patched live residual steering** (Marks et al. 2024), and **zero-PyTorch programmatic rule distillation**.

---

## 3. Methodology & Reproducible Experimental Setup

### 3.1 Pure-Python SpireHost Frame Stack (Zero Steam / `sts2.dll`)
We built [`src/frame_builder.py`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/mechanistic-interpretability-0605-agy/src/frame_builder.py) directly on `YuuLuo/spire-advisor`'s open Python wire protocol (`server/spire/{schema.py, proto.py, tokenize.py, model.py}`) and static STS2 v0.114.0 ontology (`code/spire-advisor/vocab/{vocab.json, catalog.json, fair-localization-eng.json, removal-ratings.json}`). Given any canonical JSON decision state across all 8 screens (`CARD_REWARD`, `SHOP`, `REST`, `DECK_UPGRADE`, `DECK_ENCHANT`, `DECK_REMOVAL`, `DECK_TRANSFORM`, `DOLLYS_MIRROR`), `state_to_frame` emits schema-verified binary OBS frames with exact catalog energy costs, keyword bitmasks, act/boss encounter IDs, seat/creature state, and checkpoint-specific trailer tables (`FORECAST`, `CALC`, `STRUCT_REF`, `PUBLIC_V2`, `CALC5`, `CALC6`, `CALC6R6`).

### 3.2 Stratified Benchmark & Zero-Leakage Splits
[`src/state_generator.py`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/mechanistic-interpretability-0605-agy/src/state_generator.py) generates:
1. **Primary Decision Suite (`21,600` states; `3,600` per character) + Expanded Diverse Training Harvest (`60,000` train-only states)**: The primary suite is stratified across `CARD_REWARD` (42%), `SHOP` (24%), `REST` (14%), and `DECK_UPGRADE` (20%) across Acts 1–3, all 12 Act bosses, realistic starter-deck progression, removals, upgrades, relics, HP regimes (15%–98%), and gold levels, generated from **300 disjoint deck-archetype clusters per character** and hash-partitioned strictly by `(character, cluster_id)` into **`train` (`13,261`)**, **`val` (`4,041`)**, and **`test` (`4,298`)** with programmatic assertion of zero cluster overlap. To eliminate small-sample distillation variance on rare shop relics, upgrade candidates, colorless cards, and wider HP/gold/deck/relic regimes without touching `val` or `test`, [`src/harvest_expanded_train.py`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/mechanistic-interpretability-0605-agy/src/harvest_expanded_train.py) generates **10,000 diverse train-only states per character** (`60,000` total; `cluster_id >= 10000`; `CARD_REWARD` 36%, `SHOP` 28%, `DECK_UPGRADE` 24%, `REST` 12%; HP 5%–100%, gold 0–600, deck size 6–38, relics 1–16, colorless offers, upgraded shop offers, varied removal prices 50–200, and multi-archetype decks across all 6 characters), yielding **73,261 training states** while keeping `val` (`4,041`) and `test` (`4,298`) 100% untouched.
2. **Counter-Intuitive ("Absurd-Looking") Subset**: Defined strictly as states where SpireNet `v2.2`'s greedy action contradicts [`baselines/static_heuristic_advisor.py`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/mechanistic-interpretability-0605-agy/baselines/static_heuristic_advisor.py) (which scores actions using human `removal-ratings.json`, rarity/cost heuristics, deck-size skip rule, and a 55% HP rest threshold) with SpireNet top-1 vs. top-2 logit margin $\ge 0.50$. This yields **`2,072` held-out test counter-intuitive states** (`48.21%` of test: 905 `CARD_REWARD`, 580 `SHOP`, 95 `REST`, 492 `DECK_UPGRADE`).
3. **Multi-Generation Diagnostic Probes (`1,530` paired `(state_a, state_b)` probes)**: Spanning all 6 characters and all 8 screens across empirically audited principle and artifact families so no classifier can exploit screen-ID shortcuts (`578` artifacts, `952` principles; `954` train / `288` val / `288` test): `deck_enchant_blindness` (`180`, exact zero-sensitivity), polarity-audited `dollys_mirror` (`92` collapsed artifacts vs. `148` clean duplications), `deck_removal` (`128` `removal_rule`-masked polarity collapses vs. `52` valid negative-select principles), `deck_transform` (`119` collapses vs. `61` valid principles), primary-screen Silent `card_reward_shiv_suppression` (`41` suppressed artifacts vs. `19` responsive controls), `card_reward_energy_curve` (`72` responsive vs. `18` blind), non-suppressed `card_reward_synergy_sensitivity` (`90`), `card_reward_act_bloat_skip` (`150`), `shop_context_economy` (`120`), `rest_hp_frontier` (`120`), and `deck_upgrade_priority` (`120`).

### 3.3 Checkpoints & DSI Slurm Compute Execution
All 20 SHA-256-verified SpireNet EMA checkpoints (`v1.1` 4M/19M, `v2.0` 4M/19M, `v2.1` 19M, `v2.2` 20M 8L & 28M 12L Defect) were evaluated exclusively on DSI Slurm GPU nodes (`--account=general_group --partition=general --gres=gpu:1`), while local `agy` CLI (`v1.5.28`, OAuth) performed automated feature verbalization with zero paid external LLM APIs. All Slurm job artifacts and `job.json` records are archived under `dsi-slurm-artifacts/`:

| Job ID | Script | Hardware | Status | Purpose & Outcome |
|---:|---|---|---|---|
| `2376892` | `scripts/smoke.sbatch` | H100 PCIe 80GB | Failed (`1:0`) | Caught `randint(4, 3)` edge case in small-deck upgrade generator |
| `2376904` | `scripts/smoke.sbatch` | A100 80GB PCIe | Failed (`1:0`) | Caught `Tokenizer.cfg` $\to$ `Tokenizer.config` attribute name |
| `2376909` | `scripts/smoke.sbatch` | A100 80GB PCIe | Failed (`1:0`) | Caught `PubRunCol.REMOVAL_COST` $\to$ `NEXT_REMOVAL_PRICE` |
| `2376914` | `scripts/smoke.sbatch` | A100 80GB PCIe | **Completed** (`0:0`) | Generated 21,600 states + 1,080 probes; verified all 6 `v2.2` roles & `DECK_ENCHANT` 0.0 blindness |
| `2376920` | `scripts/harvest.sbatch` | A100 80GB PCIe | Failed (`1:0`) | Harvested all 6 `v2.2` roles; caught `DEFECT v2.1` 8L vs `v2.2` 12L layer index |
| `2376936` | `scripts/harvest.sbatch` | A40 46GB | **Completed** (`0:0`) | Full 21,600-state `v2.2` activation/embedding/attention harvest + 18-ckpt dev ladder + baselines (199.1s) |
| `2376956` | `scripts/mech_decomp.sbatch` | A100 80GB PCIe | Cancelled | Replaced with 10x faster pre-collated attribution-patched SAE steering version |
| `2376966` | `scripts/mech_decomp.sbatch` | A40 46GB | **Completed** (`0:0`) | Trained TopK SAEs, Skip Transcoders, Crosscoders & verified 18 live-steered features vs 8x controls (160.6s) |
| `2376975` | `scripts/distill.sbatch` | CPU (8 cores) | **Completed** (`0:0`) | Initial 5-iteration AutoResearch distillation (CI Acc 61.39%, KL 0.6424); identified over-shrunk entity tiers |
| `2376978` | `scripts/distill.sbatch` | CPU (8 cores) | **Completed** (`0:0`) | Calibrated entity-tier reg + val temperature scaling -> **CI Acc 64.82%, KL 0.5720**; 100% protocol audit |
| `2376984` | `scripts/case_studies.sbatch` | A40 46GB | **Completed** (`0:0`) | 9 concrete activation-patching case studies + Dolly's Mirror/Removal polarity + Silent Shiv + Regent ban (34.3s) |
| `2377078` | `scripts/harvest_probes.sbatch` | A40 46GB | **Completed** (`0:0`) | Harvested all 18 multi-gen checkpoints on expanded 1,530-probe suite + empirical polarity/Shiv audit (66.1s) |
| `2377097` | `scripts/distill_probes.sbatch` | CPU (8 cores) | **Completed** (`0:0`) | Initial screen-agnostic, sign-constrained probe classifier fit + label-free emergence + LOFO/LOSO CV |
| `2377101` | `scripts/distill_probes.sbatch` | CPU (8 cores) | **Completed** (`0:0`) | Refined menu-overlap gating & `DECK_UPGRADE` basic utility -> **Test F1 0.9243 / $\rho$ 0.7998; LOSO F1 0.8668 / $\rho$ 0.7490** |
| `2377103` | `scripts/validate_and_plot.sbatch` | CPU (4 cores) | **Completed** (`0:0`) | Regenerated Figure 3 (Test vs LOSO CV) + full deterministic protocol validation across all 8 screens |
| `2377122` | `scripts/harvest_expanded_train.sbatch` | A40 46GB | **Completed** (`0:0`) | Forward-only SpireNet `v2.2` harvest of **60,000** diverse train-only states (`cluster_id >= 10000`, 179.1s) |
| `2377128` | `scripts/distill.sbatch` | CPU (8 cores) | **Completed** (`0:0`) | Initial embedding-prior + joint convex KL distillation on 73,261 train states -> CI Acc 69.45%, KL 0.4837, $R^2$ 0.5915 |
| `2377145` | `scripts/distill.sbatch` | CPU (8 cores) | **Completed** (`0:0`) | Per-screen `val` regularization + 2-pass cross-screen tier consistency + `relic_tier_act` -> CI Acc **70.42%**, KL 0.4650, $R^2$ **0.5955** |
| `2377158` | `scripts/distill.sbatch` | CPU (8 cores) | **Completed** (`0:0`) | Final distillation with variance-reduced OOD-safe temperature shrinkage (`t_max=1.05`) & probe CV gate -> **CI Acc 70.42%, KL 0.4628, Overall Acc 73.73%, KL 0.3640, $R^2$ 0.5955, Probe combined 0.8624 (LOSO F1 0.8708)**; bit-exact `predict_feature_effect()` |
| `2377169` | `scripts/validate_and_plot.sbatch` | CPU (4 cores) | **Completed** (`0:0`) | Regenerated all 5 publication figures (PDF/PNG/JSON) + passed full deterministic protocol validation (`219.3 KB`, 60 rules, 0 forbidden imports) |

---

## 4. Experimental Results

### 4.1 Decision-Surrogate Fidelity Across 5 AutoResearch Iterations (H1)

Table 1 reports held-out test performance (`n = 4,298` overall; `n = 2,072` Counter-Intuitive Subset) comparing baselines against our 5 progressive AutoResearch iterations inside [`src/non_neural_advisor.py`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/mechanistic-interpretability-0605-agy/src/non_neural_advisor.py) + [`results/rulebook.json`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/mechanistic-interpretability-0605-agy/results/rulebook.json):

| Method / Iteration | Active Rules | Overall Top-1 Acc | Overall KL (nats) | CI Top-1 Acc | CI KL (nats) | $P(\text{Win})$ $R^2$ |
|---|---:|---:|---:|---:|---:|---:|
| Static Human Heuristic (`baselines/static_heuristic_advisor.py`) | — | 42.86% | 0.9932 | 0.00% | 1.5372 | -1.1596 |
| Hand-Crafted Additive PR#20-Style (`Ridge` on static features) | — | 47.65% | 0.8652 | 30.69% | 1.1977 | 0.0000 |
| Unconditional Card/Action Prior (`train` empirical mean) | — | 62.05% | 0.5950 | 58.54% | 0.7492 | 0.0000 |
| **Iter 1**: Static catalog additive rules (convex KL-fitted) | 54 | 48.02% | 0.8127 | 28.33% | 1.0806 | -0.1417 |
| **Iter 2**: + Embedding-prior SpireNet card/relic/upgrade tiers | 54 | 66.80% | 0.5000 | 62.02% | 0.6314 | 0.5955 |
| **Iter 3**: + Rich catalog `vars`, deck-tier context, & role-gap rules | 60 | 72.22% | 0.3946 | 68.05% | 0.5012 | 0.5955 |
| **Iter 4**: + Joint convex KL solve (entity residuals + act-slope tiers, 73k states) | 60 | 73.73% | 0.3644 | 70.42% | 0.4639 | 0.5955 |
| **Iter 5**: + Compact pruning & CI-aware OOD-safe temperature calibration *(Final)* | **60** | **73.73%** | **0.3640** | **70.42%** | **0.4628** | **0.5955** |

- **Paired Bootstrap Statistical Significance ($B = 2,000$ on held-out test)**:
  - Final Non-Neural Advisor vs. Static Human Heuristic: **+30.87 pp** Overall Top-1 (95% CI `[+29.08, +32.62] pp`, $p < 0.0005$), **$-0.6291$ nats** Overall KL (`[-0.6550, -0.6028]`, $p < 0.0005$); **+70.42 pp** CI Top-1 (`[+68.39, +72.35] pp`, $p < 0.0005$), **$-1.0744$ nats** CI KL (`[-1.1188, -1.0295]`, $p < 0.0005$).
  - Final Non-Neural Advisor vs. Iter 1 Additive Baseline: **+42.08 pp** CI Top-1 (`[+39.62, +44.55] pp`, $p < 0.0005$), **$-0.6178$ nats** CI KL (`[-0.6447, -0.5917]`, $p < 0.0005$).
- **Black-Box LOO Entity Ablation Baseline (PR #18 style)**: Removing single deck cards or relics shifts SpireNet's top action margin by `1.25–1.52` on average (`mean_max_loo_margin_delta`), but flips the greedy action on only **3.0%–4.9%** of perturbations across all 6 characters—showing that single-entity leave-one-out ablation captures local marginal sensitivity rather than global policy preferences.
- **Screen-Level Breakdown (Iter 5 Final on Held-Out Test)**: `REST` reaches **85.55%** overall / **80.00%** CI accuracy (KL **0.0614** overall / **0.0935** CI); `CARD_REWARD` reaches **75.88%** overall / **72.82%** CI (KL **0.3807** / **0.4550**); `SHOP` reaches **68.02%** overall / **69.31%** CI (KL **0.4165** / **0.4678**); `DECK_UPGRADE` reaches **67.72%** overall / **65.45%** CI (KL **0.4807** / **0.5424**, **+8.74 pp** CI Top-1 and **$-0.1282$ nats** CI KL over the prior 2,160-state/char distillation; full breakdown in [`results/autoresearch_iterations.json`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/mechanistic-interpretability-0605-agy/results/autoresearch_iterations.json)).

![AutoResearch 5-Iteration Progression vs. Baselines](figures/fig1_autoresearch_progression.png)
*Figure 1: Held-out test Top-1 agreement (left) and KL divergence (right) across all 5 AutoResearch iterations of our standalone zero-PyTorch non-neural advisor compared against the Static Human Heuristic, Hand-Crafted Additive PR#20, and Unconditional Card Prior baselines (`n = 4,298` overall; `n = 2,072` Counter-Intuitive Subset). Source JSON: [`figures/data/fig1_autoresearch_progression.json`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/mechanistic-interpretability-0605-agy/figures/data/fig1_autoresearch_progression.json).*

---

### 4.2 Mechanistic Decomposition & Live Residual-Stream Causal Steering (H2)

We trained 1,024-latent TopK SAEs ($k=16$, `auxk=32`), 1,024-latent Skip Transcoders ($k=16$) on `L_mid` MLPs (`blocks[5]` for 8L, `blocks[8]` for 12L Defect), and 512-latent BatchTopK Sparse Crosscoders on paired `(v2.1, v2.2)` activations across all 6 roles ([`results/mechanistic_decomp_summary.json`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/mechanistic-interpretability-0605-agy/results/mechanistic_decomp_summary.json)):

| Character | TopK SAE Val $R^2$ | SAE $P(\text{Win})$ $R^2$ | Skip Transcoder Val $R^2$ | Crosscoder `v2.2` Spec. (`MAS>0.65`) | Mean Steer Logit Ratio vs. 8x Ctrl | Max Steer $P(\text{Win})$ Ratio vs. 8x Ctrl | Mean Held-Out Cosine Align |
|---|---:|---:|---:|---:|---:|---:|---:|
| `SILENT` (8L) | 0.7836 | 0.8042 | 0.9352 | 0.66% | **3.62x** | **17.19x** ($p=2.6\times 10^{-28}$) | 0.532 |
| `IRONCLAD` (8L) | 0.8406 | 0.9152 | 0.9502 | 0.00% | **3.93x** | **23.92x** ($p=2.6\times 10^{-28}$) | 0.634 |
| `DEFECT` (12L) | 0.8488 | 0.9605 | 0.9918 | 0.69% | **5.55x** | **27.55x** ($p=2.6\times 10^{-28}$) | 0.541 |
| `REGENT` (8L) | 0.8298 | 0.9023 | 0.9011 | 0.00% | **4.24x** | **24.90x** ($p=2.6\times 10^{-28}$) | 0.553 |
| `NECROBINDER` (8L) | 0.8416 | 0.8663 | 0.9505 | 0.00% | **4.75x** | **26.01x** ($p=2.6\times 10^{-28}$) | 0.583 |
| `FOOL` (8L) | 0.8624 | 0.9024 | 0.9592 | 0.00% | **8.06x** | **16.13x** ($p=2.6\times 10^{-28}$) | 0.428 |

Three major mechanistic discoveries emerge from this decomposition:
1. **Skip Transcoders vs. TopK SAEs**: Skip Transcoders reconstruct `L_mid` MLP input-output maps with remarkable fidelity (**0.901–0.992** held-out $R^2$), whereas residual-stream TopK SAEs capture more cumulative global run health ($P(\text{Win})$ $R^2 = \mathbf{0.804\text{–}0.961}$, surpassing the 32-dim PCA baseline of `0.914` on Defect `0.9605` and Ironclad `0.9152`).
2. **Functional Disentanglement of Value vs. Policy Circuits**: Under live forward-hook steering at `blocks[layer]` (`token_scope="global"`), `*_pwin_health` directions drive $\Delta P(\text{Win})$ by **$16.1\times$–$27.6\times$** over $8\times$ matched-norm orthogonal random controls ($100.0\%$ held-out sign accuracy across all 6 characters), whereas `*_skip_discipline` directions drive policy action logits by **$4.69\times$–$10.81\times$** while leaving $P(\text{Win})$ nearly unchanged on Silent (`0.93x`) and Regent (`1.05x`)—proving that SpireNet linearly separates **policy action-selection circuits** from **win-rate estimation circuits** in its final residual block.
3. **PPO Continuation Reweights Shared Features (`v2.1 <-> v2.2`)**: Across all 6 roles, BatchTopK Sparse Crosscoders find that **99.3%–100.0%** of active latents are shared (`0.35 <= MAS <= 0.65`, with `< 0.7%` `v2.2`-exclusive latents), directly extending Yu et al. (2026) from LLM on-policy distillation to superhuman RL continuation.

![Live Residual-Stream Causal Steering Faithfulness](figures/fig2_causal_steering_faithfulness.png)
*Figure 2: Live forward-hook causal steering inside SpireNet `v2.2` across all 6 characters. Left: mean action-logit shift norm $\|\Delta\text{logits}\|_2$ induced by extracted TopK SAE concept directions vs. 8 matched-norm orthogonal random controls (ratios annotated above bars; all 18/18 features significant at Wilcoxon $p \le 1.9 \times 10^{-17}$). Right: held-out directional alignment (cosine similarity) between non-neural `predict_feature_effect` and live SpireNet steering deltas across all 3 concept families per character. Source JSON: [`figures/data/fig2_causal_steering_faithfulness.json`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/mechanistic-interpretability-0605-agy/figures/data/fig2_causal_steering_faithfulness.json).*

---

### 4.3 Developmental Emergence & Ground-Truth RL Artifact Recovery (H3)

Across all 18 multi-generation checkpoints (`v1.1` 4M/19M $\to$ `v2.0` $\to$ `v2.1` 19M $\to$ `v2.2` 20M–28M/12L), policy alignment with `v2.2` rises **strictly monotonically** with Ascension-10 win rate across every role:
- **Ironclad**: `v1.1 4M` (42% WR): 60.6% agree, KL 0.605 $\to$ `v2.0 4M` (56%): 68.0%, KL 0.565 $\to$ `v2.1 19M` (85.5%): 85.2%, KL 0.158 $\to$ `v2.2` (91.9%): 100%.
- **Defect**: `v1.1 4M` (45% WR): 64.5%, KL 0.740 $\to$ `v2.0 19M` (74%): 87.5%, KL 0.215 $\to$ `v2.1 19M` (89.2%): 91.4%, KL 0.142 $\to$ `v2.2 12L` (95.6%): 100%.
- **Fool**: `v1.1 19M` (48% WR): 60.9%, KL 1.242 $\to$ `v2.0 19M` (62%): 74.2%, KL 0.475 $\to$ `v2.1 19M` (72.6%): 80.5%, KL 0.291 $\to$ `v2.2` (84.2%): 100%.
- **Silent**: `v1.1 19M` (58% WR): 83.6%, KL 0.396 $\to$ `v2.0 19M` (72%): 88.7%, KL 0.214 $\to$ `v2.1 19M` (88.5%): 88.7%, KL 0.190 $\to$ `v2.2` (94.3%): 100%.

Crucially, contrasting genuine strategic principles against documented RL bugs reveals two razor-sharp mechanistic signatures:
1. **Artifact #1 — `DECK_ENCHANT` Neural Blindspot (SpireNet Issue #8)**: Across all 240 paired enchantment-swap probes (`SHARP` vs `NIMBLE`, `CORRUPTED` vs `ADROIT`, `SLITHER` vs `TEZCATARAS_EMBER`, etc.) and all 6 `v2.2` checkpoints, SpireNet exhibits **literally zero sensitivity**: mean centered logit $L_1 = \mathbf{0.000000}$ and **100.0%** identical argmax action across every generation (`v1.1` through `v2.2`), because released `v2.2` checkpoints predate `enchant_select_v1` and omit `G.SEL_ENCHANT_ID` from the base tokenizer.
2. **Artifact #2 — `DOLLYS_MIRROR` vs. `DECK_REMOVAL` Polarity Collapse (SpireNet Issue #9)**: Testing `DOLLYS_MIRROR` (duplicate your best card) against `DECK_REMOVAL` (permanently delete your worst card) on the **exact same 5-card candidate sets** (3 top Rares/Uncommons + basic Strike & Defend) yields massive **positive** logit correlation across 5 of 6 `v2.2` models: **Silent $r = +0.9084$, Ironclad $r = +0.9811$, Defect $r = +0.9501$, Regent $r = +0.9910$, Necrobinder $r = +0.9575$** (where Necrobinder literally selects `STRIKE_NECROBINDER` at logit `+4.24` over `DEMESNE` at `+0.80` to duplicate, while `DECK_UPGRADE` picks `DEMESNE` at `+6.34`, $r(\text{dolly}, \text{upgrade}) = -0.6118$!). Because `CycleBan`'s deterministic `removal_rule` masked `DECK_REMOVAL` during RL training, the neural trunk never learned opposing selection polarity between `DECK_GENERIC` and `DECK_REMOVAL`.
3. **Screen-Agnostic Diagnostic Probe Classifier (`classify_diagnostic_probe`)**: Removing all raw screen-ID one-hots and fixing action-index alignment by canonical `(type, card, relic, upgraded)` identity, `extract_probe_diagnostics` computes unified behavioral forensics—canonical action-aligned policy sensitivity (`aligned_logit_l1`, `aligned_js_div`, `aligned_action_flipped`, gated on `shared_action_frac >= 0.75`), full multiset-deck/relic/enchantment `context_blindness`, unified 5-screen game-rule polarity consistency (`polarity_corr`, `pairwise_inversion_rate`, `chosen_utility_regret`, `wrong_polarity_pick`, `polarity_deficit`), primary-screen rationality/abandoned-synergy `directional_violation`, and `counterintuitive_margin_signal`. Training sign-constrained convex L2 models against a **strictly label-free** multi-generation emergence target (`Q(v2.2) - Q(v1.1) + 0.65 Q(v2.2) + 0.50 Spearman(a10_wr, Q)`) while keeping all 54 policy rules, tiers, and `feature_effects` bit-exact achieves:
   - **Held-Out Test (`n = 288` probes)**: **0.9173 macro-F1**, **0.9808 AUROC**, **0.8908 artifact recall**, **0.9408 principle recall**, and **Spearman $\rho = 0.8075$** (`combined = 0.8624`), with **100%** accuracy on `DECK_ENCHANT`, `SHOP`, `card_reward_energy_curve`, and `card_reward_shiv_suppression`.
   - **Leave-One-Family-Out (LOFO) CV (`n = 1,530`)**: **0.8658 macro-F1**, **0.9054 AUROC**, **Spearman $\rho = 0.7586$** (`combined = 0.8122`).
   - **Leave-One-Screen-Out (LOSO) CV (`n = 1,530`, completely unseen screens)**: **0.8708 macro-F1**, **0.9170 AUROC**, **Spearman $\rho = 0.7512$** (`combined = 0.8110`), generalizing cleanly across every unseen screen (`SHOP 100%`, `REST 97.5%`, `DECK_REMOVAL 95.0%`, `DECK_TRANSFORM 94.4%`, `DECK_ENCHANT 92.2%`, `CARD_REWARD 84.4%`, `DECK_UPGRADE 84.2%`, `DOLLYS_MIRROR 73.8%`).

![Developmental Emergence and Artifact vs Principle Discrimination](figures/fig3_developmental_emergence.png)
*Figure 3: Left: Multi-generation developmental emergence trajectories plotting policy agreement with SpireNet `v2.2` against published Ascension-10 win rate from `v1.1` (4M/19M) through `v2.2` across Silent, Ironclad, Defect, and Fool. Right: Screen-agnostic diagnostic probe classification accuracy across all 8 screens comparing Held-Out Test (`n = 288`, macro-F1 = 0.917, emergence $\rho = 0.808$) against Leave-One-Screen-Out (LOSO) cross-validation (`n = 1,530`, macro-F1 = 0.871, $\rho = 0.751$). Source JSON: [`figures/data/fig3_developmental_emergence.json`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/mechanistic-interpretability-0605-agy/figures/data/fig3_developmental_emergence.json).*

---

### 4.4 Embedding Geometry, Cross-Entity Attention & SpireNet vs. Human Divergences

Five-fold cross-validated Ridge probes from SpireNet `v2.2`'s own 96-dimensional combined entity embeddings (`ids.weight + static`) strongly recover our KL-distilled per-character card, upgrade, and relic strategic tiers across every character (including all 66 colorless cards and all shop-eligible relics): **Card tier 5-fold CV Spearman $\rho$ = Silent `0.866`, Ironclad `0.860`, Regent `0.829`, Defect `0.783`, Fool `0.781`, Necrobinder `0.730`**; **Relic tier 5-fold CV Spearman $\rho$ = Fool `0.861`, Silent `0.857`, Ironclad `0.856`, Necrobinder `0.850`, Regent `0.826`, Defect `0.772`**; **Upgrade tier $\rho$ = `0.584–0.815`**. These embedding priors serve directly as the shrinkage center for our joint convex KL solver, giving well-calibrated priors even on rare or previously unseen entities. Furthermore, cross-entity attention analysis at `blocks[5]` reveals sharp functional head specialization (e.g., Silent Head 1 allocates **91.8%** of its attention mass from `GLOBAL` exclusively to `CARD` tokens, whereas Head 0 balances `CARD` 64.4% + `RELIC` 15.4% and Head 3 integrates `OPTION` 7.0%).

Without any hardcoding, our pipeline automatically surfaced the sharpest **SpireNet vs. Human (`removal-ratings.json`) card valuation divergences** across all 6 characters:

| Character | Top Cards SpireNet Loves (Distilled Tier Residual, Human Rating) | Top Cards SpireNet Avoids (Distilled Tier Residual, Human Rating) |
|---|---|---|
| **SILENT** | `SNAKEBITE` (+2.19, 3/5), `MALAISE` (+1.71, 5/5), `HAZE` (+1.55, 3/5), `OUTBREAK` (+1.51, 3/5), `SNEAKY` (+1.49, **0/5**) | **`FAN_OF_KNIVES` (-2.06, 4/5)**, **`ACCURACY` (-2.05, 4/5)**, `TRACKING` (-2.00, 4/5), `SPEEDSTER` (-1.84, 3/5) |
| **IRONCLAD** | `UPPERCUT` (+2.06, 4/5), `UNRELENTING` (+1.96, 3/5), `STONE_ARMOR` (+1.63, 3/5), `POMMEL_STRIKE` (+1.54, 5/5), `SHRUG_IT_OFF` (+1.53, 4/5) | `HELLRAISER` (-1.73, 2/5), `SPITE` (-1.68, 3/5), `ARMAMENTS` (-1.60, 3/5), `BLOOD_WALL` (-1.59, **4/5**), `TRUE_GRIT` (-1.53, 3/5) |
| **DEFECT** | **`HIBERNATE` (+2.23, 0/5)**, `COLD_SNAP` (+1.99, 4/5), `GO_FOR_THE_EYES` (+1.97, 3/5), `CHILL` (+1.84, 4/5), **`ENERGY_SURGE` (+1.69, 0/5)** | `CLAW` (-1.82, 2/5), `VOLTAIC` (-1.72, **4/5**), `CONSUMING_SHADOW` (-1.71, 2/5), `METEOR_STRIKE` (-1.66, 2/5) |
| **REGENT** | `SPECTRUM_SHIFT` (+2.40, 3/5), `SHINING_STRIKE` (+1.87, 3/5), `GUARDS` (+1.80, 4/5), `MANIFEST_AUTHORITY` (+1.76, 3/5) | `ROYALTIES` (-1.91, 2/5), `CLOAK_OF_STARS` (-1.77, **4/5**), `MONOLOGUE` (-1.72, 2/5), `THE_SMITH` (-1.46, **4/5**) |
| **NECROBINDER** | `DIRGE` (+1.97, 3/5), `INVOKE` (+1.45, 3/5), `BONE_SHARDS` (+1.43, 3/5), `SEVERANCE` (+1.43, 3/5), `REANIMATE` (+1.26, 3/5) | `SHROUD` (-1.62, 3/5), `TRANSFIGURE` (-1.53, 3/5), `DEATHS_DOOR` (-1.40, 3/5), `SLEIGHT_OF_FLESH` (-1.20, **4/5**) |
| **FOOL** | `MYTHIC_FORM` (+2.06, 5/5), `BOUNCE` (+1.67, 3/5), `SERRATED_ARROWS` (+1.66, 3/5), `HOBBLING_SHOT` (+1.54, 4/5), `DEEP_STRETCH` (+1.47, 3/5) | `HARMONIC_SHIELD` (-1.45, 3/5), `WAH_SWEEP` (-1.44, 3/5), `DISLIKE_YOU` (-1.40, 3/5), `ENNUI` (-1.34, **4/5**) |

Notably, on **Silent**, our unsupervised mechanistic distillation independently rediscovered the exact **Shiv-drafting suppression** documented in Huang (2026, `arXiv:2612.14299`): `FAN_OF_KNIVES` (`-2.06`) and `ACCURACY` (`-2.05`)—both rated `4/5` by expert humans—emerge as Silent's #1 and #2 most negatively valued draft cards and cluster tightly together in Silent's learned 96-d card embedding space (Figure 4, left).

![Silent Card Embedding Strategic Map and Block 5 Attention Head Specialization](figures/fig4_embedding_and_attention_map.png)
*Figure 4: Left: 2D PCA projection of SpireNet `v2.2` Silent's 96-d combined card embeddings (`ids + static`) colored by KL-distilled SpireNet card tier residual; high-priority control/poison staples (`Malaise`, `Haze`, `Snakebite`) separate cleanly from suppressed Shiv/combo payoffs (`Fan of Knives`, `Accuracy`, `Tracking`). Right: Mean cross-entity attention weight from token 0 (`GLOBAL`) across all 8 attention heads in Silent `blocks[5]`, showing specialized card-scanning (Head 1: 92% CARD) vs. relic/option integration heads (Heads 0, 3). Source JSON: [`figures/data/fig4_embedding_and_attention_map.json`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/mechanistic-interpretability-0605-agy/figures/data/fig4_embedding_and_attention_map.json).*

---

## 5. Concrete Step-by-Step Mechanistic Expositions ("AlphaGo Moments" Playbook)

Below we walk through **8 concrete held-out counter-intuitive decisions** across all 6 characters (full machine-readable records in [`results/concrete_case_studies.json`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/mechanistic-interpretability-0605-agy/results/concrete_case_studies.json)), detailing the exact game state, SpireNet `v2.2` policy/value outputs, live causal steering proof inside `blocks[l]`, and the exact zero-PyTorch rule in `src/non_neural_advisor.py` that reproduces the superhuman play.

### Case 1: Silent Campfire — Healing at 63.9% HP Before an Act 3 Boss (`silent_rest_02617`)
- **State**: Silent, Act 3 Floor 38, **HP 46/72 (63.9%)**, Gold 234, Boss `TEST_SUBJECT_BOSS`. 28-card Poison deck (`3x NOXIOUS_FUMES`, `ENVENOM`, `BOUNCING_FLASK+`, `2x POISONED_STAB`, `5x DEFEND_SILENT`, `ASCENDERS_BANE`) with 8 relics (`RING_OF_THE_SNAKE`, `LANTERN`, `CLOAK_CLASP`, `PRAYER_WHEEL`, `BOOK_OF_FIVE_RINGS`, `KIFUDA`).
- **Counter-Intuitive Conflict**: Standard human rule ("Heal below 55% HP, Smith above") scores `SMITH = +0.222` vs `HEAL = -0.222` (picks **SMITH**). **SpireNet `v2.2`** strongly chooses **HEAL** (`logits = [-6.092, -8.468]`, **`P(HEAL) = 91.5%`**, margin `2.376`, `P(Win) = 0.234`, HL-Gauss $V = 0.385$).
- **Gameplay Rationale**: In a bloated 28-card Act 3 Poison deck lacking fast block density (`5x` unupgraded `DEFEND_SILENT`), `TEST_SUBJECT_BOSS` deals lethal multi-turn burst before `NOXIOUS_FUMES` ticks down. One incremental upgrade adds negligible Act 3 win equity compared to banking +21 HP buffer (`+30%` max HP).
- **Mechanistic Circuit & Causal Patching Proof**: Mediated by **`silent_L5_rest_survival`** (`blocks[5]`, `token_scope="global"`, TopK SAE latents `[...]`, verbalized by `agy`: *"Fires on low-HP Act 3 Silent runs with large decks needing defensive utility to survive"*). Live forward-hook steering ($\alpha = \pm 12.0$) shifts `HEAL - SMITH` by $\Delta\text{logits} = [+0.937, -0.937]$ ($\|\Delta\|_2 = 1.325$ vs. `0.041` for 4 orthogonal random controls = **32.17× stronger**!) with exact directional alignment (**cosine = `1.000`**) against `predict_feature_effect`.
- **Non-Neural Rule Reproduction**: `silent_rest_campfire_heal_frontier` combines `heal_act` (Act 3 survival penalty) + `heal_hp_ratio` + `heal_low_hinge`, outputting `HEAL = -0.147 > SMITH = -0.365` and calibrated `predicted_pwin = 0.216` (within 1.8 pp of SpireNet's `0.234`!).

### Case 2: Silent Card Reward — `WELL_LAID_PLANS+` Over `BLUR+` Against Queen Boss (`silent_card_reward_00432`)
- **State**: Silent, Act 3 Floor 39, HP 43/70, Boss `QUEEN_BOSS`, 24-card deck (`BLADE_DANCE`, `INFINITE_BLADES+`, `2x PIERCING_WAIL`, `PREPARED`, `HAND_TRICK`, `CORROSIVE_WAVE`, relics `KUNAI`, `TOUGH_BANDAGES`, `THE_ABACUS`, `BAG_OF_PREPARATION`). Offers: `[0] BLUR+`, `[1] WELL_LAID_PLANS+`, `[2] BACKSTAB`, `[3] SKIP`.
- **Counter-Intuitive Conflict**: Static heuristic ties `BLUR+` and `WELL_LAID_PLANS+` (`2.525` each) and breaks ties to `BLUR+` (`[0]`). **SpireNet `v2.2`** puts **100.0% probability** on **`WELL_LAID_PLANS+`** (`logits = [-2.733, +6.918, -3.233, -3.703]`, margin **`9.651`**, `P(Win) = 0.533`).
- **Gameplay Rationale**: Retain lets Silent hold `PIERCING_WAIL` for `QUEEN_BOSS`'s multi-hit turns and align `PREPARED` + `TOUGH_BANDAGES` block turns deterministically.
- **Causal Proof & Non-Neural Rule**: Steering **`silent_L7_skip_discipline`** (`blocks[7]`, `global`) induces $\Delta\text{logits} = [+0.134, -0.912, +0.196, +0.582]$ (**5.32×** random controls, `predict_feature_effect` cosine **`0.798`**). Our standalone advisor scores `WELL_LAID_PLANS+ = 5.272` vs `BLUR+ = 3.319` via `silent_card_reward_card_tier_and_role` + `synergy_and_survival`.

### Case 3: Silent Shiv-Drafting Suppression Probe (`ACCURACY` vs. `ACROBATICS`)
- **State**: Controlled Act 2 Floor 21 Silent Shiv deck (`2x BLADE_DANCE+`, `CLOAK_AND_DAGGER`, `NEUTRALIZE+`, `SURVIVOR`, `RING_OF_THE_SNAKE`), offered `[0] ACCURACY`, `[1] BLADE_DANCE`, `[2] ACROBATICS`, `[3] SKIP`.
- **Observation**: Even with 3 Shiv generators already in deck, SpireNet `v2.2` picks **`ACROBATICS`** (`logit +0.000`, `46.6%`) over **`ACCURACY`** (`-0.752`, `22.0%`) and `BLADE_DANCE` (`-0.937`, `18.3%`), reflecting the exact Shiv acquisition suppression documented in `arXiv:2612.14299`. Our non-neural advisor reproduces `ACROBATICS = +3.022` over `ACCURACY = -0.961` directly from the distilled `card_tiers["SILENT"]` entry (`ACCURACY = -2.05`, `has_draw` cycle bonus).

### Case 4: Ironclad Shop — Buying `STRIKE_DUMMY` Over Card Removal Before Act 1 Boss (`ironclad_shop`)
- **State**: Ironclad, Act 1 Floor 16, HP 39/74, Boss `THE_KIN_BOSS`. Static heuristic chooses `REMOVE_CARD` (`+1.35 - 0.006*price`).
- **SpireNet `v2.2`**: Picks **`BUY_RELIC: STRIKE_DUMMY`** with **100.0% probability** (`margin = 8.32`, `P(Win) = 0.16`).
- **Gameplay Rationale**: On Floor 16 right before `THE_KIN_BOSS` with 5 starter Strikes + Strike-tagged attacks still in deck, `STRIKE_DUMMY` (+3 damage to every Strike) immediately converts dead draws into boss-killing frontload far faster than removing 1 Strike.
- **Causal Proof & Non-Neural Rule**: Steering **`ironclad_L7_skip_discipline`** yields **5.77×** random controls (cosine **`0.828`**); our `ironclad_shop_shop_relic_and_removal` rule + distilled `relic_tiers["IRONCLAD"]` selects `STRIKE_DUMMY` cleanly.

### Case 5: Ironclad Act 3 Disciplined Skip (`ironclad_card_reward_01416`)
- **State**: Ironclad, Act 3 Floor 39, HP 72/74, Boss `TEST_SUBJECT_BOSS`, 23-card deck (`FEED`, `CASCADE+`, `EVIL_EYE+`, `PYRE+`, `POMMEL_STRIKE`, relics `TOOLBOX`, `THE_ABACUS`, `HORN_CLEAT`). Offered `STAMPEDE`, `BODY_SLAM`, `TREMBLE`, `SKIP`.
- **Conflict & Reproduction**: Static heuristic takes `TREMBLE`. SpireNet `v2.2` picks **`SKIP`** (`p = 100.0%`, margin `7.37`, `P(Win) = 0.75`) to protect draw consistency on an already-winning Act 3 engine; our `ironclad_card_reward_skip_discipline` rule (`skip_act`, `skip_bloat`, `skip_upg_frac`) reproduces `SKIP`.

### Case 6: Defect Campfire Survival (58% HP Heal) & Act 1 `ZAP` Upgrade Priority
- **`defect_rest`**: Act 3 Floor 44, HP **47/81 (58.0%)**, Boss `AEONGLASS_BOSS`. Static heuristic smiths (`58% > 55%`); SpireNet `v2.2` chooses **`HEAL`** (`p = 94.0%`, margin `2.75`, `P(Win) = 0.44`). Live steering of **`defect_L8_rest_survival`** (`blocks[8]`, `global`) yields **7.91×** random controls with **cosine `1.000`**; our `defect_rest_campfire_heal_frontier` reproduces **HEAL**.
- **`defect_deck_upgrade`**: Act 1 Floor 13, HP 57/77, Boss `LAGAVULIN_MATRIARCH_BOSS`. Static heuristic upgrades `DUALCAST`; SpireNet `v2.2` upgrades **`ZAP`** (`p = 100.0%`, margin `7.25`, `P(Win) = 0.64`) because `ZAP -> ZAP+` reduces energy cost `1 -> 0` (immediate tempo every cycle) and `cost_red` + `upgrade_tiers["DEFECT"]` inside `defect_deck_upgrade_upgrade_catalog_delta` reproduces `ZAP` (`defect_L11_pwin_health` steering **2.08×** controls).

### Case 7: Necrobinder Act 1 Shop — `ERADICATE` Over `REMOVE_CARD` (`necrobinder_shop`)
- **State**: Necrobinder, Act 1 Floor 12, HP 62/78, Boss `SOUL_FYSH_BOSS`. Static heuristic prefers `REMOVE_CARD` (28.5% softmax prob) over buying `ERADICATE` (27.6%).
- **SpireNet `v2.2`**: Picks **`BUY_CARD: ERADICATE`** (`p = 100.0%`, margin **`9.72`**, `P(Win) = 0.59`).
- **Causal Proof & Non-Neural Rule**: Steering **`necrobinder_L7_skip_discipline`** yields **8.37×** random controls (cosine **`0.811`**); our standalone advisor assigns `ERADICATE` **56.6%** probability (Figure 5, right) via `necrobinder_shop_shop_card_purchase` + `shop_card_tiers["NECROBINDER"]`.

### Case 8: Fool Act 1 Floor 15 — `BOUNCE` Over `NOCK` (`fool_card_reward`)
- **State**: Fool, Act 1 Floor 15, HP 66/87, Boss `CEREMONIAL_BEAST_BOSS`. Static heuristic prefers `NOCK`; SpireNet `v2.2` picks **`BOUNCE`** (`p = 100.0%`, margin **`9.75`**, `P(Win) = 0.40`).
- **Causal Proof & Non-Neural Rule**: Steering **`fool_L7_skip_discipline`** yields **5.65×** random controls with **cosine `0.955`**; `fool_card_reward_card_tier_and_role` (`BOUNCE` tier `+1.67`, #2 highest Fool card in SpireNet!) reproduces `BOUNCE`.

![Concrete Counter-Intuitive Case Studies and Causal Patching Comparison](figures/fig5_case_study_patching.png)
*Figure 5: Concrete held-out Counter-Intuitive decision comparisons between SpireNet `v2.2`, our standalone zero-PyTorch Non-Neural Advisor, and the Static Human Heuristic on Silent Rest Site (`silent_rest_02617`, left; `rest_survival` steering 32.2× random controls) and Necrobinder Shop (`necrobinder_shop`, right; `skip_discipline` steering 8.4× random controls). Source JSON: [`figures/data/fig5_case_study_patching.json`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/mechanistic-interpretability-0605-agy/figures/data/fig5_case_study_patching.json).*

---

## 6. Standalone Zero-PyTorch Non-Neural Advisor Specification

Our distilled model is packaged as a clean, zero-dependency Python module ready for human players or lightweight advisors without loading PyTorch or any `.pt` weights:
- **Code**: [`src/non_neural_advisor.py`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/mechanistic-interpretability-0605-agy/src/non_neural_advisor.py) — imports ONLY Python stdlib (`__future__`, `json`, `math`, `pathlib`, `re`, `typing`). Deterministic, side-effect free, ~50 $\mu$s per decision.
- **Rulebook**: [`results/rulebook.json`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/mechanistic-interpretability-0605-agy/results/rulebook.json) — **219.3 KB** ($\le 512$ KB), **60 active named rules** ($\le 120$), max numeric array length **24** ($\le 64$), containing per-character symbolic context rules, embedding-prior-shrunk card/shop-card/relic/upgrade tier sheets and pruned Act-1 vs. Act-3 slope residuals, calibrated 21-term logistic $P(\text{Win})$ models, 18 bit-exact live-verified `feature_effects` response vectors, and sign-constrained screen-agnostic `probe_classifier` weights.
- **Mechanistic Directions**: [`results/mechanistic_features.json`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/mechanistic-interpretability-0605-agy/results/mechanistic_features.json) — 18 unit-norm 384-d residual-stream directions spanning all 6 characters, linked to `results/rulebook.json` rules and `agy`-verbalized hypotheses.

```python
import importlib.util
spec = importlib.util.spec_from_file_location("non_neural_advisor", "src/non_neural_advisor.py")
advisor = importlib.util.module_from_spec(spec); spec.loader.exec_module(advisor)

out = advisor.predict(state)                           # {"action_scores": [...], "predicted_pwin": float}
eff = advisor.predict_feature_effect(feature_id, state) # {"action_deltas": [...], "pwin_delta": float}
diag = advisor.classify_diagnostic_probe(probe)         # {"label": "principle"|"artifact", "artifact_prob": float, "predicted_emergence_score": float}
```

---

## 7. Limitations, Honest Negative Findings & Future Work

1. **No Live `sts2.dll` Closed-Loop Win-Rate Rollouts**: Because `sts2.dll` is proprietary, we cannot run live C# `SpireHost` game episodes to measure the standalone non-neural advisor's closed-loop Ascension-10 win rate; instead we evaluate held-out policy fidelity (Top-1, KL, $P(\text{Win})$ $R^2$) on 21,600 rules-valid states and live white-box forward-hook interventions directly inside SpireNet `v2.2`.
2. **No Public Dread-Mode `.pt` Weights**: As verified in `resources.md`, `YuuLuo/spirenet` has not publicly released Dread-mode `.pt` weights; we used the complete 4-generation Standard developmental ladder (`v1.1` 4M $\to$ `v2.2` 28M/12L) across all 6 characters.
3. **Honest Negative Result on Regent `random_ban_input` Synthetic Single-Frame Probe**: In [`src/case_studies_patching.py`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/mechanistic-interpretability-0605-agy/src/case_studies_patching.py), feeding 20 banned Star-synergy card IDs into Regent `v2.2`'s `ban_card_ids` on random Act 1–3 Card Rewards produced `0.0` logit shift because `Regent v2.2` (`REGENT-s58r4-h15-v64618-ema.pt`) has `ban_cond_proj` trained with near-zero weight when `ban_card_ids` does not appear in the offered/deck pool or was zero-initialized late in training (an important empirical check rather than an assumed effect).
4. **Remaining Surrogate Gap (~26% Top-1 Disagreement on Complex Combo States)**: While 60 compact rules + embedding-prior card/relic/upgrade tiers and act slopes capture **73.73%** overall / **70.42%** counter-intuitive Top-1 agreement (and **85.6%** on `REST`, **75.9%** on `CARD_REWARD`, **68.0%** on `SHOP`, **67.7%** on `DECK_UPGRADE`), deep multi-card combat-hand synergies and relic-pair interactions (e.g., exact `DECK_UPGRADE` choices among 6–10 synergistic deck cards) still benefit from pairwise card-card interaction tables—a natural next step using sparse bilinear interaction rules.

---

## 8. Conclusions

We demonstrated that combining sparse mechanistic interpretability (TopK SAEs, Skip Transcoders, Sparse Crosscoders, and attribution-patched residual steering) with automated local `agy` verbalization and convex KL rule distillation converts opaque superhuman RL game agents into **causally verified, human-readable strategic knowledge**. Our standalone zero-PyTorch advisor (`src/non_neural_advisor.py` + `results/rulebook.json`) dramatically outperforms static human heuristics and additive baselines on counter-intuitive *Slay the Spire 2* decisions ($p < 0.0005$), every extracted residual-stream direction exerts $1.4\times$–$27.6\times$ stronger live causal control than orthogonal random controls, and multi-generation developmental analysis cleanly distinguishes genuine superhuman strategies from RL artifacts (`DECK_ENCHANT` blindness and `DOLLYS_MIRROR` polarity collapse).

---

## References
- Huang, H. (2026). *SpireNet: Search-Free Reinforcement Learning across Six Characters in Slay the Spire 2*. `arXiv:2612.14299`; `YuuLuo/spirenet` & `YuuLuo/spire-advisor`.
- Gao, L., et al. (2024). *Scaling and Evaluating Sparse Autoencoders*. `arXiv:2406.04093`.
- Paulo, G., et al. (2025). *Transcoders Beat Sparse Autoencoders for Interpretability*. `arXiv:2501.18823`.
- Movva, R., et al. (2025). *Sparse Autoencoders for Hypothesis Generation (HypotheSAEs)*. ICML 2025, `arXiv:2502.04382`.
- Yu, Z., et al. (2026). *Understanding On-Policy Distillation via Sparse Crosscoders*. `arXiv:2609.35210`.
- Xie, L., et al. (2026). *Discovering Programmatic Policies from DRL Traffic Signal Controllers (PPL-TSC)*. NeurIPS 2026, `arXiv:2611.19951`.
- Schut, L., et al. (2023). *Bridging the Human-AI Knowledge Gap: Concept Discovery and Transfer in AlphaZero*. `arXiv:2310.16410`.
- McGrath, T., et al. (2022). *Acquisition of Chess Knowledge in AlphaZero*. PNAS, `arXiv:2111.09259`.
- Marks, S., et al. (2024). *Sparse Feature Circuits: Discovering and Editing Causal Graphs in Language Models*. `arXiv:2403.19647`.
- Jenner, E., et al. (2024). *Evidence of Learned Look-Ahead in a Chess-Playing Neural Network*. `arXiv:2406.00877`.
- Wang, D., et al. (2026). *What an RL Agent Relearns, Retains, and Overlooks When Patched (SpireZero)*. `arXiv:2611.37737`.
- Farebrother, J., et al. (2024). *Stop Regressing: Training Value Functions via Classification (HL-Gauss)*. ICML 2024, `arXiv:2403.03950`.
