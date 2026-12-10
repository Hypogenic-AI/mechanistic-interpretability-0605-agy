# Literature Review: Mechanistic Interpretability for Strategic Hypothesis Generation in Superhuman RL Agents (SpireNet)

## 1. Research Area Overview

Extracting human-learnable, counter-intuitive strategic principles from superhuman reinforcement learning (RL) agents sits at the intersection of four rapidly maturing fields: **(1) superhuman RL for imperfect-information deckbuilding games**, **(2) mechanistic interpretability via sparse dictionary learning (SAEs, Skip Transcoders, Sparse Crosscoders) and causal circuit analysis**, **(3) automated concept discovery and LLM-assisted hypothesis generation**, and **(4) programmatic policy distillation from DRL teachers**.

Prior mechanistic studies of game-playing neural networks have overwhelmingly focused on *perfect-information board games* (Chess, Othello, Hex) trained either via MCTS self-play (AlphaZero, Leela Chess Zero) or autoregressive game-transcript modeling (Othello-GPT, Chess-GPT). Meanwhile, four concurrent papers in late 2026 established *Slay the Spire 2* (STS2) — an imperfect-information, long-horizon (~880 decisions/run) stochastic deckbuilding roguelike — as a new frontier benchmark where search-free Entity Transformers (`SpireNet`, `SpireZero`, `AlphaDefect`) achieve 73%–95.6% Ascension-10 win rates versus ~11.8%–15.2% in voluntary human community logs. Yet **none** of the STS2 RL works open the black box mechanistically, while **none** of the automated hypothesis-generation frameworks (e.g., `HypotheSAEs`) incorporate causal activation verification inside an RL policy network or developmental checkpoint diffing to separate genuine superhuman concepts from RL artifacts.

---

## 2. Key Papers Synthesized

### Pillar A: Target Domain — SpireNet & Superhuman Slay the Spire 2 RL

#### 1. SpireNet: Search-Free Reinforcement Learning across Six Characters in *Slay the Spire 2* (Huang, Dec 2026; `arXiv:2612.14299`)
- **Key Contribution**: Official system paper for `YuuLuo/spirenet` (`v2.2`), achieving **91.83% equal-character A10 win rate** (5,510 / 6,000 runs; 95% seed-cluster CI `[91.07, 92.58]%`: Defect 95.6%, Silent 94.3%, Regent 93.4%, Necrobinder 92.1%, Ironclad 91.9%, Fool 83.7%) purely greedily with zero test-time search.
- **Architecture & Training**: Permutation-equivariant Entity Transformer (`d_model=384`, 8 heads, `d_ff=1536`, 8L for 5 roles, 12L for Defect; 4M teachers use `d=224, L=4, H=7`) with FiLM/AdaLN conditioning on character/ascension/seats, additive pointer action scorer, 51-bin HL-Gauss distributional value head (`[-0.5, 2.5], sigma=0.05`), `P(Win)`/`aux_floors`/`aux_hp` heads, and zero-initialized mechanism & specialist control modules (`relic_mech`, `class_mech`, `tactical_mech`, `macro_obs_v1`, `*_control_v1/v2`). Trained via async PPO (`gamma=1, lambda=0.99`), 4M->19M kickstart distillation or direct growth, ExIt search labels (Silent), `random_ban_input` (Regent), and ban-melody `plan_slots` (Fool).
- **Critical Strategic & Mechanistic Clues**:
  - **Practice vs. Acquisition Gap**: Supplied-deck combat practice raised Silent Shiv-deck combat win rate by **+6.8 pp** (90.0% -> 96.8%) yet natural-start win rate barely moved (+0.9 pp). Organically, Silent picks `Accuracy` on only **~0.7%** of offers, and only 0.65% of end decks qualify as Shiv decks — yet adding a frozen **+4 logit bonus** to 15 Shiv cards raises Shiv end-decks to **33.25%** with **+0.60 pp** paired win rate (93.20% -> 93.80%). Thus SpireNet *mechanistically encodes superhuman Shiv combat execution* while *suppressing Shiv drafting* — an ideal target for circuit & SAE dissection.
  - **Localization Text Dependence**: Ablating `fair-localization-eng.json` flipped initial event actions on **31.3%** of 6,000 Defect runs (though net WR shifted only +0.25 pp, `p=0.273`).
  - **Boss Concentration of Losses**: 76.5% (375/490) of losses occur in boss rooms (37.1% at Boss 4).
- **Code/Data**: `code/spirenet`, `code/spire-advisor`, `datasets/checkpoints/` (20 verified weights), `datasets/spirenet-system-evidence/`.

#### 2. Concurrent STS2 RL Papers: *SpireZero* (Wang et al., Nov 2026; `2611.37737`) & *AlphaDefect* (Chen et al., Nov 2026; `2611.31076`)
- **Key Findings**: `SpireZero` (5M Set Transformer, 73% A10 WR) studies continual learning across real STS2 game patches and independently discovers a striking RL pathology: **abandoned card options are rediscovered 10× slower than they are dropped, and multi-card synergy strategies are rarely discovered via self-play alone**. `AlphaDefect` (62–77% greedy, 68–80% search) confirms the competitive benchmark landscape.
- **Relevance**: Directly corroborates SpireNet's Shiv-drafting suppression as a general RL exploration/representation phenomenon rather than an isolated quirk, motivating our separation of *genuine superhuman strategic principles* from *RL artifacts/blindspots*.

---

### Pillar B: Concept Discovery & Automated Hypothesis Generation

#### 3. Bridging the Human-AI Knowledge Gap: Concept Discovery and Transfer in AlphaZero (Schut et al., DeepMind, 2023; `arXiv:2310.16410`) *(User-specified)*
- **Key Contribution**: Formalizes machine-unique superhuman knowledge $(M - H)$ vs. shared knowledge $(M \cap H)$ and proves human chess grandmasters can learn novel concepts excavated from AlphaZero.
- **Methodology**: (1) Excavates L1-sparse linear concept vectors $v_{c,l}$ via convex optimization contrasting optimal MCTS rollouts $X^+_{\le T}$ against subpar rollouts $X^-_{\le T, j}$; (2) **Teachability filtering** (keeps only concepts whose top-2.5% prototype positions accelerate a weaker student checkpoint's held-out top-1 agreement faster than random AZ positions — filters 97.6% of noisy candidates); (3) **SVD Spectral Novelty filtering** (compares reconstruction error of $v_{c,l}$ on top-$k$ singular vectors of human vs. AZ activations, rejecting another 27.1%).
- **Gaps/Limitations**: Relies on MCTS tree rollouts (unavailable in search-free SpireNet), does not verbalize concepts into explicit natural-language hypotheses, and only performs passive prototype curation rather than causal patching inside the policy.

#### 4. Sparse Autoencoders for Hypothesis Generation — *HypotheSAEs* (Movva et al., ICML 2025; `arXiv:2502.04382`)
- **Key Contribution**: Proves the **Triangle Inequality for Hypothesis Generation** (Proposition 3.1): for separation score $S(\hat{Z}) = |\mathbb{E}[Y|\hat{Z}=1] - \mathbb{E}[Y|\hat{Z}=0]|$ and interpretation error $\delta(\hat{Z}, Z)$, $S(\hat{Z}) \ge S(Z) - \delta(\hat{Z}, Z)$.
- **Methodology**: Three decoupled stages: (1) train a TopK SAE ($z = \text{ReLU}(\text{TopK}(W_{\text{enc}}(e - b_{\text{pre}}) + b_{\text{enc}}))$ with `auxk` dead-latent loss) on dense representations; (2) select $H$ target-predictive latents via L1-regularized Lasso/logistic regression (binary search on $\lambda$); (3) prompt an LLM with high-activating vs. **low-but-nonzero (hard negative)** examples to propose candidate natural-language hypotheses, selecting the candidate with highest held-out annotation F1 fidelity.
- **Results & Baselines**: Outperforms `BERTopic`, `NLParam`, `HypoGeniC`, and non-SAE ablations (`Embedding` Lasso, `PCA`, supervised `Bottleneck`) on both breadth (45/60 vs. ≤24 significant held-out hypotheses) and fidelity (mean F1 0.84 vs. 0.64), at 10–50× lower cost.
- **Gap for Our Work**: Operates only on static text embeddings (`text-embedding-3-small`) with correlational targets — **no causal mediation check** inside a neural decision policy and **no developmental filtering** across training checkpoints.

#### 5. Discovering Programmatic Policies from DRL Traffic Signal Controllers — *PPL-TSC* (Xie et al., NeurIPS 2026; `arXiv:2611.19951`) *(User-specified)*
- **Key Contribution**: Distills opaque DRL teachers into compact, human-readable **Phase Utility Functions** $U_{p,t} = f(x_{p,t}) + \beta_p$ via an LLM-driven evolutionary loop (`Generate -> Review -> Calibrate (CMA-ES) -> Evaluate`) optimizing a joint score $J(U) = w_1 F(U) + w_2 P(U)$ combining **Average Behavioral Fidelity (ABF)** and closed-loop control performance.
- **Results & Baselines**: Compares against LLM/GA/MCTS/Random program search (`pi-Light`, `GPLight+`, `SymLight`), showing LLM generation attains 95% semantic-constraint pass rate (vs. 70% GA, 26% MCTS) and superior out-of-domain transfer with 1–3 orders of magnitude fewer parameters/FLOPs.
- **Gap for Our Work**: Purely black-box behavioral distillation over hand-defined input features; grounding candidate programmatic rules in **causally verified SAE/Transcoder internal concepts** promises much higher fidelity on complex combinatorial states like STS2 drafting/combat.

---

### Pillar C: Sparse Dictionary Learning, Transcoders, Crosscoders & Game-Model Circuits

#### 6. Scaling and Evaluating Sparse Autoencoders (Gao et al., OpenAI, 2024; `arXiv:2406.04093`) *(User-specified)*
- **Methodology**: Establishes **TopK ($k$-sparse) autoencoders** as Pareto-superior to L1 ReLU SAEs (eliminating L1 activation shrinkage and giving direct $L_0$ control), with two essential anti-dead-latent techniques: **encoder initialized to decoder transpose** and **auxiliary loss on top-$k_{\text{aux}}$ dead latents** (reducing dead latents from ~90% to ~7%). Also proposes **Multi-TopK** ($\mathcal{L}(k) + \mathcal{L}(4k)/8$) for progressive recovery.
- **Evaluation Suite (4 Metrics)**: (1) Downstream KL / cross-entropy loss when patching reconstructed activations into the model; (2) 1D logistic probe loss on known binary features; (3) Precision + Recall explainability (avoiding recall-only "illusion of interpretability"); (4) **Ablation effect sparsity** via $(L_1 / L_2)^2 / (V \cdot T)$ on downstream logit diffs (10–14% for SAE latents vs. 60% for raw residual channels).

#### 7. Transcoders & Skip Transcoders (Dunefsky et al., 2024 `2406.11944`; Paulo et al., EleutherAI, 2025 `2501.18823`)
- **Methodology**: Rather than reconstructing static activations, **Skip Transcoders** approximate an MLP sublayer's input-output map via $f(x) = W_2 \text{TopK}(W_1 x + b_1) + W_{\text{skip}} x + b_2$ (with $W_2, W_{\text{skip}}$ zero-initialized).
- **Results**: Pareto-dominate standard SAEs on both reconstruction loss and auto-interpretability (detection/fuzzing accuracy across all activation quantiles), reduce feature absorption, and enable input-invariant weights-based circuit analysis.

#### 8. Sparse Crosscoders with Swap Readout for Model Diffing (Yu et al., Sep 2026; `arXiv:2609.35210`)
- **Methodology**: Trains a shared BatchTopK dictionary across checkpoints $m \in \{1,\dots,M\}$ ($z = \sigma(\sum_m W_m h_m + b)$, $\hat{h}_m = D_m z$), quantifies checkpoint-specificity via width-normalized **Model Attribution Score (MAS)**, and introduces **Swap Readout** (feeding checkpoint $s$ into both student slots while holding the reference fixed) to measure exact per-checkpoint activation shifts — even for held-out checkpoints!
- **Key Finding**: On-policy distillation primarily *reweights* shared features rather than creating new ones, and imposing the reweighting causally recovers accuracy.
- **Direct Application to SpireNet**: Ideal framework for comparing `4M/v1.1 -> v2.0 -> v2.1 -> v2.2` SpireNet checkpoints (including `4M -> 19M` kickstart distillation vs. PPO continuation) to distinguish monotonically strengthening strategic features from transient artifacts!

#### 9. Mechanistic Interpretability in Game Models & HL-Gauss RL
- **McGrath et al. (2022, `2111.09259`)**: Linear probing across AlphaZero checkpoints tracks when and at which layer strategic concepts emerge.
- **Karvonen et al. (NeurIPS 2024, `2408.00113`)**: Evaluates SAEs on Othello/Chess transformers using ground-truth **Board Reconstruction** and **Concept Catalog Coverage** (plus $p$-annealing). Directly inspires our STS2 ground-truth catalog coverage metric using `catalog.json` + `enchant_select_v1` + `removal-ratings.json`!
- **Jenner et al. (2024, `2406.00877`)**: Causal activation patching + cross-entity attention-head tracing in search-free Leela Chess Zero proves learned multi-step look-ahead heads; directly parallels SpireNet's cross-entity attention between hand/deck cards, relics, enemies, and offered choices.
- **Marks et al. (2024, `2403.19647`)** & **Poupart (2024, `2406.04028`)**: Attribution patching for sparse feature circuits and Contrastive SAEs (CSAE) for trajectory planning.
- **Farebrother et al. (ICML 2024, `2403.03950`)**: HL-Gauss categorical distributional value learning — the exact 51-bin value head used in SpireNet (`v2.0–v2.2`), enabling distributional causal mediation analysis (mean $V$, tail-risk entropy, and $P(\text{Win})$).

---

## 3. Common Methodologies, Baselines & Evaluation Metrics

| Dimension | Best Practices from Literature | Adaptation to SpireNet |
|---|---|---|
| **Sparse Decomposition** | TopK SAE + `auxk` dead-latent loss (`2406.04093`, `2502.04382`); Skip Transcoder on MLP layers (`2501.18823`); BatchTopK Crosscoder + Swap Readout (`2609.35210`) | Apply to SpireNet `blocks[l]` post-residual & MLP (`ff1->ff2`) at entity tokens (`GLOBAL`, `CARD`, `OPTION`, `CREATURE`) across `v1.1–v2.2` |
| **Hypothesis Crystallization** | L1 feature selection -> LLM verbalization with high vs. low-nonzero hard negatives -> F1 fidelity check (`2502.04382`); Programmatic utility distillation (`2611.19951`) | Use local `agy` CLI to verbalize top predictive & causally-verified SAE/Transcoder latents into compact strategic rules / utility expressions |
| **Causal Verification** | Activation patching & steering (`2406.00877`, `2403.19647`), downstream KL/CE loss & ablation sparsity $(L_1/L_2)^2$ (`2406.04093`), `random_ban_input` & `plan_slots` counterfactuals | Direct forward-hook patching/steering on `m.net.blocks[l]` measuring $\Delta\text{logit}$, $\Delta P(\text{Win})$, $\Delta V_{\text{HL-Gauss}}$, action-flip rate, and ablation sparsity |
| **Baselines** | Human heuristics (`removal-ratings.json`, rarity/cost priors); Black-box input saliency/integrated gradients; Non-SAE linear/PCA/bottleneck probes (`2502.04382`); Black-box programmatic rules (`2611.19951`) | Evaluate specifically on **high-disagreement ("absurd-looking") states** where SpireNet strongly contradicts `removal-ratings.json` or naive synergy priors |
| **Artifact vs. Principle Validation** | Developmental monotonicity (`2111.09259`, `2609.35210`); Teachability (`2310.16410`); Known bug/blindspot recovery (`2408.00113` catalog coverage) | Ground-truth artifact checks: `DECK_ENCHANT` blindspot (absent `enchant_select_v1` in v2.1/v2.2), `DOLLYS_MIRROR` deck-copy edge cases, and Silent Shiv acquisition vs. combat split |

---

## 4. Key Research Gaps & Actionable Recommendations

1. **Gap 1 — No Mechanistic Interpretability on Imperfect-Information Deckbuilders**: All prior RL MI targets perfect-information board games (`AlphaZero`, `Lc0`, `Othello-GPT`). SpireNet's permutation-equivariant Entity Transformer over variable cards/relics/enemies/powers/map-nodes exposes rich cross-entity attention and entity embeddings unexplored by MI.
2. **Gap 2 — Correlational vs. Causal Hypothesis Generation**: `HypotheSAEs` (`2502.04382`) proves a correlational triangle inequality on static text embeddings, while `PPL-TSC` (`2611.19951`) performs black-box behavioral distillation. Neither verifies that hypothesized concepts **causally mediate** the policy's internal logits and distributional value head (`HL-Gauss`).
3. **Gap 3 — Separating Superhuman Insights from RL Artifacts**: Both `SpireNet` (`2612.14299`) and `SpireZero` (`2611.37737`) document real RL pathologies (e.g., Shiv-drafting suppression despite 96.8% combat mastery; `DECK_ENCHANT` neural blindspot pre-Calc6r6). Combining **Sparse Crosscoder developmental diffing (`4M/v1.1 -> v2.2`)** with **causal ablation** provides a principled filter distinguishing monotonic superhuman strategy from mechanistic bugs.
4. **Methodological Recommendation**: Because `sts2.dll` is proprietary and no Dread `.pt` weights are released, construct a **large, controlled, semantically realistic counterfactual STS2 state benchmark** using `code/spire-advisor/server/tests/test_server.py:_pack_obs_frame` + `catalog.json` + `removal-ratings.json` + `SpireNet-system-evidence` (e.g., Card Reward drafting with controlled deck/relic/act contexts, Shop buys/removals, Regent `random_ban_input` counterfactuals, `DECK_ENCHANT` & `DOLLYS_MIRROR` diagnostic suites, and Combat lethal/block scenarios), run all 20 downloaded checkpoints in batched PyTorch on Slurm GPUs, and verify every discovered hypothesis via causal patching and held-out decision-surrogate fidelity.
