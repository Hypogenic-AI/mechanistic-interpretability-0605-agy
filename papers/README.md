# Downloaded Papers

This directory contains 16 foundational and state-of-the-art papers covering (i) SpireNet and Slay the Spire 2 superhuman RL agents, (ii) mechanistic interpretability via Sparse Autoencoders (SAEs), Transcoders, Crosscoders, and Sparse Feature Circuits, (iii) concept discovery and automated hypothesis generation, and (iv) programmatic policy distillation from DRL teachers.

## User-Specified & Core Target Papers (Deep-Read via `pdf_chunker.py`)

1. **[SpireNet: Search-Free Reinforcement Learning across Six Characters in Slay the Spire 2](2612.14299_spirenet_sts2_rl.pdf)**
   - **Authors**: Haobo Huang
   - **Year**: 2026 (Dec 2026) | **arXiv**: `2612.14299`
   - **Why relevant**: Official system paper for the target agent (`YuuLuo/spirenet` v2.2, 91.83% equal-character A10 win rate across 6,000 games). Documents the exact architecture, training lineage (4M -> 19M -> 12L), practice-vs-acquisition gap (Silent Shiv deck +4 external logit steering), event localization ablation (31.3% run flip rate), and companion numerical archive (`datasets/spirenet-system-evidence/`).

2. **[Bridging the Human-AI Knowledge Gap: Concept Discovery and Transfer in AlphaZero](2310.16410_schut_alphazero_concept_discovery.pdf)** *(User-specified)*
   - **Authors**: Lisa Schut, Nenad Tomašev, Tom McGrath, Demis Hassabis, Ulrich Paquet, Been Kim
   - **Year**: 2023 | **arXiv**: `2310.16410`
   - **Why relevant**: Formalizes superhuman machine-unique knowledge $(M - H)$, L1-sparse concept vector excavation, student-network teachability filtering, and SVD spectral novelty filtering against human play.

3. **[Scaling and evaluating sparse autoencoders](2406.04093_gao_scaling_evaluating_saes.pdf)** *(User-specified)*
   - **Authors**: Leo Gao, Tom Dupré la Tour, Henk Tillman, Gabriel Goh, Rajan Troll, Alec Radford, Ilya Sutskever, Jan Leike, Jeffrey Wu
   - **Year**: 2024 | **arXiv**: `2406.04093`
   - **Why relevant**: Introduces TopK ($k$-sparse) autoencoders, transpose encoder initialization, and `auxk` dead-latent auxiliary loss, plus four principled SAE quality metrics (downstream KL/CE loss, 1D probe recovery, precision/recall explainability, and ablation effect sparsity $(L_1/L_2)^2$).

4. **[Discovering Programmatic Policies from Reinforcement Learning-Based Traffic Signal Controllers](2611.19951_xie_programmatic_policies_drl.pdf)** *(User-specified)*
   - **Authors**: Lindong Xie, Yang Zhang, Beiyu Song, Zeren Xing, Flora D. Salim, Edward Chung
   - **Year**: 2026 (NeurIPS 2026) | **arXiv**: `2611.19951`
   - **Why relevant**: Introduces PPL-TSC — LLM-guided evolutionary distillation of compact, human-readable programmatic utility functions ($U = f(x) + \beta$) from pretrained DRL teachers, evaluated jointly on behavioral fidelity (ABF) and downstream control performance.

5. **[Sparse Autoencoders for Hypothesis Generation (HypotheSAEs)](2502.04382_movva_hypothesaes.pdf)**
   - **Authors**: Rajiv Movva, Kenny Peng, Nikhil Garg, Jon Kleinberg, Emma Pierson
   - **Year**: 2025 (ICML 2025) | **arXiv**: `2502.04382`
   - **Why relevant**: Proves the "Triangle Inequality for Hypothesis Generation" ($S(\hat{Z}) \ge S(Z) - \delta(\hat{Z}, Z)$) and introduces the 3-step pipeline (TopK SAE -> L1 target-predictive feature selection -> LLM verbalization with hard negatives & F1 fidelity) that our work extends from passive text embeddings to causal RL internal circuits.

## Mechanistic Interpretability of RL / Game-Playing Models & Circuit Discovery

6. **[Acquisition of Chess Knowledge in AlphaZero](2111.09259_mcgrath_alphazero_chess_knowledge.pdf)**
   - **Authors**: Thomas McGrath, Andrei Kapishnikov, Nenad Tomašev, Adam Pearce, Demis Hassabis, Been Kim
   - **Year**: 2022 (PNAS) | **arXiv**: `2111.09259`
   - **Why relevant**: Foundational linear probing & developmental checkpoint analysis showing when and where human strategic concepts emerge across RL self-play training.

7. **[Measuring Progress in Dictionary Learning for Language Model Interpretability with Board Game Models](2408.00113_karvonen_sae_board_game_models.pdf)**
   - **Authors**: Adam Karvonen, Benjamin Wright, Can Rager, Rico Angell, Jannik Brinkmann, Logan Smith, Claudio Mayrink Verdun, David Bau, Samuel Marks
   - **Year**: 2024 (NeurIPS 2024) | **arXiv**: `2408.00113`
   - **Why relevant**: Establishes supervised ground-truth SAE evaluation metrics in board-game transformers (Board Reconstruction and Concept Catalog Coverage) and $p$-annealing SAE training.

8. **[Contrastive Sparse Autoencoders for Interpreting Planning of Chess-Playing Agents](2406.04028_poupart_contrastive_sae_chess.pdf)**
   - **Authors**: Yoann Poupart
   - **Year**: 2024 | **arXiv**: `2406.04028`
   - **Why relevant**: Introduces Contrastive SAEs (CSAE) over trajectory pairs to extract multi-step planning concepts rather than single-state static features.

9. **[Evidence of Learned Look-Ahead in a Chess-Playing Neural Network](2406.00877_jenner_learned_lookahead_chess.pdf)**
   - **Authors**: Erik Jenner, Shreyas Kapur, Vasil Georgiev, Cameron Allen, Scott Emmons, Stuart Russell
   - **Year**: 2024 | **arXiv**: `2406.00877`
   - **Why relevant**: Demonstrates causal activation patching and cross-entity attention-head circuit tracing in a search-free game-playing transformer (Leela Chess Zero), directly paralleling SpireNet's entity-token attention.

10. **[Transcoders Find Interpretable LLM Feature Circuits](2406.11944_dunefsky_transcoders_feature_circuits.pdf)**
    - **Authors**: Jacob Dunefsky, Philippe Chlenski, Neel Nanda
    - **Year**: 2024 | **arXiv**: `2406.11944`
    - **Why relevant**: Introduces MLP transcoders enabling input-invariant weights-based circuit factorization across transformer layers.

11. **[Transcoders Beat Sparse Autoencoders for Interpretability](2501.18823_paulo_transcoders_beat_saes.pdf)**
    - **Authors**: Gonçalo Paulo, Stepan Shabalin, Nora Belrose
    - **Year**: 2025 | **arXiv**: `2501.18823`
    - **Why relevant**: Introduces Skip Transcoders ($f(x) = W_2 \text{TopK}(W_1 x + b_1) + W_{\text{skip}} x + b_2$) and shows they Pareto-dominate standard SAEs on interpretability vs. reconstruction and feature absorption.

12. **[Understanding On-Policy Distillation: A Mechanistic Interpretability Perspective via Sparse Crosscoders](2609.35210_yu_crosscoders_on_policy_distillation.pdf)**
    - **Authors**: Zichao Yu, Qianshuo Ye, Xu Wang, Difan Zou
    - **Year**: 2026 | **arXiv**: `2609.35210`
    - **Why relevant**: Introduces BatchTopK Sparse Crosscoders, Swap Readout, and Model Attribution Score (MAS) to diff teacher vs. distilled student vs. RL checkpoints — directly applicable to SpireNet's 4M -> 19M -> 12L developmental diffs.

13. **[Sparse Feature Circuits: Discovering and Editing Interpretable Causal Graphs in Language Models](2403.19647_marks_sparse_feature_circuits.pdf)**
    - **Authors**: Samuel Marks, Can Rager, Eric J. Michaud, Yonatan Belinkov, David Bau, Aaron Mueller
    - **Year**: 2024 | **arXiv**: `2403.19647`
    - **Why relevant**: Attribution patching over sparse autoencoder features to discover and causally edit compact mechanistic circuits.

## RL Architecture & Concurrent Slay the Spire 2 Agents

14. **[Stop Regressing: Training Value Functions via Classification for Scalable Deep RL](2403.03950_farebrother_hlgauss_stop_regressing.pdf)**
    - **Authors**: Jesse Farebrother, Jordi Orbay, Quan Vuong, Adrien Ali Taïga, Yevgen Chebotar, Ted Xiao, Alex Irpan, Sergey Levine, Pablo Samuel Castro, Aleksandra Faust, Aviral Kumar, Rishabh Agarwal
    - **Year**: 2024 (ICML 2024) | **arXiv**: `2403.03950`
    - **Why relevant**: Introduces HL-Gauss categorical distributional value training — the exact 51-bin value head (`[-0.5, 2.5], sigma=0.05`) used in SpireNet v2.0–v2.2.

15. **[AlphaDefect: Expert-Level AI for Slay the Spire 2](2611.31076_alphadefect_sts2.pdf)**
    - **Authors**: Qiyue Chen, Taian Yu, Junpei Komiyama
    - **Year**: 2026 | **arXiv**: `2611.31076`
    - **Why relevant**: Concurrent STS2 PPO agent (62–77% greedy, 68–80% with search) establishing domain context and baseline comparisons.

16. **[What an RL agent relearns, retains and overlooks when its world is patched (SpireZero)](2611.37737_spirezero_patched_world.pdf)**
    - **Authors**: Ding Wang, Xingyu Guo, Junru Jin, Jianbo Qiao, Shu Wu, Qiang Liu
    - **Year**: 2026 | **arXiv**: `2611.37737`
    - **Why relevant**: Concurrent 5M Set-Transformer STS2 agent (73% A10 win rate) independently demonstrating that RL agents abandon multi-card synergy lines and rediscover dropped options 10× slower than abandoning them.
