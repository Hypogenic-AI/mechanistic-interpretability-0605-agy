"""AutoResearch Distillation of SpireNet v2.2 into a Standalone Zero-PyTorch
Mechanistically Grounded Bilinear Entity-Synergy Strategic Advisor
(`src/non_neural_advisor.py` + `results/rulebook.json`).

Upgraded pipeline (v6 / Bilinear Embedding Synergy & Context-Aware Advisor):
  1. Trains on combined `primary_states` (`split == "train"`) + `expanded_train_states`
     (~73,261 diverse states across all 6 characters), keeping `primary_states` `val`
     (4,041) and `test` (4,298) splits 100% untouched for strict zero-leakage evaluation.
  2. Mechanistic SpireNet Embedding Concept Factors: orthonormal PCA/SVD coordinates
     strictly from static ontology pools on SpireNet v2.2's 96-d embeddings
     (`K_c = 8` card axes, `K_r = 6` relic axes) with human-readable axis summaries.
  3. Embedding-Prior Entity Tier Estimation: 5-fold CV Ridge regression from SpireNet
     v2.2's 96-d card & relic embeddings -> priors for all class/colorless cards & relics.
  4. Single Joint Convex KL Optimization per `(character, screen)` with:
     - Bilinear offer-card x drafted-deck, offer-card x owned-relic, shop-relic x
       drafted-deck, cosine-similarity, and embedding x run-context modulation rules
     - Nonlinear act/floor, boss conditioning, shop-economy, relic act-slopes,
       and exact upgrade-context features
     - Separate L2 regularization groups (`reg_feat`, `reg_bilinear`, `reg_emb_ctx`,
       `reg_boss`, `reg_entity`, `reg_slope`, `reg_shop_card`, `reg_relic`, `reg_relic_slope`)
       tuned strictly on `val` using pre-extracted feature matrices.
  5. OOD-Safe CI-Aware Temperature Calibration strictly on `val` (`t in [0.70, 1.00]`,
     strong shrinkage toward screen-level temperature, CVaR_90 high-KL tail & worst-char guard).
  6. Preserves `results/mechanistic_features.json` (18 verified sparse TopK SAE directions)
     100% frozen, updates `rule["feature_id"]` links cleanly, and applies the strict
     Probe CV Gate (test + LOFO + LOSO) for `classify_diagnostic_probe`.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score, roc_auc_score

_WS = Path(__file__).resolve().parent.parent
if str(_WS / "src") not in sys.path:
    sys.path.insert(0, str(_WS / "src"))
if str(_WS / "baselines") not in sys.path:
    sys.path.insert(0, str(_WS / "baselines"))

import non_neural_advisor as advisor
import static_heuristic_advisor as static_base
from state_generator import CHARACTERS, STS2Ontology

SCREENS = ("CARD_REWARD", "SHOP", "REST", "DECK_UPGRADE")
N_CARD_AXES = advisor._N_CARD_AXES
N_RELIC_AXES = advisor._N_RELIC_AXES
BOSS_SLUGS = advisor.ALL_BOSS_SLUGS


def kl_div_np(p: np.ndarray, scores: np.ndarray) -> float:
    s = scores - np.max(scores)
    ex = np.exp(s)
    q = ex / np.sum(ex)
    p_c = np.clip(p, 1e-12, 1.0)
    q_c = np.clip(q, 1e-12, 1.0)
    return float(np.sum(p_c * np.log(p_c / q_c)))


def fit_softmax_kl(
    X_list: list[np.ndarray],
    P_list: list[np.ndarray],
    *,
    l2_reg: np.ndarray | float = 2.0,
    base_logits_list: list[np.ndarray] | None = None,
    maxiter: int = 500,
) -> np.ndarray:
    """Vectorized convex L2-regularized multinomial KL minimization via L-BFGS-B.

    Minimizes mean_i KL(P_i || softmax(base_i + X_i @ w)) + 0.5 * sum(l2_reg * w^2).
    """
    d = X_list[0].shape[1]
    n = len(X_list)
    reg_vec = (
        np.full(d, float(l2_reg), dtype=np.float64)
        if np.isscalar(l2_reg)
        else np.asarray(l2_reg, dtype=np.float64)
    )

    lens = np.array([x.shape[0] for x in X_list], dtype=np.int64)
    X_cat = np.concatenate(X_list, axis=0)  # (M, d)
    P_cat = np.concatenate(P_list, axis=0)  # (M,)
    if base_logits_list is not None:
        base_cat = np.concatenate(base_logits_list, axis=0).astype(np.float64)
    else:
        base_cat = None

    starts = np.zeros(n, dtype=np.int64)
    if n > 1:
        starts[1:] = np.cumsum(lens[:-1])
    state_idx = np.repeat(np.arange(n, dtype=np.int64), lens)
    inv_n = 1.0 / max(1, n)

    def _loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        logits = X_cat @ w
        if base_cat is not None:
            logits = logits + base_cat
        m = np.maximum.reduceat(logits, starts)
        lg_shift = logits - m[state_idx]
        ex = np.exp(lg_shift)
        Z = np.add.reduceat(ex, starts)
        q = ex / Z[state_idx]
        log_Z = np.log(Z)
        ce = -float(np.sum(P_cat * (lg_shift - log_Z[state_idx])))
        loss = ce * inv_n + 0.5 * float(np.sum(reg_vec * (w * w)))
        grad = (X_cat.T @ (q - P_cat)) * inv_n + reg_vec * w
        return loss, grad

    w0 = np.zeros(d, dtype=np.float64)
    res = minimize(
        _loss_and_grad,
        w0,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": maxiter, "ftol": 1e-10},
    )
    return res.x


def fit_softmax_kl_packed(
    X_cat: np.ndarray,
    P_cat: np.ndarray,
    starts: np.ndarray,
    state_idx: np.ndarray,
    n_states: int,
    *,
    l2_reg: np.ndarray,
    base_cat: np.ndarray | None = None,
    state_weights: np.ndarray | None = None,
    maxiter: int = 500,
    w_init: np.ndarray | None = None,
) -> np.ndarray:
    """Fast L-BFGS-B solver operating directly on pre-concatenated design arrays (with optional state weights)."""
    d = X_cat.shape[1]
    inv_n = 1.0 / max(1, n_states)
    reg_vec = np.asarray(l2_reg, dtype=np.float64)
    if state_weights is not None:
        sw_st = np.asarray(state_weights, dtype=np.float64)
        sw_st = sw_st / max(1e-12, float(np.mean(sw_st)))
        sw_row = sw_st[state_idx]
    else:
        sw_row = None

    def _loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        logits = X_cat @ w
        if base_cat is not None:
            logits = logits + base_cat
        m = np.maximum.reduceat(logits, starts)
        lg_shift = logits - m[state_idx]
        ex = np.exp(lg_shift)
        Z = np.add.reduceat(ex, starts)
        q = ex / Z[state_idx]
        log_Z = np.log(Z)
        if sw_row is not None:
            ce = -float(np.sum(sw_row * P_cat * (lg_shift - log_Z[state_idx])))
            grad = (X_cat.T @ (sw_row * (q - P_cat))) * inv_n + reg_vec * w
        else:
            ce = -float(np.sum(P_cat * (lg_shift - log_Z[state_idx])))
            grad = (X_cat.T @ (q - P_cat)) * inv_n + reg_vec * w
        loss = ce * inv_n + 0.5 * float(np.sum(reg_vec * (w * w)))
        return loss, grad

    w0 = np.zeros(d, dtype=np.float64) if w_init is None else np.array(w_init, dtype=np.float64)
    res = minimize(
        _loss_and_grad,
        w0,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": maxiter, "ftol": 1e-10},
    )
    return res.x


def compute_embedding_concept_axes(
    emb_matrix: np.ndarray,
    name_to_idx: dict[str, int],
    fit_names: list[str],
    export_names: list[str],
    *,
    n_axes: int,
    clip_val: float = 3.5,
) -> tuple[dict[str, list[float]], list[dict[str, Any]]]:
    """Compute orthonormal PCA/SVD concept coordinates strictly from static ontology pools.

    Fits centered SVD on `fit_names`, standardizes each component to unit variance for
    uniform L2 regularization, deterministically orients signs, and exports rounded
    `n_axes`-d coordinates for all `export_names` plus human-readable axis summaries.
    """
    valid_fit = sorted(nm for nm in set(fit_names) if nm in name_to_idx and name_to_idx[nm] < emb_matrix.shape[0])
    X_fit = np.stack([emb_matrix[name_to_idx[nm]] for nm in valid_fit], axis=0).astype(np.float64)
    mu = X_fit.mean(axis=0, keepdims=True)
    Xc = X_fit - mu
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(n_axes, Vt.shape[0])
    V = Vt[:k].T  # (96, k)
    Z_fit = Xc @ V  # (N_fit, k)

    total_var = float(np.sum(S * S)) + 1e-12
    var_ratios = (S[:k] * S[:k]) / total_var

    # Standardize to unit std and orient each axis deterministically
    stds = np.std(Z_fit, axis=0)
    stds = np.where(stds > 1e-6, stds, 1.0)
    signs = np.ones(k, dtype=np.float64)
    for j in range(k):
        idx_max = int(np.argmax(np.abs(Z_fit[:, j])))
        if Z_fit[idx_max, j] < 0.0:
            signs[j] = -1.0
    Z_fit_std = (Z_fit / stds[None, :]) * signs[None, :]

    summaries: list[dict[str, Any]] = []
    for j in range(k):
        order = np.argsort(Z_fit_std[:, j])
        neg2 = [valid_fit[int(i)] for i in order[:2]]
        pos2 = [valid_fit[int(i)] for i in order[-2:][::-1]]
        summaries.append({
            "axis": j,
            "var_explained": round(float(var_ratios[j]), 4),
            "pos": pos2,
            "neg": neg2,
        })

    coords: dict[str, list[float]] = {}
    for nm in sorted(set(export_names)):
        idx = name_to_idx.get(nm)
        if idx is not None and idx < emb_matrix.shape[0]:
            x = emb_matrix[idx].astype(np.float64) - mu[0]
            z = ((x @ V) / stds) * signs
            if len(z) < n_axes:
                z = np.pad(z, (0, n_axes - len(z)))
            coords[nm] = [round(float(max(-clip_val, min(clip_val, v))), 3) for v in z[:n_axes]]
    return coords, summaries


def extract_entity_tiers_kl(
    states: list[dict[str, Any]],
    v22_map: dict[str, dict[str, Any]],
    *,
    ch: str,
    screen: str,
    entity_key: str,
    action_type_filter: str | None,
    base_feat_keys: list[str],
    reg_feat: float = 0.001,
    reg_entity: float = 0.001,
) -> tuple[dict[str, float], dict[str, float], dict[str, int]]:
    """Empirical Stage-1 KL entity tiers + observation counts strictly on train."""
    tr = [s for s in states if s["character"] == ch and s["screen"] == screen]
    entity_vocab: dict[str, int] = {}
    entity_counts: Counter[str] = Counter()
    for st in tr:
        for a in st["actions"]:
            if (action_type_filter is None or a["type"] == action_type_filter) and entity_key in a:
                nm = str(a[entity_key])
                entity_counts[nm] += 1
                if nm not in entity_vocab:
                    entity_vocab[nm] = len(entity_vocab)

    n_f = len(base_feat_keys)
    n_e = len(entity_vocab)
    d = n_f + n_e

    X_list, P_list = [], []
    for st in tr:
        ctx = advisor.extract_deck_context(st)
        na = len(st["actions"])
        X = np.zeros((na, d), dtype=np.float64)
        for i, a in enumerate(st["actions"]):
            fd = advisor.extract_action_features(st, a, ctx)
            for j, k in enumerate(base_feat_keys):
                X[i, j] = fd.get(k, 0.0)
            if (action_type_filter is None or a["type"] == action_type_filter) and entity_key in a:
                eidx = entity_vocab.get(str(a[entity_key]))
                if eidx is not None:
                    X[i, n_f + eidx] = 1.0
        X_list.append(X)
        P_list.append(np.array(v22_map[st["state_id"]]["probs"], dtype=np.float64))

    reg_vec = np.concatenate([np.full(n_f, reg_feat), np.full(n_e, reg_entity)])
    w = fit_softmax_kl(X_list, P_list, l2_reg=reg_vec)

    feat_w = {k: round(float(w[j]), 5) for j, k in enumerate(base_feat_keys)}
    inv_vocab = {idx: nm for nm, idx in entity_vocab.items()}
    ent_w = {inv_vocab[i]: round(float(w[n_f + i]), 4) for i in range(n_e)}
    return feat_w, ent_w, dict(entity_counts)


def fit_embedding_priors(
    emp_tiers: dict[str, float],
    obs_counts: dict[str, int],
    emb_matrix: np.ndarray,
    name_to_idx: dict[str, int],
    target_names: list[str],
    *,
    min_obs: int = 5,
    clip_val: float = 2.8,
) -> tuple[dict[str, float], dict[str, Any]]:
    """5-fold CV Ridge regression from SpireNet 96-d embeddings -> entity prior tiers."""
    fit_names = sorted(
        nm for nm, val in emp_tiers.items()
        if obs_counts.get(nm, 0) >= min_obs and nm in name_to_idx and name_to_idx[nm] < emb_matrix.shape[0]
    )
    if len(fit_names) < 15:
        return {nm: 0.0 for nm in target_names}, {"cv_r2": 0.0, "cv_spearman": 0.0, "n_fit": len(fit_names), "best_alpha": 25.0}

    X_fit = np.stack([emb_matrix[name_to_idx[nm]] for nm in fit_names], axis=0).astype(np.float64)
    y_fit = np.array([emp_tiers[nm] for nm in fit_names], dtype=np.float64)
    sw = np.sqrt(np.array([obs_counts.get(nm, 1) for nm in fit_names], dtype=np.float64))

    best_alpha = 25.0
    best_r2 = -1e9
    best_preds = np.zeros_like(y_fit)
    for alpha in (3.0, 10.0, 25.0, 60.0, 150.0):
        preds = np.zeros_like(y_fit)
        for fold in range(5):
            m_te = (np.arange(len(y_fit)) % 5) == fold
            m_tr = ~m_te
            reg = Ridge(alpha=alpha).fit(X_fit[m_tr], y_fit[m_tr], sample_weight=sw[m_tr])
            preds[m_te] = reg.predict(X_fit[m_te])
        r2 = float(1.0 - np.sum((y_fit - preds) ** 2) / max(1e-12, np.sum((y_fit - np.mean(y_fit)) ** 2)))
        if r2 > best_r2:
            best_r2 = r2
            best_alpha = alpha
            best_preds = preds

    rho = float(spearmanr(y_fit, best_preds).statistic)
    reg_full = Ridge(alpha=best_alpha).fit(X_fit, y_fit, sample_weight=sw)
    priors: dict[str, float] = {}
    for nm in target_names:
        idx = name_to_idx.get(nm)
        if idx is not None and idx < emb_matrix.shape[0]:
            p_val = float(reg_full.predict(emb_matrix[idx : idx + 1].astype(np.float64))[0])
            priors[nm] = round(max(-clip_val, min(clip_val, p_val)), 4)
        else:
            priors[nm] = 0.0

    stats = {
        "cv_r2": round(best_r2, 4),
        "cv_spearman": round(rho if math.isfinite(rho) else 0.0, 4),
        "n_fit": len(fit_names),
        "best_alpha": best_alpha,
    }
    return priors, stats


# ---------------------------------------------------------------------------
# Feature Lists & Semantic Rule-Group Decomposition (78 rules <= 120)
# ---------------------------------------------------------------------------

ITER1_FEATS = {
    "CARD_REWARD": ["is_pick", "rating_c", "upgraded", "is_rare", "is_uncommon", "is_power", "high_cost", "is_skip", "skip_deck_size", "skip_act"],
    "SHOP": ["is_buy_card", "rating_c", "is_rare", "price_norm", "is_buy_relic", "relic_price_norm", "is_remove", "rem_price_norm", "is_leave", "leave_gold"],
    "REST": ["is_heal", "heal_hp_ratio", "is_smith"],
    "DECK_UPGRADE": ["rating_c", "is_basic", "is_rare", "is_power", "cost_red"],
}

ITER2_FEATS = {
    "CARD_REWARD": ["is_pick", "card_tier", "rating_c", "upgraded", "is_rare", "is_uncommon", "is_power", "high_cost", "is_skip", "skip_deck_size", "skip_act"],
    "SHOP": ["is_buy_card", "card_tier", "rating_c", "is_rare", "price_norm", "is_buy_relic", "relic_tier", "relic_price_norm", "is_remove", "rem_price_norm", "is_leave", "leave_gold"],
    "REST": ["is_heal", "heal_hp_ratio", "heal_act", "is_smith"],
    "DECK_UPGRADE": ["up_tier", "rating_c", "is_basic", "is_rare", "is_power", "cost_red"],
}

CR_BOSS_PICK_FEATS = [
    f"boss_{s}_{r}" for s in BOSS_SLUGS for r in ("aoe", "blk", "pwr", "atk")
]
CR_BOSS_SKIP_FEATS = [f"skip_boss_{s}" for s in BOSS_SLUGS]
REST_BOSS_HEAL_FEATS = [f"heal_boss_{s}" for s in BOSS_SLUGS]

CR_EMB_FEATS = advisor.get_embedding_feature_names("CARD_REWARD")
SH_EMB_FEATS = advisor.get_embedding_feature_names("SHOP")
DU_EMB_FEATS = advisor.get_embedding_feature_names("DECK_UPGRADE")

# Rich context + set-contextual (non-IIA) + bilinear embedding + boss features
RICH_CTX_FEATS: dict[str, list[str]] = {
    "CARD_REWARD": [
        "is_pick", "card_tier_act", "card_tier_bloat", "rating_c", "upgraded", "upgraded_u_tier",
        "upgraded_u_act_slope", "upgraded_cost_red", "upgraded_cost_red_1_to_0", "upgraded_cost_red_2_to_1",
        "upgraded_var_delta", "is_rare", "is_uncommon", "is_colorless",
        "is_attack", "is_skill", "is_power", "atk_act1", "atk_act3",
        "atk_early_act1", "blk_pre_boss", "pwr_early_act1",
        "pick_is_act1", "pick_is_act2", "pick_is_act3", "pick_early_act1", "pick_pre_boss",
        "is_0cost", "high_cost", "high_cost_3e",
        "gains_block", "gains_block_lowhp", "block_need",
        "is_aoe", "aoe_need", "has_draw", "draw_need", "has_energy", "energy_need",
        "dmg_per_e", "blk_per_e",
        "dup_cnt", "dup_power", "dup_rare", "dup_lowcost_skill",
        "already_upg_copy", "atk_sat", "pwr_act", "syn_overlap", "pick_bloat", "pick_starter_bloat",
        "is_skip", "skip_act", "skip_is_act1", "skip_is_act2", "skip_is_act3",
        "skip_early_act1", "skip_pre_boss", "skip_floor", "skip_deck_size",
        "skip_bloat", "skip_bloat_sq", "skip_avg_rating", "skip_deck_tier",
        "skip_deck_p50_tier", "skip_deck_p75_tier", "skip_starter_bloat",
        "skip_max_offer_tier", "skip_second_offer_tier", "skip_max_offer_weak",
        "skip_best_minus_deck_p50", "skip_best_minus_deck_p75", "skip_offer_gap_12",
        "skip_upg_frac", "skip_basic_frac",
    ] + CR_BOSS_PICK_FEATS + CR_BOSS_SKIP_FEATS + CR_EMB_FEATS,
    "SHOP": [
        "is_buy_card", "card_act_slope", "rating_c", "upgraded", "upgraded_u_tier",
        "upgraded_u_act_slope", "upgraded_cost_red", "upgraded_cost_red_1_to_0", "upgraded_cost_red_2_to_1",
        "upgraded_var_delta", "is_rare", "is_uncommon", "is_colorless",
        "is_power", "is_0cost", "high_cost_3e", "gains_block_lowhp", "has_draw",
        "dup_cnt", "already_upg_copy", "syn_overlap",
        "price_norm", "price_frac", "bc_leftover_gold_ratio", "bc_price_ratio", "rem_gold", "bc_log_rem_gold",
        "afford_remove_after", "bc_afford_best_other",
        "bc_best_aff_relic_tier", "bc_has_aff_relic", "bc_num_aff_high_tier",
        "buy_card_act", "bc_is_act1", "bc_is_act2", "bc_is_act3", "bc_early_act1", "bc_pre_boss",
        "buy_card_bloat",
        "is_buy_relic", "relic_tier_act", "relic_rare", "relic_uncommon",
        "relic_price_norm", "relic_price_frac", "br_leftover_gold_ratio", "br_price_ratio",
        "relic_rem_gold", "br_log_rem_gold", "relic_afford_rem", "br_afford_best_other",
        "br_best_aff_card_tier", "br_num_aff_high_tier",
        "relic_act", "br_is_act1", "br_is_act2", "br_is_act3", "br_early_act1", "br_pre_boss",
        "relic_n_owned", "relic_low_hp", "relic_strike_cnt",
        "is_remove", "rem_price_norm", "rem_price_frac", "rm_leftover_gold_ratio", "rem_cheap_hinge",
        "rem_n_basic", "rem_n_curse", "has_curse", "worst_deck_card_tier",
        "rem_low_tier_cnt", "rem_deck_tier", "rem_deck_size",
        "rem_act", "rm_is_act1", "rm_is_act2", "rm_is_act3", "rm_early_act1", "rm_pre_boss",
        "rem_gold_after", "rm_log_rem_gold", "rm_afford_best_other",
        "rm_vpg_gap_to_best", "rm_best_aff_relic_tier", "rm_best_aff_card_tier", "rm_num_aff_high_tier",
        "is_leave", "leave_gold", "lv_log_gold",
        "leave_act", "lv_is_act1", "lv_is_act2", "lv_is_act3", "lv_early_act1", "lv_pre_boss",
        "leave_floor", "leave_late_act3", "leave_bloat", "leave_deck_tier", "leave_hp",
        "lv_best_aff_relic_tier", "lv_best_aff_card_tier", "lv_num_aff_high_tier",
        "lv_can_aff_remove", "lv_best_shop_vpg",
    ] + SH_EMB_FEATS,
    "REST": [
        "is_heal", "heal_hp_ratio", "heal_hp_sq", "heal_eff_frac", "heal_low_hinge",
        "heal_vlow_hinge", "heal_high_hinge", "heal_act",
        "heal_is_act1", "heal_is_act2", "heal_is_act3", "heal_early_act1", "heal_pre_boss", "heal_pre_boss_lhp",
        "heal_act_x_hp", "heal_boss_prox", "heal_boss_lowhp", "heal_deck_tier", "heal_relic",
        "heal_best_unupg", "heal_n_unupg",
        "is_smith", "smith_hp_ratio", "smith_best_unupg", "smith_best_unupg_tier",
        "smith_n_unupg", "smith_act", "smith_relic",
    ] + REST_BOSS_HEAL_FEATS,
    "DECK_UPGRADE": [
        "card_tier", "up_tier_deck_sz", "up_tier_hp", "up_tier_max_e",
        "rating_c", "is_basic", "is_starter_nonbasic", "is_colorless",
        "is_rare", "is_uncommon", "is_power", "is_attack", "is_skill",
        "is_0cost", "high_cost", "gains_block", "has_draw", "has_energy",
        "cost_red", "cost_red_3e", "cost_red_avg_cost",
        "cost_red_1_to_0", "cost_red_2_to_1", "cost_red_1_to_0_3e", "cost_red_2_to_1_3e", "cost_red_act",
        "dmg_delta", "blk_delta", "drw_delta",
        "dmg_delta_per_e", "blk_delta_per_e", "drw_delta_per_e",
        "dmg_delta_per_e_act", "blk_delta_per_e_act", "drw_delta_per_e_me",
        "magic_var_delta", "desc_changed",
        "dmg_delta_act1", "blk_delta_lowhp", "blk_delta_act3",
        "dmg_delta_atk_def", "blk_delta_blk_def", "drw_delta_drw_def",
        "deck_atk_frac_x_atk", "deck_blk_frac_x_blk", "deck_drw_frac_x_drw",
        "removes_exhaust", "loses_exhaust_or_ethereal", "gains_innate", "gains_retain",
        "gains_innate_act", "gains_retain_act", "is_aoe",
        "already_upg_copy", "n_upgraded_same_card", "is_first_upgrade_of_card",
        "dup_cnt", "n_unupg_copies", "unupgraded_copies_ratio", "is_only_copy",
        "syn_overlap", "up_act",
        "up_is_act1", "up_is_act2", "up_is_act3", "up_early_act1", "up_pre_boss",
    ] + DU_EMB_FEATS,
}

# Candidate human-readable features for compact stagewise KL-boosted symbolic conditional residual trees
TREE_CANDIDATE_FEATS: dict[str, list[str]] = {
    "CARD_REWARD": [
        "lin_centered", "lin_gap_to_best", "lin_margin_over_other", "lin_best_other",
        "is_skip", "card_tier", "card_act_slope", "upgraded", "upgraded_u_tier", "upgraded_cost_red_1_to_0",
        "offered_minus_deck_p50", "offered_minus_deck_p75",
        "cr_tier_gap_to_best", "cr_tier_gap_to_second", "cr_is_top_offer",
        "skip_max_offer_tier", "skip_second_offer_tier", "skip_best_minus_deck_p50",
        "skip_best_minus_deck_p75", "skip_deck_tier", "skip_bloat", "skip_starter_bloat",
        "deck_size_n", "deck_bloat", "act", "boss_prox", "hp_ratio", "low_hp_hinge",
        "is_attack", "is_skill", "is_power", "is_rare", "is_0cost", "high_cost",
        "gains_block", "has_draw", "has_energy", "is_aoe",
        "dup_cnt", "dup_power", "dup_rare", "dup_lowcost_skill", "already_upg_copy",
        "syn_overlap", "max_emb_sim_deck", "mean_emb_sim_deck", "max_energy_extra", "n_curse",
    ],
    "SHOP": [
        "lin_centered", "lin_gap_to_best", "lin_margin_over_other", "lin_best_other",
        "is_buy_card", "is_buy_relic", "is_remove", "is_leave",
        "shop_card_tier", "card_tier", "relic_tier", "relic_act_slope", "upgraded", "upgraded_u_tier",
        "price_norm", "price_frac", "bc_leftover_gold_ratio", "br_leftover_gold_ratio", "rm_leftover_gold_ratio",
        "bc_price_ratio", "br_price_ratio", "rem_price_norm",
        "afford_remove_after", "relic_afford_rem", "bc_afford_best_other", "br_afford_best_other", "rm_afford_best_other",
        "bc_vpg_gap_to_best", "br_vpg_gap_to_best", "rm_vpg_gap_to_best",
        "bc_best_aff_relic_tier", "br_best_aff_card_tier", "bc_tier_gap_to_best_card", "br_tier_gap_to_best_relic",
        "lv_best_aff_relic_tier", "lv_best_aff_card_tier", "lv_num_aff_high_tier", "lv_can_aff_remove", "lv_best_shop_vpg",
        "leave_gold", "leave_late_act3", "rem_n_basic", "rem_n_curse", "worst_deck_card_tier",
        "act", "hp_ratio", "deck_bloat", "gold_norm", "max_emb_sim_deck", "dup_cnt",
    ],
    "DECK_UPGRADE": [
        "lin_centered", "lin_gap_to_best", "lin_margin_over_other", "lin_best_other",
        "up_tier", "up_act_slope", "card_tier",
        "tier_gap_to_best_upgrade", "tier_gap_to_second_upgrade", "is_top_tier_upgrade",
        "up_tier_zscore", "menu_up_std",
        "cost_red", "cost_red_1_to_0", "cost_red_2_to_1", "cost_red_1_to_0_3e",
        "dmg_delta_per_e", "blk_delta_per_e", "drw_delta_per_e", "magic_var_delta",
        "loses_exhaust_or_ethereal", "gains_innate", "gains_retain", "desc_changed",
        "n_upgraded_same_card", "is_first_upgrade_of_card", "unupgraded_copies_ratio",
        "already_upg_copy", "dup_cnt", "is_basic", "is_starter_nonbasic", "is_rare",
        "is_power", "is_attack", "is_skill", "high_cost", "gains_block", "has_draw",
        "deck_atk_frac_x_atk", "deck_blk_frac_x_blk", "deck_drw_frac_x_drw",
        "act", "hp_ratio", "low_hp_hinge", "deck_size_n", "max_energy_extra",
        "max_emb_sim_deck", "mean_emb_sim_deck", "syn_overlap",
    ],
    "REST": [
        "lin_centered", "lin_gap_to_best", "lin_margin_over_other",
        "is_heal", "is_smith", "heal_hp_ratio", "heal_eff_frac", "heal_low_hinge",
        "heal_vlow_hinge", "heal_act", "heal_pre_boss", "heal_boss_prox",
        "heal_deck_tier", "heal_relic", "heal_best_unupg",
        "smith_best_unupg_tier", "smith_n_unupg", "smith_relic", "deck_size_n", "n_curse",
    ],
}

# Iter 3 uses rich non-embedding context features for clear progression ablation
ITER3_FEATS = {
    "CARD_REWARD": ["card_tier", "card_act_slope"] + [k for k in RICH_CTX_FEATS["CARD_REWARD"] if k not in set(CR_EMB_FEATS)],
    "SHOP": ["shop_card_tier", "relic_tier"] + [k for k in RICH_CTX_FEATS["SHOP"] if k not in set(SH_EMB_FEATS)],
    "REST": RICH_CTX_FEATS["REST"],
    "DECK_UPGRADE": ["up_tier", "up_act_slope"] + [k for k in RICH_CTX_FEATS["DECK_UPGRADE"] if k not in set(DU_EMB_FEATS)],
}


def _feature_reg_group(k: str) -> str:
    """Assign each feature key to its dedicated L2 regularization group."""
    if k not in ("heal_boss_prox", "heal_boss_lowhp") and (
        k.startswith("boss_") or k.startswith("skip_boss_") or k.startswith("heal_boss_")
    ):
        return "reg_boss"
    if (k.startswith("ce") or k.startswith("re")) and k.endswith(("_act", "_hp", "_eng", "_bloat")):
        return "reg_emb_ctx"
    if (
        k.startswith("ce")
        or (k.startswith("re") and "_dp" in k)
        or k in ("max_emb_sim_deck", "mean_emb_sim_deck")
    ):
        return "reg_bilinear"
    return "reg_feat"


# Semantic rule-group decomposition: 6 characters x (4 + 4 + 2 + 3) = 78 linear/bilinear rules (+ up to 24 symbolic residual rules <= 102 <= 120)
RULE_GROUPS: dict[str, list[tuple[str, str, str, list[str]]]] = {
    "CARD_REWARD": [
        (
            "card_tier_and_role",
            "policy_valuation",
            "Mechanistic card valuation, act-slope, cross-screen upgrade tie-in, and set-relative offer priority: favors SpireNet high-tier cards, pre-upgraded cost reductions, and offers beating deck median/p75 quality.",
            [
                "is_pick", "card_tier", "card_tier_act", "card_tier_bloat", "card_act_slope", "rating_c",
                "upgraded", "upgraded_u_tier", "upgraded_u_act_slope",
                "upgraded_cost_red", "upgraded_cost_red_1_to_0", "upgraded_cost_red_2_to_1", "upgraded_var_delta",
                "is_rare", "is_uncommon", "is_colorless", "is_attack", "is_skill", "is_power",
                "atk_act1", "atk_act3", "atk_early_act1", "blk_pre_boss", "pwr_early_act1",
                "pick_is_act1", "pick_is_act2", "pick_is_act3", "pick_early_act1", "pick_pre_boss",
                "is_0cost", "high_cost", "high_cost_3e",
                "has_draw", "draw_need", "has_energy", "energy_need",
                "is_aoe", "aoe_need", "dmg_per_e", "blk_per_e",
            ],
        ),
        (
            "synergy_and_survival",
            "survival_health",
            "Deck role gaps, boss-matched defenses, role-differentiated duplicate decay, and HP-conditioned survival: boosts cards filling block/AoE/boss needs while penalizing Power/Rare duplicates and starter bloat.",
            [
                "gains_block", "gains_block_lowhp", "block_need",
                "dup_cnt", "dup_power", "dup_rare", "dup_lowcost_skill",
                "already_upg_copy", "atk_sat", "pwr_act", "syn_overlap", "pick_bloat", "pick_starter_bloat",
            ] + CR_BOSS_PICK_FEATS,
        ),
        (
            "card_embedding_synergy",
            "policy_valuation",
            "Mechanistic SpireNet 96-d embedding bilinear cross-entity synergy: scores offer-card x drafted-deck (mean/pool/extremal/cosine), offer-card x owned-relic, and embedding-conditioned act/HP/energy/bloat interactions.",
            CR_EMB_FEATS,
        ),
        (
            "skip_discipline",
            "skip_discipline",
            "Nonlinear act-, boss-, deck-quantile-, and offer-strength-conditioned SKIP discipline: skips marginal offers in Acts 2-3 as deck quality/size rises or when the top two offered cards fall below deck median/p75.",
            [
                "is_skip", "skip_act", "skip_is_act1", "skip_is_act2", "skip_is_act3",
                "skip_early_act1", "skip_pre_boss", "skip_floor", "skip_deck_size",
                "skip_bloat", "skip_bloat_sq", "skip_avg_rating", "skip_deck_tier",
                "skip_deck_p50_tier", "skip_deck_p75_tier", "skip_starter_bloat",
                "skip_max_offer_tier", "skip_second_offer_tier", "skip_max_offer_weak",
                "skip_best_minus_deck_p50", "skip_best_minus_deck_p75", "skip_offer_gap_12",
                "skip_upg_frac", "skip_basic_frac",
            ] + CR_BOSS_SKIP_FEATS,
        ),
    ],
    "SHOP": [
        (
            "shop_card_purchase",
            "policy_valuation",
            "Shop card acquisition efficiency & cross-option budget competition: buys high-tier, pre-upgraded, discounted, or colorless cards when value-per-gold clears competing shop relics, gold opportunity cost, and removal lookahead.",
            [
                "is_buy_card", "card_tier", "shop_card_tier", "card_act_slope", "rating_c",
                "upgraded", "upgraded_u_tier", "upgraded_u_act_slope",
                "upgraded_cost_red", "upgraded_cost_red_1_to_0", "upgraded_cost_red_2_to_1", "upgraded_var_delta",
                "is_rare", "is_uncommon", "is_colorless", "is_power", "is_0cost", "high_cost_3e",
                "gains_block_lowhp", "has_draw", "dup_cnt", "already_upg_copy", "syn_overlap",
                "price_norm", "price_frac", "bc_leftover_gold_ratio", "bc_price_ratio", "rem_gold", "bc_log_rem_gold",
                "afford_remove_after", "bc_afford_best_other",
                "bc_best_aff_relic_tier", "bc_has_aff_relic", "bc_num_aff_high_tier",
                "buy_card_act", "bc_is_act1", "bc_is_act2", "bc_is_act3", "bc_early_act1", "bc_pre_boss",
                "buy_card_bloat",
            ],
        ),
        (
            "shop_relic_and_removal",
            "skip_discipline",
            "Shop relic & card-removal prioritization with cross-option competition: prioritizes high-tier, act-sloped relics and curse/worst-card removals scaled by value-per-gold gap, leftover gold ratio, and competing menu offers.",
            [
                "is_buy_relic", "relic_tier", "relic_tier_act", "relic_act_slope",
                "relic_rare", "relic_uncommon", "relic_price_norm", "relic_price_frac",
                "br_leftover_gold_ratio", "br_price_ratio",
                "relic_rem_gold", "br_log_rem_gold", "relic_afford_rem", "br_afford_best_other",
                "br_best_aff_card_tier", "br_num_aff_high_tier",
                "relic_act", "br_is_act1", "br_is_act2", "br_is_act3", "br_early_act1", "br_pre_boss",
                "relic_n_owned", "relic_low_hp", "relic_strike_cnt",
                "is_remove", "rem_price_norm", "rem_price_frac", "rm_leftover_gold_ratio", "rem_cheap_hinge",
                "rem_n_basic", "rem_n_curse", "has_curse", "worst_deck_card_tier",
                "rem_low_tier_cnt", "rem_deck_tier", "rem_deck_size",
                "rem_act", "rm_is_act1", "rm_is_act2", "rm_is_act3", "rm_early_act1", "rm_pre_boss",
                "rem_gold_after", "rm_log_rem_gold", "rm_afford_best_other",
                "rm_vpg_gap_to_best", "rm_best_aff_relic_tier", "rm_best_aff_card_tier", "rm_num_aff_high_tier",
            ],
        ),
        (
            "shop_embedding_synergy",
            "policy_valuation",
            "Mechanistic SpireNet 96-d embedding bilinear shop synergy: scores shop-card x deck/relic, shop-relic x drafted-deck, and embedding-conditioned act/HP/bloat interactions.",
            SH_EMB_FEATS,
        ),
        (
            "shop_leave_economy",
            "skip_discipline",
            "Gold-preservation LEAVE_SHOP discipline: banks gold in Acts 1-2 when best affordable relics/cards and menu value-per-gold underperform deck quality, while spending down gold in late Act 3 (floor >= 44).",
            [
                "is_leave", "leave_gold", "lv_log_gold",
                "leave_act", "lv_is_act1", "lv_is_act2", "lv_is_act3", "lv_early_act1", "lv_pre_boss",
                "leave_floor", "leave_late_act3", "leave_bloat", "leave_deck_tier", "leave_hp",
                "lv_best_aff_relic_tier", "lv_best_aff_card_tier", "lv_num_aff_high_tier",
                "lv_can_aff_remove", "lv_best_shop_vpg",
            ],
        ),
    ],
    "REST": [
        (
            "campfire_heal_frontier",
            "survival_health",
            "Nonlinear boss- and act-conditioned campfire HEAL survival frontier: balances capped heal fraction, HP hinges, pre-boss urgency, boss lethality, deck strength, and healing relics.",
            [
                "is_heal", "heal_hp_ratio", "heal_hp_sq", "heal_eff_frac",
                "heal_low_hinge", "heal_vlow_hinge", "heal_high_hinge",
                "heal_act", "heal_is_act1", "heal_is_act2", "heal_is_act3",
                "heal_early_act1", "heal_pre_boss", "heal_pre_boss_lhp",
                "heal_act_x_hp", "heal_boss_prox", "heal_boss_lowhp",
                "heal_deck_tier", "heal_relic", "heal_best_unupg", "heal_n_unupg",
            ] + REST_BOSS_HEAL_FEATS,
        ),
        (
            "campfire_smith_scaling",
            "survival_health",
            "Campfire SMITH scaling incentive: favors upgrading when high-tier unupgraded cards exist in the deck and HP clears the survival frontier.",
            [
                "is_smith", "smith_hp_ratio", "smith_best_unupg", "smith_best_unupg_tier",
                "smith_n_unupg", "smith_act", "smith_relic",
            ],
        ),
    ],
    "DECK_UPGRADE": [
        (
            "upgrade_tier_and_delta",
            "policy_valuation",
            "Marginal upgrade-delta, within-menu competition, & entity tier priority: prioritizes SpireNet high-upgrade-tier cards, 1->0 and 2->1 cost reductions, per-energy damage/block/draw deltas, keyword upgrades, and top-of-menu gap.",
            [
                "up_tier", "up_act_slope", "up_tier_deck_sz", "up_tier_hp", "up_tier_max_e",
                "card_tier", "rating_c", "is_basic", "is_starter_nonbasic", "is_colorless",
                "cost_red", "cost_red_3e", "cost_red_avg_cost",
                "cost_red_1_to_0", "cost_red_2_to_1", "cost_red_1_to_0_3e", "cost_red_2_to_1_3e", "cost_red_act",
                "dmg_delta", "blk_delta", "drw_delta",
                "dmg_delta_per_e", "blk_delta_per_e", "drw_delta_per_e",
                "dmg_delta_per_e_act", "blk_delta_per_e_act", "drw_delta_per_e_me",
                "magic_var_delta", "desc_changed", "removes_exhaust", "loses_exhaust_or_ethereal",
                "gains_innate", "gains_retain", "gains_innate_act", "gains_retain_act",
            ],
        ),
        (
            "upgrade_context_and_role",
            "skip_discipline",
            "Nonlinear act-, HP-, copy-saturation-, and role-deficit-conditioned upgrade selection: prioritizes first upgrade of core cards, Act-1 frontloaded damage upgrades, and attack/block/draw role deficits.",
            [
                "is_rare", "is_uncommon", "is_power", "is_attack", "is_skill",
                "is_0cost", "high_cost", "gains_block", "has_draw", "has_energy",
                "dmg_delta_act1", "blk_delta_lowhp", "blk_delta_act3",
                "dmg_delta_atk_def", "blk_delta_blk_def", "drw_delta_drw_def",
                "deck_atk_frac_x_atk", "deck_blk_frac_x_blk", "deck_drw_frac_x_drw",
                "is_aoe", "already_upg_copy", "n_upgraded_same_card", "is_first_upgrade_of_card",
                "dup_cnt", "n_unupg_copies", "unupgraded_copies_ratio", "is_only_copy",
                "syn_overlap", "up_act",
                "up_is_act1", "up_is_act2", "up_is_act3", "up_early_act1", "up_pre_boss",
            ],
        ),
        (
            "upgrade_embedding_synergy",
            "policy_valuation",
            "Mechanistic SpireNet 96-d embedding bilinear upgrade synergy: scores candidate-upgrade x drafted-deck (mean/pool/extremal/cosine), candidate-upgrade x owned-relic, and embedding-conditioned context interactions.",
            DU_EMB_FEATS,
        ),
    ],
}


# ---------------------------------------------------------------------------
# Fast Pre-Extracted Joint Convex KL Solver with Separate Regularization Groups
# ---------------------------------------------------------------------------


def _pack_screen_data_for_char(
    ch: str,
    scr: str,
    tr_states: list[dict[str, Any]],
    v22_map: dict[str, dict[str, Any]],
    *,
    prior_card_tiers: dict[str, dict[str, float]],
    prior_up_tiers: dict[str, dict[str, float]],
    prior_relic_tiers: dict[str, dict[str, float]],
    cur_card_tiers: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Pre-extract dense design matrix & entity vocab ONCE per (character, screen)."""
    fkeys = RICH_CTX_FEATS[scr]
    n_f = len(fkeys)
    f_groups = [_feature_reg_group(k) for k in fkeys]

    if scr == "DECK_UPGRADE":
        up_vocab: dict[str, int] = {}
        for st in tr_states:
            for a in st["actions"]:
                c = str(a.get("card", ""))
                if c and c not in up_vocab:
                    up_vocab[c] = len(up_vocab)
        n_e = len(up_vocab)
        d = n_f + 2 * n_e
        X_list, P_list, B_list = [], [], []
        p_up_ch = prior_up_tiers[ch]
        for st in tr_states:
            ctx = advisor.extract_deck_context(st)
            act_c = ctx["act"] - 2.0
            na = len(st["actions"])
            X = np.zeros((na, d), dtype=np.float64)
            B = np.zeros(na, dtype=np.float64)
            for i, a in enumerate(st["actions"]):
                fd = advisor.extract_action_features(st, a, ctx)
                for j, k in enumerate(fkeys):
                    X[i, j] = fd.get(k, 0.0)
                c = str(a.get("card", ""))
                eidx = up_vocab.get(c)
                if eidx is not None:
                    B[i] = float(p_up_ch.get(c, 0.0))
                    X[i, n_f + eidx] = 1.0
                    X[i, n_f + n_e + eidx] = act_c
            X_list.append(X)
            P_list.append(np.array(v22_map[st["state_id"]]["probs"], dtype=np.float64))
            B_list.append(B)
        meta = {"up_vocab": up_vocab, "n_e": n_e}

    elif scr == "CARD_REWARD":
        cr_vocab: dict[str, int] = {}
        for st in tr_states:
            for a in st["actions"]:
                if a["type"] == "PICK_CARD" and "card" in a:
                    c = str(a["card"])
                    if c not in cr_vocab:
                        cr_vocab[c] = len(cr_vocab)
        n_e = len(cr_vocab)
        d = n_f + 2 * n_e
        X_list, P_list, B_list = [], [], []
        p_cr_ch = prior_card_tiers[ch]
        for st in tr_states:
            ctx = advisor.extract_deck_context(st)
            act_c = ctx["act"] - 2.0
            na = len(st["actions"])
            X = np.zeros((na, d), dtype=np.float64)
            B = np.zeros(na, dtype=np.float64)
            for i, a in enumerate(st["actions"]):
                fd = advisor.extract_action_features(st, a, ctx)
                for j, k in enumerate(fkeys):
                    X[i, j] = fd.get(k, 0.0)
                if a["type"] == "PICK_CARD" and "card" in a:
                    c = str(a["card"])
                    eidx = cr_vocab.get(c)
                    if eidx is not None:
                        B[i] = float(p_cr_ch.get(c, 0.0))
                        X[i, n_f + eidx] = 1.0
                        X[i, n_f + n_e + eidx] = act_c
            X_list.append(X)
            P_list.append(np.array(v22_map[st["state_id"]]["probs"], dtype=np.float64))
            B_list.append(B)
        meta = {"cr_vocab": cr_vocab, "n_e": n_e}

    elif scr == "SHOP":
        sc_vocab: dict[str, int] = {}
        rl_vocab: dict[str, int] = {}
        for st in tr_states:
            for a in st["actions"]:
                if a["type"] == "BUY_CARD" and "card" in a:
                    c = str(a["card"])
                    if c not in sc_vocab:
                        sc_vocab[c] = len(sc_vocab)
                elif a["type"] == "BUY_RELIC" and "relic" in a:
                    r = str(a["relic"])
                    if r not in rl_vocab:
                        rl_vocab[r] = len(rl_vocab)
        n_sc = len(sc_vocab)
        n_rl = len(rl_vocab)
        # Jointly solve [context/bilinear, shop_card_delta, relic_tier_delta, relic_act_slope]
        d = n_f + n_sc + 2 * n_rl
        X_list, P_list, B_list = [], [], []
        ct_cur = cur_card_tiers[ch]
        p_cr_ch = prior_card_tiers[ch]
        p_rl_ch = prior_relic_tiers[ch]
        for st in tr_states:
            ctx = advisor.extract_deck_context(st)
            act_c = ctx["act"] - 2.0
            na = len(st["actions"])
            X = np.zeros((na, d), dtype=np.float64)
            B = np.zeros(na, dtype=np.float64)
            for i, a in enumerate(st["actions"]):
                fd = advisor.extract_action_features(st, a, ctx)
                for j, k in enumerate(fkeys):
                    X[i, j] = fd.get(k, 0.0)
                if a["type"] == "BUY_CARD" and "card" in a:
                    c = str(a["card"])
                    eidx = sc_vocab.get(c)
                    if eidx is not None:
                        B[i] = float(ct_cur.get(c, p_cr_ch.get(c, 0.0)))
                        X[i, n_f + eidx] = 1.0
                elif a["type"] == "BUY_RELIC" and "relic" in a:
                    r = str(a["relic"])
                    ridx = rl_vocab.get(r)
                    if ridx is not None:
                        B[i] = float(p_rl_ch.get(r, 0.0))
                        X[i, n_f + n_sc + ridx] = 1.0
                        X[i, n_f + n_sc + n_rl + ridx] = act_c
            X_list.append(X)
            P_list.append(np.array(v22_map[st["state_id"]]["probs"], dtype=np.float64))
            B_list.append(B)
        meta = {"sc_vocab": sc_vocab, "rl_vocab": rl_vocab, "n_sc": n_sc, "n_rl": n_rl}

    else:  # REST
        X_list, P_list, B_list = [], [], []
        for st in tr_states:
            ctx = advisor.extract_deck_context(st)
            na = len(st["actions"])
            X = np.zeros((na, n_f), dtype=np.float64)
            for i, a in enumerate(st["actions"]):
                fd = advisor.extract_action_features(st, a, ctx)
                for j, k in enumerate(fkeys):
                    X[i, j] = fd.get(k, 0.0)
            X_list.append(X)
            P_list.append(np.array(v22_map[st["state_id"]]["probs"], dtype=np.float64))
        meta = {}

    n_states = len(X_list)
    lens = np.array([x.shape[0] for x in X_list], dtype=np.int64)
    starts = np.zeros(n_states, dtype=np.int64)
    if n_states > 1:
        starts[1:] = np.cumsum(lens[:-1])
    state_idx = np.repeat(np.arange(n_states, dtype=np.int64), lens)
    X_cat = np.concatenate(X_list, axis=0)
    P_cat = np.concatenate(P_list, axis=0)
    B_cat = np.concatenate(B_list, axis=0) if B_list else None

    return {
        "ch": ch,
        "scr": scr,
        "fkeys": fkeys,
        "f_groups": f_groups,
        "X_cat": X_cat,
        "P_cat": P_cat,
        "B_cat": B_cat,
        "starts": starts,
        "state_idx": state_idx,
        "n_states": n_states,
        "state_ids": [st["state_id"] for st in tr_states],
        "meta": meta,
    }


def _solve_packed_screen(
    packed_by_ch: dict[str, dict[str, Any]],
    scr: str,
    rcfg: dict[str, float],
    *,
    ont: STS2Ontology,
    prior_card_tiers: dict[str, dict[str, float]],
    prior_up_tiers: dict[str, dict[str, float]],
    prior_relic_tiers: dict[str, dict[str, float]],
    cur_card_tiers: dict[str, dict[str, float]],
    train_ci_ids: set[str] | None = None,
    w_ci: float = 1.0,
    slope_prune_eps: float = 0.12,
    tier_prune_eps: float = 0.02,
    shop_delta_eps: float = 0.04,
) -> dict[str, Any]:
    """Solve all 6 characters in parallel for one screen using pre-packed matrices."""

    def _solve_one(ch: str) -> tuple[str, dict[str, float], dict[str, Any]]:
        pk = packed_by_ch[ch]
        fkeys = pk["fkeys"]
        n_f = len(fkeys)
        meta = pk["meta"]
        sw_st: np.ndarray | None = None
        if train_ci_ids is not None and abs(w_ci - 1.0) > 1e-6:
            sw_st = np.array(
                [w_ci if sid in train_ci_ids else 1.0 for sid in pk["state_ids"]],
                dtype=np.float64,
            )

        feat_regs = np.array([
            rcfg.get(grp, rcfg.get("reg_feat", 0.0001))
            for grp in pk["f_groups"]
        ], dtype=np.float64)

        if scr in ("DECK_UPGRADE", "CARD_REWARD"):
            n_e = meta["n_e"]
            reg_vec = np.concatenate([
                feat_regs,
                np.full(n_e, rcfg["reg_entity"], dtype=np.float64),
                np.full(n_e, rcfg["reg_slope"], dtype=np.float64),
            ])
            w = fit_softmax_kl_packed(
                pk["X_cat"], pk["P_cat"], pk["starts"], pk["state_idx"], pk["n_states"],
                l2_reg=reg_vec, base_cat=pk["B_cat"], state_weights=sw_st,
            )
            w_dict = {k: float(w[j]) for j, k in enumerate(fkeys)}
            if scr == "DECK_UPGRADE":
                w_dict["up_tier"] = 1.0
                w_dict["up_act_slope"] = 1.0
                p_ch = prior_up_tiers[ch]
                vocab = meta["up_vocab"]
            else:
                w_dict["card_tier"] = 1.0
                w_dict["card_act_slope"] = 1.0
                p_ch = prior_card_tiers[ch]
                vocab = meta["cr_vocab"]

            t_out: dict[str, float] = {}
            s_out: dict[str, float] = {}
            for c in sorted(set(p_ch.keys()) | set(vocab.keys())):
                val = float(p_ch.get(c, 0.0))
                if c in vocab:
                    eidx = vocab[c]
                    val += float(w[n_f + eidx])
                    sl = float(w[n_f + n_e + eidx])
                    if abs(sl) >= slope_prune_eps:
                        s_out[c] = round(sl, 3)
                if abs(val) >= tier_prune_eps:
                    t_out[c] = round(val, 3)
            return ch, w_dict, {"tiers": t_out, "slopes": s_out}

        if scr == "SHOP":
            n_sc = meta["n_sc"]
            n_rl = meta["n_rl"]
            reg_vec = np.concatenate([
                feat_regs,
                np.full(n_sc, rcfg["reg_shop_card"], dtype=np.float64),
                np.full(n_rl, rcfg["reg_relic"], dtype=np.float64),
                np.full(n_rl, rcfg["reg_relic_slope"], dtype=np.float64),
            ])
            w = fit_softmax_kl_packed(
                pk["X_cat"], pk["P_cat"], pk["starts"], pk["state_idx"], pk["n_states"],
                l2_reg=reg_vec, base_cat=pk["B_cat"], state_weights=sw_st,
            )
            w_dict = {k: float(w[j]) for j, k in enumerate(fkeys)}
            w_dict["shop_card_tier"] = 1.0
            w_dict["relic_tier"] = 1.0
            w_dict["relic_act_slope"] = 1.0

            ct_cur = cur_card_tiers[ch]
            p_cr_ch = prior_card_tiers[ch]
            p_rl_ch = prior_relic_tiers[ch]
            sc_vocab = meta["sc_vocab"]
            rl_vocab = meta["rl_vocab"]

            sct_out: dict[str, float] = {}
            for c, eidx in sorted(sc_vocab.items()):
                delta_sc = float(w[n_f + eidx])
                if abs(delta_sc) >= shop_delta_eps:
                    base_c = float(ct_cur.get(c, p_cr_ch.get(c, 0.0)))
                    sct_out[c] = round(base_c + delta_sc, 3)

            all_relics = sorted(set(ont.shop_relics[ch]) | set(p_rl_ch.keys()) | set(rl_vocab.keys()))
            rl_out: dict[str, float] = {}
            rls_out: dict[str, float] = {}
            for r in all_relics:
                val = float(p_rl_ch.get(r, 0.0))
                if r in rl_vocab:
                    ridx = rl_vocab[r]
                    val += float(w[n_f + n_sc + ridx])
                    sl = float(w[n_f + n_sc + n_rl + ridx])
                    if abs(sl) >= slope_prune_eps:
                        rls_out[r] = round(sl, 3)
                if abs(val) >= tier_prune_eps:
                    rl_out[r] = round(val, 3)
            return ch, w_dict, {"shop_cards": sct_out, "relics": rl_out, "relic_slopes": rls_out}

        # REST
        w = fit_softmax_kl_packed(
            pk["X_cat"], pk["P_cat"], pk["starts"], pk["state_idx"], pk["n_states"],
            l2_reg=feat_regs, base_cat=None, state_weights=sw_st,
        )
        w_dict = {k: float(w[j]) for j, k in enumerate(fkeys)}
        return ch, w_dict, {}

    cw_out: dict[tuple[str, str], dict[str, float]] = {}
    extra_by_ch: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_solve_one, ch) for ch in CHARACTERS]
        for fut in futs:
            ch, wd, extra = fut.result()
            cw_out[(ch, scr)] = wd
            extra_by_ch[ch] = extra
    return {"ctx_weights": cw_out, "extra": extra_by_ch}


def fit_joint_convex_distillation(
    train_states: list[dict[str, Any]],
    v22_map: dict[str, dict[str, Any]],
    *,
    ont: STS2Ontology,
    prior_card_tiers: dict[str, dict[str, float]],
    prior_up_tiers: dict[str, dict[str, float]],
    prior_relic_tiers: dict[str, dict[str, float]],
    card_emb_axes: dict[str, dict[str, list[float]]],
    relic_emb_axes: dict[str, dict[str, list[float]]],
    screen_regs: dict[str, dict[str, float]] | None = None,
    init_tiers: dict[str, dict[str, dict[str, float]]] | None = None,
    screens_to_fit: tuple[str, ...] = ("DECK_UPGRADE", "CARD_REWARD", "SHOP", "REST"),
) -> dict[str, Any]:
    """Single joint convex KL solve per (character, screen) with separate reg groups & embedding synergy."""
    default_regs: dict[str, dict[str, float]] = {
        "DECK_UPGRADE": {
            "reg_feat": 0.0001, "reg_bilinear": 0.004, "reg_emb_ctx": 0.0015,
            "reg_boss": 0.003, "reg_entity": 0.00015, "reg_slope": 0.0006,
        },
        "CARD_REWARD": {
            "reg_feat": 0.0001, "reg_bilinear": 0.004, "reg_emb_ctx": 0.0015,
            "reg_boss": 0.003, "reg_entity": 0.00012, "reg_slope": 0.0006,
        },
        "SHOP": {
            "reg_feat": 0.0001, "reg_bilinear": 0.005, "reg_emb_ctx": 0.002,
            "reg_boss": 0.003, "reg_shop_card": 0.00035, "reg_relic": 0.0002,
            "reg_relic_slope": 0.0010,
        },
        "REST": {"reg_feat": 0.0015, "reg_boss": 0.005},
    }
    if screen_regs:
        for k, v in screen_regs.items():
            default_regs[k] = {**default_regs[k], **v}

    advisor._ensure_loaded()
    init_ct = (init_tiers or {}).get("card_tiers") or {ch: dict(prior_card_tiers[ch]) for ch in CHARACTERS}
    init_sct = (init_tiers or {}).get("shop_card_tiers") or {ch: dict(init_ct[ch]) for ch in CHARACTERS}
    init_ut = (init_tiers or {}).get("upgrade_tiers") or {ch: dict(prior_up_tiers[ch]) for ch in CHARACTERS}
    init_rt = (init_tiers or {}).get("relic_tiers") or {ch: dict(prior_relic_tiers[ch]) for ch in CHARACTERS}
    init_cat = (init_tiers or {}).get("card_act_tiers") or {ch: {} for ch in CHARACTERS}
    init_uat = (init_tiers or {}).get("upgrade_act_tiers") or {ch: {} for ch in CHARACTERS}
    init_rat = (init_tiers or {}).get("relic_act_tiers") or {ch: {} for ch in CHARACTERS}

    advisor._RULEBOOK = {
        "card_tiers": {ch: dict(init_ct[ch]) for ch in CHARACTERS},
        "shop_card_tiers": {ch: dict(init_sct[ch]) for ch in CHARACTERS},
        "upgrade_tiers": {ch: dict(init_ut[ch]) for ch in CHARACTERS},
        "relic_tiers": {ch: dict(init_rt[ch]) for ch in CHARACTERS},
        "card_act_tiers": {ch: dict(init_cat[ch]) for ch in CHARACTERS},
        "upgrade_act_tiers": {ch: dict(init_uat[ch]) for ch in CHARACTERS},
        "relic_act_tiers": {ch: dict(init_rat[ch]) for ch in CHARACTERS},
        "card_emb_axes": card_emb_axes,
        "relic_emb_axes": relic_emb_axes,
    }

    ctx_weights: dict[tuple[str, str], dict[str, float]] = {}
    final_tiers: dict[str, dict[str, dict[str, float]]] = {
        "card_tiers": {ch: dict(init_ct[ch]) for ch in CHARACTERS},
        "shop_card_tiers": {ch: dict(init_sct[ch]) for ch in CHARACTERS},
        "upgrade_tiers": {ch: dict(init_ut[ch]) for ch in CHARACTERS},
        "relic_tiers": {ch: dict(init_rt[ch]) for ch in CHARACTERS},
        "card_act_tiers": {ch: dict(init_cat[ch]) for ch in CHARACTERS},
        "upgrade_act_tiers": {ch: dict(init_uat[ch]) for ch in CHARACTERS},
        "relic_act_tiers": {ch: dict(init_rat[ch]) for ch in CHARACTERS},
    }

    by_cs: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for st in train_states:
        if st["screen"] in screens_to_fit:
            by_cs[(st["character"], st["screen"])].append(st)

    for scr in screens_to_fit:
        packed_by_ch = {
            ch: _pack_screen_data_for_char(
                ch, scr, by_cs[(ch, scr)], v22_map,
                prior_card_tiers=prior_card_tiers,
                prior_up_tiers=prior_up_tiers,
                prior_relic_tiers=prior_relic_tiers,
                cur_card_tiers=final_tiers["card_tiers"],
            )
            for ch in CHARACTERS
        }
        solved = _solve_packed_screen(
            packed_by_ch, scr, default_regs[scr],
            ont=ont,
            prior_card_tiers=prior_card_tiers,
            prior_up_tiers=prior_up_tiers,
            prior_relic_tiers=prior_relic_tiers,
            cur_card_tiers=final_tiers["card_tiers"],
        )
        ctx_weights.update(solved["ctx_weights"])
        for ch in CHARACTERS:
            ex = solved["extra"][ch]
            if scr == "DECK_UPGRADE":
                final_tiers["upgrade_tiers"][ch] = ex["tiers"]
                final_tiers["upgrade_act_tiers"][ch] = ex["slopes"]
                advisor._RULEBOOK["upgrade_tiers"][ch] = ex["tiers"]
                advisor._RULEBOOK["upgrade_act_tiers"][ch] = ex["slopes"]
            elif scr == "CARD_REWARD":
                final_tiers["card_tiers"][ch] = ex["tiers"]
                final_tiers["card_act_tiers"][ch] = ex["slopes"]
                advisor._RULEBOOK["card_tiers"][ch] = ex["tiers"]
                advisor._RULEBOOK["card_act_tiers"][ch] = ex["slopes"]
            elif scr == "SHOP":
                final_tiers["shop_card_tiers"][ch] = ex["shop_cards"]
                final_tiers["relic_tiers"][ch] = ex["relics"]
                final_tiers["relic_act_tiers"][ch] = ex["relic_slopes"]
                advisor._RULEBOOK["shop_card_tiers"][ch] = ex["shop_cards"]
                advisor._RULEBOOK["relic_tiers"][ch] = ex["relics"]
                advisor._RULEBOOK["relic_act_tiers"][ch] = ex["relic_slopes"]

    return {"ctx_weights": ctx_weights, **final_tiers}


def _is_ood_stress_state(st: dict[str, Any]) -> bool:
    """Identify stress-shifted / boundary-regime states strictly from raw state observables."""
    hp = float(st.get("hp", 60))
    max_hp = max(1.0, float(st.get("max_hp", 70)))
    hp_r = hp / max_hp
    deck_sz = sum(max(1, int(c.get("count", 1))) for c in st.get("deck", []))
    gold = float(st.get("gold", 100))
    n_rel = len(st.get("relics", []))
    return (
        hp_r < 0.35
        or hp_r > 0.85
        or deck_sz < 13
        or deck_sz > 26
        or gold < 60.0
        or gold > 380.0
        or n_rel <= 2
        or n_rel >= 9
    )


def _cvar90(vals: list[float]) -> float:
    if not vals:
        return 0.0
    arr = np.sort(np.asarray(vals, dtype=np.float64))
    k = max(1, int(math.ceil(0.10 * len(arr))))
    return float(np.mean(arr[-k:]))


def _r2_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if denom < 1e-12:
        return 0.0
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / denom)


def compute_train_feature_bounds(
    train_states: list[dict[str, Any]],
    *,
    stride: int = 2,
) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    """Compute training-set [1%, 99%] smooth OOD bounds strictly on train_states."""
    old_fb = advisor._RULEBOOK.get("feature_bounds")
    old_pb = advisor._RULEBOOK.get("pwin_bounds")
    advisor._RULEBOOK["feature_bounds"] = {}
    advisor._RULEBOOK["pwin_bounds"] = {}

    act_vals: dict[str, list[float]] = defaultdict(list)
    emb_vals: list[float] = []
    pw_vals: dict[str, list[float]] = defaultdict(list)

    # Exclude learned entity tier tables themselves from soft-clipping (only bound continuous context/interaction terms)
    _NO_BOUND_ACTION_KEYS = frozenset({
        "bias", "card_tier", "shop_card_tier", "up_tier", "relic_tier",
        "card_act_slope", "up_act_slope", "relic_act_slope", "rating_c",
        "upgraded_u_tier", "upgraded_u_act_slope",
    })
    sub = train_states[:: max(1, stride)]
    for st in sub:
        ctx = advisor.extract_deck_context(st)
        pfd = advisor.extract_pwin_features(st, ctx)
        for k, v in pfd.items():
            if k == "bias" or k.startswith("pwin_boss_") or k in ("is_act1", "is_act2", "is_act3", "is_rest", "is_shop"):
                continue
            pw_vals[k].append(float(v))
        for a in st["actions"]:
            afd = advisor.extract_action_features(st, a, ctx)
            for k, v in afd.items():
                if k in _NO_BOUND_ACTION_KEYS or k.startswith(("boss_", "skip_boss_", "heal_boss_")):
                    continue
                if k.startswith("ce") or (k.startswith("re") and ("_dp" in k or k.endswith(("_act", "_hp", "_bloat")))):
                    emb_vals.append(float(v))
                else:
                    act_vals[k].append(float(v))

    def _summarize(val_map: dict[str, list[float]]) -> dict[str, list[float]]:
        out_b: dict[str, list[float]] = {}
        for k, vs in sorted(val_map.items()):
            if len(vs) < 50:
                continue
            arr = np.asarray(vs, dtype=np.float64)
            # Skip strictly binary {0, 1} indicators
            mn, mx = float(np.min(arr)), float(np.max(arr))
            if mx - mn < 1e-6:
                continue
            if mn >= -1e-9 and mx <= 1.0 + 1e-9:
                uniq = np.unique(arr)
                if len(uniq) <= 2 and all(abs(u) < 1e-6 or abs(u - 1.0) < 1e-6 for u in uniq):
                    continue
            lo = float(np.percentile(arr, 1.0))
            hi = float(np.percentile(arr, 99.0))
            if hi - lo >= 0.05:
                out_b[k] = [round(lo, 3), round(hi, 3)]
        return out_b

    feature_bounds = _summarize(act_vals)
    if emb_vals:
        ea = np.asarray(emb_vals, dtype=np.float64)
        feature_bounds["__emb__"] = [
            round(float(np.percentile(ea, 1.0)), 3),
            round(float(np.percentile(ea, 99.0)), 3),
        ]
    pwin_bounds = _summarize(pw_vals)

    if old_fb is not None:
        advisor._RULEBOOK["feature_bounds"] = old_fb
    if old_pb is not None:
        advisor._RULEBOOK["pwin_bounds"] = old_pb
    return feature_bounds, pwin_bounds


def _precompute_feature_bins(
    X: np.ndarray, *, max_bins: int = 32
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Pre-bin dense feature matrix with 3-decimal rounded edges for bit-exact tree eval."""
    n, d = X.shape
    X_bins = np.zeros((n, d), dtype=np.int16)
    edges_list: list[np.ndarray] = []
    qs = np.linspace(0.03, 0.97, max_bins - 1)
    for j in range(d):
        col = X[:, j]
        if float(np.max(col) - np.min(col)) < 1e-7:
            edges_list.append(np.empty(0, dtype=np.float64))
            continue
        raw_edges = np.quantile(col, qs)
        edges = np.unique(np.round(raw_edges, 3))
        if len(edges) == 0:
            edges_list.append(np.empty(0, dtype=np.float64))
            continue
        # Ensure bin index b <= k iff val <= edges[k]
        X_bins[:, j] = np.searchsorted(edges, col, side="left").astype(np.int16)
        edges_list.append(edges)
    return X_bins, edges_list


def _fit_newton_tree(
    X_bins: np.ndarray,
    edges_list: list[np.ndarray],
    feat_names: list[str],
    g: np.ndarray,
    h: np.ndarray,
    *,
    max_depth: int = 2,
    reg_lambda: float = 30.0,
    min_child_weight: float = 25.0,
    min_gain: float = 0.02,
    max_leaf: float = 0.8,
) -> Any:
    """Fit one compact heavily-regularized Newton regression tree as a human-readable nested dict."""
    n_rows, n_feats = X_bins.shape

    def _build(idx: np.ndarray, depth: int) -> Any:
        G = float(np.sum(g[idx]))
        H = float(np.sum(h[idx]))
        leaf = max(-max_leaf, min(max_leaf, -G / (H + reg_lambda)))
        if depth >= max_depth or H < 2.0 * min_child_weight or len(idx) < 20:
            return round(float(leaf), 4)

        base_sc = (G * G) / (H + reg_lambda)
        best_gain = min_gain
        best_f = -1
        best_b = -1
        g_sub = g[idx]
        h_sub = h[idx]

        for f in range(n_feats):
            edges = edges_list[f]
            n_edges = len(edges)
            if n_edges == 0:
                continue
            b_col = X_bins[idx, f]
            g_hist = np.bincount(b_col, weights=g_sub, minlength=n_edges + 1)
            h_hist = np.bincount(b_col, weights=h_sub, minlength=n_edges + 1)
            G_L = np.cumsum(g_hist[:-1])
            H_L = np.cumsum(h_hist[:-1])
            G_R = G - G_L
            H_R = H - H_L
            valid = (H_L >= min_child_weight) & (H_R >= min_child_weight)
            if not np.any(valid):
                continue
            gains = 0.5 * ((G_L * G_L) / (H_L + reg_lambda) + (G_R * G_R) / (H_R + reg_lambda) - base_sc)
            gains = np.where(valid, gains, -1e9)
            b_star = int(np.argmax(gains))
            if float(gains[b_star]) > best_gain:
                best_gain = float(gains[b_star])
                best_f = f
                best_b = b_star

        if best_f < 0:
            return round(float(leaf), 4)

        left_mask = X_bins[idx, best_f] <= best_b
        idx_l = idx[left_mask]
        idx_r = idx[~left_mask]
        if len(idx_l) == 0 or len(idx_r) == 0:
            return round(float(leaf), 4)
        l_node = _build(idx_l, depth + 1)
        r_node = _build(idx_r, depth + 1)
        # Collapse degenerate split if both children are identical leaves
        if not isinstance(l_node, dict) and not isinstance(r_node, dict) and abs(float(l_node) - float(r_node)) < 1e-4:
            return round(float(leaf), 4)
        return {
            "f": feat_names[best_f],
            "t": round(float(edges_list[best_f][best_b]), 3),
            "l": l_node,
            "r": r_node,
        }

    return _build(np.arange(n_rows, dtype=np.int64), 0)


def _scale_tree_leaves(node: Any, eta: float) -> Any:
    if isinstance(node, dict):
        return {
            "f": node["f"],
            "t": node["t"],
            "l": _scale_tree_leaves(node["l"], eta),
            "r": _scale_tree_leaves(node["r"], eta),
        }
    return round(float(node) * eta, 4)


def _eval_tree_on_matrix(node: Any, X: np.ndarray, col_map: dict[str, int]) -> np.ndarray:
    """Vectorized evaluation of a symbolic tree dict on dense matrix X (matches non_neural_advisor exactly)."""
    out = np.empty(X.shape[0], dtype=np.float64)

    def _rec(nd: Any, mask: np.ndarray) -> None:
        if not np.any(mask):
            return
        if not isinstance(nd, dict):
            out[mask] = float(nd)
            return
        j = col_map[nd["f"]]
        thr = float(nd["t"])
        go_left = mask & (X[:, j] <= thr)
        go_right = mask & (~go_left)
        _rec(nd["l"], go_left)
        _rec(nd["r"], go_right)

    _rec(node, np.ones(X.shape[0], dtype=bool))
    return out


def _collect_tree_features(trees: list[Any]) -> list[str]:
    cnt: Counter[str] = Counter()

    def _walk(nd: Any) -> None:
        if isinstance(nd, dict):
            cnt[str(nd["f"])] += 1
            _walk(nd["l"])
            _walk(nd["r"])

    for tr in trees:
        _walk(tr)
    return [k for k, _ in cnt.most_common(6)]


def fit_symbolic_kl_boosted_trees(
    rb_base: dict[str, Any],
    train_states: list[dict[str, Any]],
    val_states: list[dict[str, Any]],
    v22_map: dict[str, dict[str, Any]],
    ci_ids: set[str],
    train_ci_ids: set[str],
    *,
    w_ci_by_screen: dict[str, float] | None = None,
) -> tuple[dict[tuple[str, str], list[Any]], dict[str, Any]]:
    """Fit heavily-regularized stagewise Newton KL-boosted symbolic conditional residual trees per (char, screen)."""
    advisor._ensure_loaded()
    advisor._RULEBOOK = rb_base
    advisor._RULES_BY_CHAR_SCREEN.clear()
    for r in rb_base["rules"]:
        advisor._RULES_BY_CHAR_SCREEN.setdefault((r["character"], r["screen"]), []).append(r)

    tr_by_cs: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    va_by_cs: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for st in train_states:
        tr_by_cs[(st["character"], st["screen"])].append(st)
    for st in val_states:
        va_by_cs[(st["character"], st["screen"])].append(st)

    def _extract_cell_arrays(
        states_sub: list[dict[str, Any]],
        rules_cs: list[dict[str, Any]],
        fnames: list[str],
    ) -> dict[str, Any]:
        X_rows: list[np.ndarray] = []
        F_rows: list[np.ndarray] = []
        P_rows: list[np.ndarray] = []
        lens: list[int] = []
        is_ci_flags: list[bool] = []
        is_stress_flags: list[bool] = []
        for st in states_sub:
            ctx = advisor.extract_deck_context(st)
            acts = st["actions"]
            feats_list = [advisor.extract_action_features(st, a, ctx) for a in acts]
            lin_sc: list[float] = []
            for fd in feats_list:
                sc = 0.0
                for rule in rules_cs:
                    w_r = float(rule.get("weight", 1.0))
                    terms = rule.get("terms")
                    if isinstance(terms, dict):
                        sc += w_r * advisor._eval_rule_terms(terms, fd)
                lin_sc.append(sc)
            advisor.add_linear_competition_features(feats_list, lin_sc)
            na = len(acts)
            X_st = np.zeros((na, len(fnames)), dtype=np.float64)
            for i, fd in enumerate(feats_list):
                for j, fn in enumerate(fnames):
                    X_st[i, j] = float(fd.get(fn, 0.0))
            X_rows.append(X_st)
            F_rows.append(np.asarray(lin_sc, dtype=np.float64))
            P_rows.append(np.asarray(v22_map[st["state_id"]]["probs"], dtype=np.float64))
            lens.append(na)
            is_ci_flags.append(st["state_id"] in ci_ids)
            is_stress_flags.append(_is_ood_stress_state(st))

        n_st = len(states_sub)
        lens_a = np.asarray(lens, dtype=np.int64)
        starts = np.zeros(n_st, dtype=np.int64)
        if n_st > 1:
            starts[1:] = np.cumsum(lens_a[:-1])
        state_idx = np.repeat(np.arange(n_st, dtype=np.int64), lens_a)
        return {
            "X": np.concatenate(X_rows, axis=0),
            "F0": np.concatenate(F_rows, axis=0),
            "P": np.concatenate(P_rows, axis=0),
            "starts": starts,
            "state_idx": state_idx,
            "lens": lens_a,
            "n_states": n_st,
            "is_ci": np.asarray(is_ci_flags, dtype=bool),
            "is_stress": np.asarray(is_stress_flags, dtype=bool),
            "state_ids": [s["state_id"] for s in states_sub],
        }

    def _kl_per_state_vec(F: np.ndarray, P: np.ndarray, starts: np.ndarray, state_idx: np.ndarray) -> np.ndarray:
        m = np.maximum.reduceat(F, starts)
        lg = F - m[state_idx]
        ex = np.exp(lg)
        Z = np.add.reduceat(ex, starts)
        log_q = lg - np.log(Z)[state_idx]
        p_c = np.clip(P, 1e-12, 1.0)
        per_row = p_c * (np.log(p_c) - log_q)
        return np.add.reduceat(per_row, starts)

    def _val_obj(F_va: np.ndarray, va_pk: dict[str, Any]) -> tuple[float, float, float]:
        kls = _kl_per_state_vec(F_va, va_pk["P"], va_pk["starts"], va_pk["state_idx"])
        ov_kl = float(np.mean(kls))
        ci_mask = va_pk["is_ci"]
        ci_kl = float(np.mean(kls[ci_mask])) if np.any(ci_mask) else ov_kl
        st_mask = ci_mask & va_pk["is_stress"]
        st_kl = float(np.mean(kls[st_mask])) if np.sum(st_mask) >= 5 else ci_kl
        tail_kl = _cvar90(kls[ci_mask].tolist()) if np.any(ci_mask) else _cvar90(kls.tolist())
        obj = 0.30 * ov_kl + 0.40 * ci_kl + 0.15 * st_kl + 0.15 * tail_kl
        return obj, ov_kl, ci_kl

    def _fit_one_cell(ch: str, scr: str) -> tuple[tuple[str, str], list[Any], dict[str, Any]]:
        fnames = TREE_CANDIDATE_FEATS[scr]
        col_map = {k: j for j, k in enumerate(fnames)}
        rules_cs = [r for r in rb_base["rules"] if r["character"] == ch and r["screen"] == scr]
        tr_pk = _extract_cell_arrays(tr_by_cs[(ch, scr)], rules_cs, fnames)
        va_pk = _extract_cell_arrays(va_by_cs[(ch, scr)], rules_cs, fnames)
        X_bins, edges_list = _precompute_feature_bins(tr_pk["X"], max_bins=32)

        w_ci_val = (w_ci_by_screen or {}).get(scr, 1.0)
        if abs(w_ci_val - 1.0) > 1e-6:
            sw_st = np.array([w_ci_val if sid in train_ci_ids else 1.0 for sid in tr_pk["state_ids"]], dtype=np.float64)
            sw_st = sw_st / max(1e-12, float(np.mean(sw_st)))
            sw_row = sw_st[tr_pk["state_idx"]]
        else:
            sw_row = np.ones(tr_pk["X"].shape[0], dtype=np.float64)

        base_obj, base_ov, base_ci = _val_obj(va_pk["F0"], va_pk)

        # Compare heavily regularized depth-2 (up to 18 trees) vs depth-3 (up to 12 trees) on val
        configs = (
            [(2, 18, 0.15, 35.0, 30.0, 0.03), (3, 12, 0.14, 50.0, 45.0, 0.05)]
            if scr != "REST"
            else [(2, 10, 0.12, 40.0, 30.0, 0.04)]
        )
        best_trees: list[Any] = []
        best_obj = base_obj
        best_info: dict[str, Any] = {
            "n_trees": 0, "depth": 0,
            "val_ov_kl_before": round(base_ov, 4), "val_ov_kl_after": round(base_ov, 4),
            "val_ci_kl_before": round(base_ci, 4), "val_ci_kl_after": round(base_ci, 4),
        }

        for depth, n_rounds, eta, reg_lam, min_cw, min_g in configs:
            F_tr = tr_pk["F0"].copy()
            F_va = va_pk["F0"].copy()
            cand_trees: list[Any] = []
            local_best_obj = base_obj
            local_best_k = 0
            local_best_ov, local_best_ci = base_ov, base_ci
            stale = 0

            for rd in range(n_rounds):
                m = np.maximum.reduceat(F_tr, tr_pk["starts"])
                ex = np.exp(F_tr - m[tr_pk["state_idx"]])
                Z = np.add.reduceat(ex, tr_pk["starts"])
                Q = ex / Z[tr_pk["state_idx"]]
                g = sw_row * (Q - tr_pk["P"])
                h = sw_row * np.maximum(Q * (1.0 - Q), 1e-4)

                tr_raw = _fit_newton_tree(
                    X_bins, edges_list, fnames, g, h,
                    max_depth=depth, reg_lambda=reg_lam, min_child_weight=min_cw,
                    min_gain=min_g, max_leaf=0.8,
                )
                if not isinstance(tr_raw, dict):
                    break
                tr_scaled = _scale_tree_leaves(tr_raw, eta)
                F_tr = F_tr + _eval_tree_on_matrix(tr_scaled, tr_pk["X"], col_map)
                F_va = F_va + _eval_tree_on_matrix(tr_scaled, va_pk["X"], col_map)
                cand_trees.append(tr_scaled)

                cur_obj, cur_ov, cur_ci = _val_obj(F_va, va_pk)
                if cur_obj < local_best_obj - 5e-4:
                    local_best_obj = cur_obj
                    local_best_k = rd + 1
                    local_best_ov, local_best_ci = cur_ov, cur_ci
                    stale = 0
                else:
                    stale += 1
                    if stale >= 4:
                        break

            # Require a meaningful net improvement over base (at least 0.0015 nats) to keep trees
            if local_best_k > 0 and local_best_obj < best_obj - 0.0015:
                best_obj = local_best_obj
                best_trees = cand_trees[:local_best_k]
                best_info = {
                    "n_trees": local_best_k,
                    "depth": depth,
                    "val_ov_kl_before": round(base_ov, 4),
                    "val_ov_kl_after": round(local_best_ov, 4),
                    "val_ci_kl_before": round(base_ci, 4),
                    "val_ci_kl_after": round(local_best_ci, 4),
                    "top_features": _collect_tree_features(best_trees),
                }
        return (ch, scr), best_trees, best_info

    trees_out: dict[tuple[str, str], list[Any]] = {}
    summary_out: dict[str, Any] = {}
    tasks = [(ch, scr) for scr in SCREENS for ch in CHARACTERS]
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_fit_one_cell, ch, scr) for ch, scr in tasks]
        for fut in futs:
            (ch, scr), trs, info = fut.result()
            trees_out[(ch, scr)] = trs
            summary_out[f"{ch}_{scr}"] = info
            print(
                f"  [trees {ch:11s} {scr:12s}] k={info['n_trees']:2d} (d={info['depth']}) | "
                f"val_ov_kl: {info['val_ov_kl_before']:.4f}->{info['val_ov_kl_after']:.4f} | "
                f"val_ci_kl: {info['val_ci_kl_before']:.4f}->{info['val_ci_kl_after']:.4f}"
            )
    return trees_out, summary_out


def assemble_rulebook_from_weights(
    iter_idx: int,
    ctx_weights: dict[tuple[str, str], dict[str, float]],
    *,
    card_tiers: dict[str, dict[str, float]],
    shop_card_tiers: dict[str, dict[str, float]],
    upgrade_tiers: dict[str, dict[str, float]],
    relic_tiers: dict[str, dict[str, float]],
    card_act_tiers: dict[str, dict[str, float]],
    upgrade_act_tiers: dict[str, dict[str, float]],
    relic_act_tiers: dict[str, dict[str, float]],
    card_emb_axes: dict[str, dict[str, list[float]]],
    relic_emb_axes: dict[str, dict[str, list[float]]],
    emb_axis_summaries: dict[str, Any],
    pwin_models: dict[str, dict[str, float]],
    feature_effects: dict[str, Any],
    probe_classifier: dict[str, Any],
    mech_features: list[dict[str, Any]],
    feature_bounds: dict[str, list[float]] | None = None,
    pwin_bounds: dict[str, list[float]] | None = None,
    pwin_trees: dict[str, list[Any]] | None = None,
    symbolic_trees: dict[tuple[str, str], list[Any]] | None = None,
    logit_calibration: dict[str, dict[str, float]] | None = None,
    prune_eps: float = 0.0,
    bilinear_prune_eps: float = 0.0,
) -> dict[str, Any]:
    """Assemble protocol-valid human-readable rulebook dict from fitted weights, tiers & symbolic trees."""
    feat_lookup: dict[tuple[str, str], str] = {}
    hyp_lookup: dict[str, str] = {}
    for mf in mech_features:
        if mf.get("is_artifact", False):
            continue
        fid = mf["feature_id"]
        hyp_lookup[fid] = mf["hypothesis"]
        for role_tag in ("policy_valuation", "skip_discipline", "survival_health"):
            if role_tag in fid:
                feat_lookup[(mf["character"], role_tag)] = fid

    rules: list[dict[str, Any]] = []
    for ch in CHARACTERS:
        for scr in SCREENS:
            w_dict = ctx_weights[(ch, scr)]
            for gname, ftag, default_hyp, gkeys in RULE_GROUPS[scr]:
                is_emb_group = "embedding_synergy" in gname
                eps = bilinear_prune_eps if is_emb_group else prune_eps
                ndig = 3 if is_emb_group else 4
                terms = {}
                for k in gkeys:
                    if k in w_dict and abs(w_dict[k]) >= eps:
                        terms[k] = round(float(w_dict[k]), ndig)
                if not terms:
                    continue
                fid = feat_lookup.get((ch, ftag))
                hyp = f"[{ch} / {scr}] {default_hyp}"
                if iter_idx >= 4 and fid and fid in hyp_lookup:
                    hyp = f"[{ch} / {scr}] {default_hyp} (Mechanistic link: {hyp_lookup[fid]})"
                rule_entry: dict[str, Any] = {
                    "rule_id": f"{ch.lower()}_{scr.lower()}_{gname}",
                    "character": ch,
                    "screen": scr,
                    "hypothesis": hyp,
                    "weight": 1.0,
                    "terms": terms,
                }
                if fid:
                    rule_entry["feature_id"] = fid
                rules.append(rule_entry)

            # Append compact symbolic conditional residual tree rule (at most 1 per char x screen -> total <= 102)
            trs = (symbolic_trees or {}).get((ch, scr), [])
            if trs:
                top_f = ", ".join(_collect_tree_features(trs)[:4])
                ftag_r = "survival_health" if scr == "REST" else "policy_valuation"
                fid_r = feat_lookup.get((ch, ftag_r))
                res_entry: dict[str, Any] = {
                    "rule_id": f"{ch.lower()}_{scr.lower()}_symbolic_residual",
                    "character": ch,
                    "screen": scr,
                    "hypothesis": (
                        f"[{ch} / {scr}] Stagewise KL-boosted symbolic conditional residual "
                        f"({len(trs)} shallow trees over {top_f}) capturing nonlinear threshold "
                        f"and cross-option competition interactions."
                    ),
                    "weight": 1.0,
                    "trees": trs,
                }
                if fid_r:
                    res_entry["feature_id"] = fid_r
                rules.append(res_entry)

    rb_out: dict[str, Any] = {
        "version": "1.0",
        "iteration": iter_idx,
        "rules": rules,
        "card_tiers": card_tiers,
        "shop_card_tiers": shop_card_tiers,
        "upgrade_tiers": upgrade_tiers,
        "relic_tiers": relic_tiers,
        "card_act_tiers": card_act_tiers,
        "upgrade_act_tiers": upgrade_act_tiers,
        "relic_act_tiers": relic_act_tiers,
        "card_emb_axes": card_emb_axes,
        "relic_emb_axes": relic_emb_axes,
        "emb_axis_summaries": emb_axis_summaries,
        "pwin_models": pwin_models,
        "feature_effects": feature_effects,
        "probe_classifier": probe_classifier,
    }
    if feature_bounds:
        rb_out["feature_bounds"] = feature_bounds
    if pwin_bounds:
        rb_out["pwin_bounds"] = pwin_bounds
    if pwin_trees:
        rb_out["pwin_trees"] = pwin_trees
    if logit_calibration:
        rb_out["logit_calibration"] = logit_calibration
    return rb_out


def fit_pwin_models(
    train_states: list[dict[str, Any]],
    val_states: list[dict[str, Any]],
    v22_map: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, float]], dict[str, list[Any]]]:
    """Fit OOD-bounded probability-calibrated logistic P(Win) model + shallow depth-2 symbolic residual trees.

    Directly minimizes hybrid probability MSE + BCE with separate L2 regularization on core,
    embedding, and boss features (stronger shrinkage on boss one-hots), tuned on a blend of
    IID val R2, out-of-regime stress val R2, and worst-boss val R2.
    """
    pkeys = (
        [
            "bias", "hp_ratio", "hp_ratio_sq", "low_hp_hinge", "very_low_hp",
            "act", "is_act1", "is_act2", "is_act3", "act_x_hp", "hp_x_deck_tier", "floor",
            "deck_size_n", "deck_bloat", "avg_rating", "deck_mean_tier", "deck_p50_tier",
            "deck_p75_tier", "deck_top3_tier", "deck_worst_tier",
            "deck_relic_tier_sum", "deck_relic_mean_tier", "deck_block_frac", "deck_draw_frac",
            "deck_starter_bloat", "upg_frac", "basic_frac",
            "n_curse", "n_relics", "log_n_relics", "gold_norm", "log_gold",
            "max_energy_extra", "is_rest", "is_shop",
        ]
        + [f"pwin_de{k}" for k in range(N_CARD_AXES)]
        + [f"pwin_re{k}" for k in range(N_RELIC_AXES)]
        + [f"pwin_boss_{s}" for s in BOSS_SLUGS]
    )
    tree_pkeys = [
        "hp_ratio", "low_hp_hinge", "act", "floor", "act_x_hp", "hp_x_deck_tier",
        "deck_size_n", "deck_bloat", "deck_mean_tier", "deck_p50_tier", "deck_p75_tier",
        "deck_top3_tier", "deck_worst_tier", "deck_relic_tier_sum", "deck_relic_mean_tier",
        "deck_block_frac", "deck_draw_frac", "deck_starter_bloat", "upg_frac",
        "n_curse", "log_n_relics", "log_gold", "max_energy_extra", "is_rest", "is_shop",
    ]
    col_map_t = {k: j for j, k in enumerate(tree_pkeys)}

    def _extract_row(st: dict[str, Any], keys: list[str]) -> list[float]:
        ctx = advisor.extract_deck_context(st)
        fd = advisor.extract_pwin_features(st, ctx)
        return [float(fd.get(k, 0.0)) for k in keys]

    def _pwin_reg_mult(k: str) -> float:
        if k == "bias":
            return 0.0
        if k.startswith("pwin_boss_"):
            return 15.0
        if k.startswith(("pwin_de", "pwin_re")):
            return 3.0
        return 1.0

    reg_mult = np.array([_pwin_reg_mult(k) for k in pkeys], dtype=np.float64)

    def _fit_one_char(ch: str) -> tuple[str, dict[str, float], list[Any]]:
        tr_ch = [s for s in train_states if s["character"] == ch]
        va_ch = [s for s in val_states if s["character"] == ch]
        X_tr = np.array([_extract_row(s, pkeys) for s in tr_ch], dtype=np.float64)
        y_tr = np.array([min(0.999, max(0.001, float(v22_map[s["state_id"]]["pwin"]))) for s in tr_ch], dtype=np.float64)
        X_va = np.array([_extract_row(s, pkeys) for s in va_ch], dtype=np.float64)
        pw_va = np.array([float(v22_map[s["state_id"]]["pwin"]) for s in va_ch], dtype=np.float64)
        va_stress = np.array([_is_ood_stress_state(s) for s in va_ch], dtype=bool)
        va_bosses = [str(s.get("boss", "")) for s in va_ch]

        def _ood_val_r2(z_va: np.ndarray) -> tuple[float, float, float]:
            pred = 1.0 / (1.0 + np.exp(-np.clip(z_va, -10.0, 10.0)))
            iid_r2 = _r2_np(pw_va, pred)
            st_r2 = _r2_np(pw_va[va_stress], pred[va_stress]) if int(np.sum(va_stress)) >= 20 else iid_r2
            boss_r2s: list[float] = []
            for b in set(va_bosses):
                idx_b = [i for i, bb in enumerate(va_bosses) if bb == b]
                if len(idx_b) >= 25:
                    boss_r2s.append(_r2_np(pw_va[idx_b], pred[idx_b]))
            wb_r2 = min(boss_r2s) if boss_r2s else iid_r2
            blend = 0.50 * iid_r2 + 0.30 * st_r2 + 0.20 * wb_r2
            return blend, iid_r2, st_r2

        inv_n = 1.0 / max(1, len(tr_ch))
        best_w = np.zeros(len(pkeys), dtype=np.float64)
        best_blend = -1e9
        best_iid = -1e9
        best_st = -1e9
        best_reg = 0.002

        for reg_core in (1e-5, 5e-5, 2e-4, 8e-4, 3e-3, 1.2e-2):
            rvec = reg_core * reg_mult

            def _obj(w: np.ndarray) -> tuple[float, np.ndarray]:
                z = np.clip(X_tr @ w, -10.0, 10.0)
                p = 1.0 / (1.0 + np.exp(-z))
                diff = p - y_tr
                mse = 0.5 * float(np.mean(diff * diff))
                bce = float(np.mean(np.logaddexp(0.0, z) - y_tr * z))
                loss = 0.70 * mse + 0.30 * bce + 0.5 * float(np.sum(rvec * (w * w)))
                d_z = 0.70 * diff * p * (1.0 - p) + 0.30 * diff
                grad = (X_tr.T @ d_z) * inv_n + rvec * w
                return loss, grad

            res = minimize(_obj, np.zeros(len(pkeys), dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 500, "ftol": 1e-11})
            bl, iid_r2, st_r2 = _ood_val_r2(X_va @ res.x)
            if bl > best_blend:
                best_blend = bl
                best_iid = iid_r2
                best_st = st_r2
                best_w = res.x.copy()
                best_reg = reg_core

        w_dict = {
            k: round(float(best_w[i]), 4)
            for i, k in enumerate(pkeys)
            if abs(float(best_w[i])) >= 1e-3 or k == "bias"
        }
        w_clean = np.array([float(w_dict.get(k, 0.0)) for k in pkeys], dtype=np.float64)

        # Stage 2: Fit shallow depth-2 symbolic residual trees on top of linear logit z
        t_idx = [pkeys.index(k) for k in tree_pkeys]
        Xt_tr = X_tr[:, t_idx]
        Xt_va = X_va[:, t_idx]
        Xt_bins, t_edges = _precompute_feature_bins(Xt_tr, max_bins=24)

        z_tr = X_tr @ w_clean
        z_va = X_va @ w_clean
        cur_blend, cur_iid, cur_st = _ood_val_r2(z_va)
        best_t_blend = cur_blend
        best_t_iid, best_t_st = cur_iid, cur_st
        best_k = 0
        cand_trees: list[Any] = []
        stale = 0

        for rd in range(12):
            p = 1.0 / (1.0 + np.exp(-np.clip(z_tr, -10.0, 10.0)))
            ps = np.maximum(p * (1.0 - p), 1e-4)
            # Exact gradient & Gauss-Newton Hessian of 0.70 * 0.5*(p-y)^2 + 0.30 * BCE
            g = 0.70 * (p - y_tr) * ps + 0.30 * (p - y_tr)
            h = 0.70 * (ps * ps) + 0.30 * ps
            tr_raw = _fit_newton_tree(
                Xt_bins, t_edges, tree_pkeys, g, h,
                max_depth=2, reg_lambda=45.0, min_child_weight=25.0,
                min_gain=0.005, max_leaf=0.6,
            )
            if not isinstance(tr_raw, dict):
                break
            tr_sc = _scale_tree_leaves(tr_raw, 0.16)
            z_tr = z_tr + _eval_tree_on_matrix(tr_sc, Xt_tr, col_map_t)
            z_va = z_va + _eval_tree_on_matrix(tr_sc, Xt_va, col_map_t)
            cand_trees.append(tr_sc)
            bl, iid_r2, st_r2 = _ood_val_r2(z_va)
            if bl > best_t_blend + 1e-4:
                best_t_blend = bl
                best_t_iid, best_t_st = iid_r2, st_r2
                best_k = rd + 1
                stale = 0
            else:
                stale += 1
                if stale >= 3:
                    break

        kept_trees = cand_trees[:best_k] if (best_k > 0 and best_t_blend > cur_blend + 0.0015) else []
        print(
            f"  [pwin {ch:12s}] reg={best_reg:.4f} lin_val_R2={best_iid:.4f} (stress={best_st:.4f}) -> "
            f"+{len(kept_trees)} trees: val_R2={best_t_iid if kept_trees else cur_iid:.4f} "
            f"(stress={best_t_st if kept_trees else cur_st:.4f})"
        )
        return ch, w_dict, kept_trees

    out_models: dict[str, dict[str, float]] = {}
    out_trees: dict[str, list[Any]] = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        for ch, wd, trs in [f.result() for f in [ex.submit(_fit_one_char, c) for c in CHARACTERS]]:
            out_models[ch] = wd
            if trs:
                out_trees[ch] = trs
    return out_models, out_trees


# ---------------------------------------------------------------------------
# Probe Classifier (strictly preserved sign-constrained + LOFO/LOSO CV Gate)
# ---------------------------------------------------------------------------

PROBE_ARTIFACT_FEATURES: list[tuple[str, tuple[float, float]]] = [
    ("bias", (-6.0, 6.0)),
    ("context_blindness", (0.0, 8.0)),
    ("pairwise_inversion_rate", (0.0, 8.0)),
    ("chosen_utility_regret", (0.0, 8.0)),
    ("wrong_polarity_pick", (0.0, 8.0)),
    ("polarity_deficit", (0.0, 8.0)),
    ("directional_violation", (0.0, 8.0)),
    ("advisor_v22_js", (0.0, 8.0)),
    ("polarity_corr", (-8.0, 0.0)),
    ("aligned_logit_l1", (-8.0, 0.0)),
    ("aligned_js_div", (-8.0, 0.0)),
    ("aligned_action_flipped", (-8.0, 0.0)),
    ("sensitivity_to_context_ratio", (-8.0, 0.0)),
    ("abs_dpwin", (-8.0, 0.0)),
    ("abs_dvalue", (-8.0, 0.0)),
    ("counterintuitive_margin_signal", (-8.0, 0.0)),
]

PROBE_EMERGENCE_FEATURES: list[tuple[str, tuple[float, float]]] = [
    ("bias", (-5.0, 5.0)),
    ("polarity_corr", (0.0, 6.0)),
    ("aligned_logit_l1", (0.0, 6.0)),
    ("aligned_js_div", (0.0, 6.0)),
    ("aligned_action_flipped", (0.0, 6.0)),
    ("sensitivity_to_context_ratio", (0.0, 6.0)),
    ("abs_dpwin", (0.0, 6.0)),
    ("abs_dvalue", (0.0, 6.0)),
    ("mean_margin", (0.0, 6.0)),
    ("counterintuitive_margin_signal", (0.0, 6.0)),
    ("context_blindness", (-6.0, 0.0)),
    ("pairwise_inversion_rate", (-6.0, 0.0)),
    ("chosen_utility_regret", (-6.0, 0.0)),
    ("wrong_polarity_pick", (-6.0, 0.0)),
    ("polarity_deficit", (-6.0, 0.0)),
    ("directional_violation", (-6.0, 0.0)),
    ("advisor_v22_js", (-6.0, 0.0)),
]


def _gen_behavioral_quality(fd: dict[str, float]) -> float:
    return (
        0.35 * fd["aligned_logit_l1"]
        + 1.60 * fd["aligned_js_div"]
        + 1.20 * fd["abs_dpwin"]
        + 0.40 * fd["abs_dvalue"]
        + 0.12 * fd["mean_margin"]
        + 0.90 * fd["polarity_corr"]
        + 0.45 * fd["counterintuitive_margin_signal"]
        - 1.80 * fd["pairwise_inversion_rate"]
        - 1.20 * fd["wrong_polarity_pick"]
        - 2.20 * fd["context_blindness"]
        - 1.80 * fd["directional_violation"]
    )


def compute_empirical_emergence(probe: dict[str, Any], probe_rec: dict[str, Any]) -> float:
    gens = probe_rec["generations"]
    ordered = sorted(gens.values(), key=lambda g: float(g["a10_wr"]))
    if len(ordered) < 2:
        return 0.0

    q_vals: list[float] = []
    wrs: list[float] = []
    for g in ordered:
        p_in = {
            "probe_id": probe["probe_id"],
            "character": probe["character"],
            "screen": probe["screen"],
            "state_a": probe["state_a"],
            "state_b": probe["state_b"],
            "v22_outputs": {
                "state_a": g["state_a"],
                "state_b": g["state_b"],
            },
        }
        fd_g = advisor.extract_probe_diagnostics(p_in)
        q_vals.append(_gen_behavioral_quality(fd_g))
        wrs.append(float(g["a10_wr"]))

    delta_q = q_vals[-1] - q_vals[0]
    if len(q_vals) >= 3 and float(np.std(q_vals)) > 1e-6:
        sp = float(spearmanr(wrs, q_vals).statistic)
        mono = sp if math.isfinite(sp) else 0.0
    else:
        mono = math.tanh(delta_q)

    return float(delta_q + 0.65 * q_vals[-1] + 0.50 * mono)


def _fit_sign_constrained_logistic(
    X: np.ndarray,
    y: np.ndarray,
    bounds: list[tuple[float, float]],
    *,
    l2_reg: float = 0.05,
) -> np.ndarray:
    n, d = X.shape
    n_pos = max(1.0, float(np.sum(y == 1)))
    n_neg = max(1.0, float(np.sum(y == 0)))
    sw = np.where(y == 1, 0.5 * n / n_pos, 0.5 * n / n_neg)
    reg_mask = np.ones(d, dtype=np.float64)
    reg_mask[0] = 0.0

    def _obj(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = np.clip(X @ w, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        ll = np.logaddexp(0.0, z) - y * z
        loss = float(np.mean(sw * ll)) + 0.5 * l2_reg * float(np.sum(reg_mask * (w * w)))
        grad = (X.T @ (sw * (p - y))) / n + l2_reg * reg_mask * w
        return loss, grad

    w0 = np.zeros(d, dtype=np.float64)
    res = minimize(_obj, w0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 500, "ftol": 1e-11})
    return res.x


def _fit_sign_constrained_ridge(
    X: np.ndarray,
    y: np.ndarray,
    bounds: list[tuple[float, float]],
    *,
    l2_reg: float = 0.25,
) -> np.ndarray:
    n, d = X.shape
    reg_mask = np.ones(d, dtype=np.float64)
    reg_mask[0] = 0.0

    def _obj(w: np.ndarray) -> tuple[float, np.ndarray]:
        r = X @ w - y
        loss = 0.5 * float(np.mean(r * r)) + 0.5 * l2_reg * float(np.sum(reg_mask * (w * w)))
        grad = (X.T @ r) / n + l2_reg * reg_mask * w
        return loss, grad

    w0 = np.zeros(d, dtype=np.float64)
    res = minimize(_obj, w0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 500, "ftol": 1e-11})
    return res.x


def eval_existing_probe_classifier(
    pc_params: dict[str, Any],
    probes: list[dict[str, Any]],
    probe_multigen: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate a fixed probe_classifier parameter dict on held-out test split."""
    art_terms = pc_params.get("artifact_terms", {})
    em_terms = pc_params.get("emergence_terms", {})
    thresh = float(pc_params.get("threshold", 0.5))
    art_pen = float(pc_params.get("emergence_artifact_penalty", 0.0))

    y_true, probs, em_true, em_pred = [], [], [], []
    by_family = defaultdict(list)
    by_screen = defaultdict(list)
    for p in probes:
        if p["split"] != "test":
            continue
        pid = p["probe_id"]
        rec = probe_multigen[pid]
        v22_key = [k for k in rec["generations"] if k.startswith("v2.2")][0]
        pin = {
            "probe_id": pid,
            "character": p["character"],
            "screen": p["screen"],
            "state_a": p["state_a"],
            "state_b": p["state_b"],
            "v22_outputs": {
                "state_a": rec["generations"][v22_key]["state_a"],
                "state_b": rec["generations"][v22_key]["state_b"],
            },
        }
        fd = advisor.extract_probe_diagnostics(pin)
        z = max(-12.0, min(12.0, advisor._eval_rule_terms(art_terms, fd)))
        ap = 1.0 / (1.0 + math.exp(-z))
        em = advisor._eval_rule_terms(em_terms, fd) - art_pen * ap
        yt = 1 if p["gt_label"] == "artifact" else 0
        y_true.append(yt)
        probs.append(ap)
        em_true.append(compute_empirical_emergence(p, rec))
        em_pred.append(em)
        ok = 1.0 if ((1 if ap >= thresh else 0) == yt) else 0.0
        by_family[p["family"]].append(ok)
        by_screen[p["screen"]].append(ok)

    preds = [1 if x >= thresh else 0 for x in probs]
    macro_f1 = float(f1_score(y_true, preds, average="macro"))
    auroc = float(roc_auc_score(y_true, probs))
    rho_em = float(spearmanr(em_pred, em_true).statistic)
    art_recall = float(np.mean([preds[i] == 1 for i in range(len(y_true)) if y_true[i] == 1]))
    prin_recall = float(np.mean([preds[i] == 0 for i in range(len(y_true)) if y_true[i] == 0]))
    return {
        "n_test_probes": len(y_true),
        "macro_f1": round(macro_f1, 4),
        "auroc": round(auroc, 4),
        "artifact_recall": round(art_recall, 4),
        "principle_recall": round(prin_recall, 4),
        "emergence_spearman_rho": round(rho_em, 4),
        "combined_score": round(0.5 * (macro_f1 + rho_em), 4),
        "accuracy_by_family": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_family.items())},
        "accuracy_by_screen": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_screen.items())},
    }


def fit_and_eval_probe_classifier(
    probes: list[dict[str, Any]],
    probe_multigen: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train sign-constrained, screen-shortcut-free probe classifier with LOFO & LOSO CV."""
    art_keys = [k for k, _ in PROBE_ARTIFACT_FEATURES]
    art_bounds = [b for _, b in PROBE_ARTIFACT_FEATURES]
    em_keys = [k for k, _ in PROBE_EMERGENCE_FEATURES]
    em_bounds = [b for _, b in PROBE_EMERGENCE_FEATURES]

    rows: list[dict[str, Any]] = []
    for p in probes:
        pid = p["probe_id"]
        rec = probe_multigen[pid]
        v22_key = [k for k in rec["generations"] if k.startswith("v2.2")][0]
        v22_out = {
            "state_a": rec["generations"][v22_key]["state_a"],
            "state_b": rec["generations"][v22_key]["state_b"],
        }
        probe_input = {
            "probe_id": pid,
            "character": p["character"],
            "screen": p["screen"],
            "state_a": p["state_a"],
            "state_b": p["state_b"],
            "v22_outputs": v22_out,
        }
        fd = advisor.extract_probe_diagnostics(probe_input)
        y_a = 1 if p["gt_label"] == "artifact" else 0
        y_e = compute_empirical_emergence(p, rec)
        rows.append({
            "probe_id": pid,
            "screen": p["screen"],
            "family": p["family"],
            "character": p["character"],
            "split": p["split"],
            "xa": [fd[k] for k in art_keys],
            "xe": [fd[k] for k in em_keys],
            "ya": y_a,
            "ye": y_e,
            "fd": fd,
        })

    def _split_arrays(sub: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.array([r["xa"] for r in sub], dtype=np.float64),
            np.array([r["xe"] for r in sub], dtype=np.float64),
            np.array([r["ya"] for r in sub], dtype=np.float64),
            np.array([r["ye"] for r in sub], dtype=np.float64),
        )

    tr_rows = [r for r in rows if r["split"] == "train"]
    va_rows = [r for r in rows if r["split"] == "val"]
    te_rows = [r for r in rows if r["split"] == "test"]

    Xa_tr, Xe_tr, ya_tr, ye_tr = _split_arrays(tr_rows)
    Xa_va, Xe_va, ya_va, ye_va = _split_arrays(va_rows)
    Xa_te, Xe_te, ya_te, ye_te = _split_arrays(te_rows)

    best_l2_art = 0.03
    best_va_f1 = -1.0
    for cand_l2 in (0.005, 0.015, 0.03, 0.08, 0.20):
        w_a = _fit_sign_constrained_logistic(Xa_tr, ya_tr, art_bounds, l2_reg=cand_l2)
        p_va = 1.0 / (1.0 + np.exp(-np.clip(Xa_va @ w_a, -12.0, 12.0)))
        f1_va = float(f1_score(ya_va, (p_va >= 0.5).astype(int), average="macro"))
        if f1_va > best_va_f1 + 1e-6:
            best_va_f1 = f1_va
            best_l2_art = cand_l2

    w_art = _fit_sign_constrained_logistic(Xa_tr, ya_tr, art_bounds, l2_reg=best_l2_art)

    best_l2_em = 0.15
    best_art_pen = 0.5
    best_va_rho = -2.0
    p_va_art = 1.0 / (1.0 + np.exp(-np.clip(Xa_va @ w_art, -12.0, 12.0)))
    for cand_l2 in (0.03, 0.10, 0.25, 0.60, 1.50):
        w_e = _fit_sign_constrained_ridge(Xe_tr, ye_tr, em_bounds, l2_reg=cand_l2)
        base_em = Xe_va @ w_e
        for pen in (0.0, 0.5, 1.0, 1.5, 2.0):
            rho_va = float(spearmanr(base_em - pen * p_va_art, ye_va).statistic)
            if math.isfinite(rho_va) and rho_va > best_va_rho + 1e-6:
                best_va_rho = rho_va
                best_l2_em = cand_l2
                best_art_pen = pen

    w_em = _fit_sign_constrained_ridge(Xe_tr, ye_tr, em_bounds, l2_reg=best_l2_em)

    for i, (k, (lo, hi)) in enumerate(PROBE_ARTIFACT_FEATURES):
        assert lo - 1e-7 <= w_art[i] <= hi + 1e-7, f"Artifact sign violation for {k}: {w_art[i]}"
    for i, (k, (lo, hi)) in enumerate(PROBE_EMERGENCE_FEATURES):
        assert lo - 1e-7 <= w_em[i] <= hi + 1e-7, f"Emergence sign violation for {k}: {w_em[i]}"

    probs_te = 1.0 / (1.0 + np.exp(-np.clip(Xa_te @ w_art, -12.0, 12.0)))
    preds_te = (probs_te >= 0.5).astype(int)
    em_pred_te = Xe_te @ w_em - best_art_pen * probs_te

    macro_f1 = float(f1_score(ya_te, preds_te, average="macro"))
    auroc = float(roc_auc_score(ya_te, probs_te))
    rho_em = float(spearmanr(em_pred_te, ye_te).statistic)
    art_recall = float(np.mean([preds_te[i] == 1 for i in range(len(ya_te)) if ya_te[i] == 1]))
    prin_recall = float(np.mean([preds_te[i] == 0 for i in range(len(ya_te)) if ya_te[i] == 0]))

    by_family = defaultdict(list)
    by_screen = defaultdict(list)
    for i, r in enumerate(te_rows):
        ok = 1.0 if preds_te[i] == r["ya"] else 0.0
        by_family[r["family"]].append(ok)
        by_screen[r["screen"]].append(ok)

    # LOFO CV
    lofo_y_true, lofo_p, lofo_em_true, lofo_em_pred = [], [], [], []
    lofo_by_fam: dict[str, float] = {}
    for held_fam in sorted(set(r["family"] for r in rows)):
        f_tr = [r for r in rows if r["family"] != held_fam]
        f_te = [r for r in rows if r["family"] == held_fam]
        Xaf_tr, Xef_tr, yaf_tr, yef_tr = _split_arrays(f_tr)
        Xaf_te, Xef_te, yaf_te, yef_te = _split_arrays(f_te)
        wa_f = _fit_sign_constrained_logistic(Xaf_tr, yaf_tr, art_bounds, l2_reg=best_l2_art)
        we_f = _fit_sign_constrained_ridge(Xef_tr, yef_tr, em_bounds, l2_reg=best_l2_em)
        pf = 1.0 / (1.0 + np.exp(-np.clip(Xaf_te @ wa_f, -12.0, 12.0)))
        emf = Xef_te @ we_f - best_art_pen * pf
        lofo_by_fam[held_fam] = round(float(np.mean((pf >= 0.5).astype(int) == yaf_te)), 4)
        lofo_y_true.extend(yaf_te.tolist())
        lofo_p.extend(pf.tolist())
        lofo_em_true.extend(yef_te.tolist())
        lofo_em_pred.extend(emf.tolist())

    lofo_y_arr = np.array(lofo_y_true)
    lofo_p_arr = np.array(lofo_p)
    lofo_metrics = {
        "n_probes": len(lofo_y_true),
        "macro_f1": round(float(f1_score(lofo_y_arr, (lofo_p_arr >= 0.5).astype(int), average="macro")), 4),
        "auroc": round(float(roc_auc_score(lofo_y_arr, lofo_p_arr)), 4),
        "emergence_spearman_rho": round(float(spearmanr(lofo_em_pred, lofo_em_true).statistic), 4),
        "accuracy_by_held_out_family": lofo_by_fam,
    }

    # LOSO CV
    loso_y_true, loso_p, loso_em_true, loso_em_pred = [], [], [], []
    loso_by_scr: dict[str, float] = {}
    for held_scr in sorted(set(r["screen"] for r in rows)):
        s_tr = [r for r in rows if r["screen"] != held_scr]
        s_te = [r for r in rows if r["screen"] == held_scr]
        Xas_tr, Xes_tr, yas_tr, yes_tr = _split_arrays(s_tr)
        Xas_te, Xes_te, yas_te, yes_te = _split_arrays(s_te)
        wa_s = _fit_sign_constrained_logistic(Xas_tr, yas_tr, art_bounds, l2_reg=best_l2_art)
        we_s = _fit_sign_constrained_ridge(Xes_tr, yes_tr, em_bounds, l2_reg=best_l2_em)
        ps = 1.0 / (1.0 + np.exp(-np.clip(Xas_te @ wa_s, -12.0, 12.0)))
        ems = Xes_te @ we_s - best_art_pen * ps
        loso_by_scr[held_scr] = round(float(np.mean((ps >= 0.5).astype(int) == yas_te)), 4)
        loso_y_true.extend(yas_te.tolist())
        loso_p.extend(ps.tolist())
        loso_em_true.extend(yes_te.tolist())
        loso_em_pred.extend(ems.tolist())

    loso_y_arr = np.array(loso_y_true)
    loso_p_arr = np.array(loso_p)
    loso_metrics = {
        "n_probes": len(loso_y_true),
        "macro_f1": round(float(f1_score(loso_y_arr, (loso_p_arr >= 0.5).astype(int), average="macro")), 4),
        "auroc": round(float(roc_auc_score(loso_y_arr, loso_p_arr)), 4),
        "emergence_spearman_rho": round(float(spearmanr(loso_em_pred, loso_em_true).statistic), 4),
        "accuracy_by_held_out_screen": loso_by_scr,
    }

    pc_params = {
        "threshold": 0.5,
        "emergence_artifact_penalty": round(float(best_art_pen), 4),
        "artifact_terms": {k: round(float(w_art[i]), 5) for i, k in enumerate(art_keys)},
        "emergence_terms": {k: round(float(w_em[i]), 5) for i, k in enumerate(em_keys)},
    }
    eval_metrics = {
        "n_train_probes": len(tr_rows),
        "n_val_probes": len(va_rows),
        "n_test_probes": len(te_rows),
        "best_l2_art": best_l2_art,
        "best_l2_em": best_l2_em,
        "emergence_artifact_penalty": best_art_pen,
        "macro_f1": round(macro_f1, 4),
        "auroc": round(auroc, 4),
        "artifact_recall": round(art_recall, 4),
        "principle_recall": round(prin_recall, 4),
        "emergence_spearman_rho": round(rho_em, 4),
        "combined_score": round(0.5 * (macro_f1 + rho_em), 4),
        "accuracy_by_family": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_family.items())},
        "accuracy_by_screen": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_screen.items())},
        "lofo_cv": lofo_metrics,
        "loso_cv": loso_metrics,
        "sign_check_passed": True,
    }
    return pc_params, eval_metrics


def build_rulebook_for_early_iter(
    iter_idx: int,
    train_states: list[dict[str, Any]],
    v22_map: dict[str, dict[str, Any]],
    *,
    card_tiers: dict[str, dict[str, float]],
    shop_card_tiers: dict[str, dict[str, float]],
    upgrade_tiers: dict[str, dict[str, float]],
    relic_tiers: dict[str, dict[str, float]],
    pwin_models: dict[str, dict[str, float]],
    feature_effects: dict[str, Any],
    probe_classifier: dict[str, Any],
    mech_features: list[dict[str, Any]],
    reg_val: float = 0.005,
) -> dict[str, Any]:
    """Fit Iter 1, 2, or 3 rulebook for progression ablation benchmarking."""
    if iter_idx == 1:
        fmap = ITER1_FEATS
        use_tiers = False
    elif iter_idx == 2:
        fmap = ITER2_FEATS
        use_tiers = True
    else:
        fmap = ITER3_FEATS
        use_tiers = True

    advisor._ensure_loaded()
    advisor._RULEBOOK = {
        "card_tiers": card_tiers if use_tiers else {},
        "shop_card_tiers": (shop_card_tiers if iter_idx >= 3 else {}) if use_tiers else {},
        "upgrade_tiers": upgrade_tiers if use_tiers else {},
        "relic_tiers": relic_tiers if use_tiers else {},
        "card_act_tiers": {},
        "upgrade_act_tiers": {},
        "relic_act_tiers": {},
        "card_emb_axes": {},
        "relic_emb_axes": {},
    }

    by_cs: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for st in train_states:
        by_cs[(st["character"], st["screen"])].append(st)

    ctx_w: dict[tuple[str, str], dict[str, float]] = {}
    for ch in CHARACTERS:
        for scr in SCREENS:
            fkeys = fmap[scr]
            tr = by_cs[(ch, scr)]
            X_list, P_list = [], []
            for st in tr:
                ctx = advisor.extract_deck_context(st)
                X = np.zeros((len(st["actions"]), len(fkeys)), dtype=np.float64)
                for i, a in enumerate(st["actions"]):
                    fd = advisor.extract_action_features(st, a, ctx)
                    for j, k in enumerate(fkeys):
                        X[i, j] = fd.get(k, 0.0)
                X_list.append(X)
                P_list.append(np.array(v22_map[st["state_id"]]["probs"], dtype=np.float64))
            w = fit_softmax_kl(X_list, P_list, l2_reg=reg_val)
            ctx_w[(ch, scr)] = {k: float(w[j]) for j, k in enumerate(fkeys)}

    return assemble_rulebook_from_weights(
        iter_idx,
        ctx_w,
        card_tiers=card_tiers if use_tiers else {},
        shop_card_tiers=(shop_card_tiers if iter_idx >= 3 else {}) if use_tiers else {},
        upgrade_tiers=upgrade_tiers if use_tiers else {},
        relic_tiers=relic_tiers if use_tiers else {},
        card_act_tiers={},
        upgrade_act_tiers={},
        relic_act_tiers={},
        card_emb_axes={},
        relic_emb_axes={},
        emb_axis_summaries={},
        pwin_models=pwin_models,
        feature_effects=feature_effects,
        probe_classifier=probe_classifier,
        mech_features=mech_features,
        prune_eps=0.0,
    )


def evaluate_rulebook(
    rb: dict[str, Any],
    states: list[dict[str, Any]],
    v22_map: dict[str, dict[str, Any]],
    ci_ids: set[str],
    *,
    split_name: str = "test",
) -> tuple[dict[str, Any], dict[str, tuple[float, float]]]:
    """Evaluate a rulebook through `non_neural_advisor.predict` on split overall & Counter-Intuitive Subset."""
    advisor._ensure_loaded()
    advisor._RULEBOOK = rb
    advisor._RULES_BY_CHAR_SCREEN.clear()
    for r in rb["rules"]:
        advisor._RULES_BY_CHAR_SCREEN.setdefault((r["character"], r["screen"]), []).append(r)

    sub = [s for s in states if s["split"] == split_name]
    per_state: dict[str, tuple[float, float]] = {}
    all_acc, all_kl, all_yt, all_yp = [], [], [], []
    ci_acc, ci_kl, ci_yt, ci_yp = [], [], [], []
    by_scr = defaultdict(lambda: {"acc": [], "kl": [], "ci_acc": [], "ci_kl": []})
    by_ch = defaultdict(lambda: {"acc": [], "kl": [], "ci_acc": [], "ci_kl": []})

    for st in sub:
        sid = st["state_id"]
        v22 = v22_map[sid]
        pred = advisor.predict(st)
        sc = np.array(pred["action_scores"], dtype=np.float64)
        acc = 1.0 if int(np.argmax(sc)) == v22["action"] else 0.0
        kl = kl_div_np(np.array(v22["probs"], dtype=np.float64), sc)
        per_state[sid] = (acc, kl)
        all_acc.append(acc)
        all_kl.append(kl)
        all_yt.append(v22["pwin"])
        all_yp.append(pred["predicted_pwin"])
        by_scr[st["screen"]]["acc"].append(acc)
        by_scr[st["screen"]]["kl"].append(kl)
        by_ch[st["character"]]["acc"].append(acc)
        by_ch[st["character"]]["kl"].append(kl)
        if sid in ci_ids:
            ci_acc.append(acc)
            ci_kl.append(kl)
            ci_yt.append(v22["pwin"])
            ci_yp.append(pred["predicted_pwin"])
            by_scr[st["screen"]]["ci_acc"].append(acc)
            by_scr[st["screen"]]["ci_kl"].append(kl)
            by_ch[st["character"]]["ci_acc"].append(acc)
            by_ch[st["character"]]["ci_kl"].append(kl)

    yt = np.array(all_yt)
    yp = np.array(all_yp)
    r2 = float(1.0 - np.sum((yt - yp) ** 2) / max(1e-12, np.sum((yt - np.mean(yt)) ** 2)))
    metrics = {
        "n_overall": len(all_acc),
        "overall_top1_acc": round(float(np.mean(all_acc)), 4),
        "overall_kl": round(float(np.mean(all_kl)), 4),
        "value_pwin_r2": round(r2, 4),
        "n_ci": len(ci_acc),
        "counterintuitive_top1_acc": round(float(np.mean(ci_acc)), 4),
        "counterintuitive_kl": round(float(np.mean(ci_kl)), 4),
        "num_active_rules": len(rb["rules"]),
        "by_screen": {
            k: {
                "overall_acc": round(float(np.mean(v["acc"])), 4),
                "overall_kl": round(float(np.mean(v["kl"])), 4),
                "ci_acc": round(float(np.mean(v["ci_acc"])), 4) if v["ci_acc"] else 0.0,
                "ci_kl": round(float(np.mean(v["ci_kl"])), 4) if v["ci_kl"] else 0.0,
            }
            for k, v in sorted(by_scr.items())
        },
        "by_character": {
            k: {
                "overall_acc": round(float(np.mean(v["acc"])), 4),
                "overall_kl": round(float(np.mean(v["kl"])), 4),
                "ci_acc": round(float(np.mean(v["ci_acc"])), 4) if v["ci_acc"] else 0.0,
                "ci_kl": round(float(np.mean(v["ci_kl"])), 4) if v["ci_kl"] else 0.0,
            }
            for k, v in sorted(by_ch.items())
        },
    }
    return metrics, per_state


def evaluate_ood_stress_val(
    rb: dict[str, Any],
    val_states: list[dict[str, Any]],
    v22_map: dict[str, dict[str, Any]],
    ci_ids: set[str],
) -> dict[str, Any]:
    """Evaluate out-of-regime stress slices strictly inside val (never touching test)."""
    advisor._ensure_loaded()
    advisor._RULEBOOK = rb
    advisor._RULES_BY_CHAR_SCREEN.clear()
    for r in rb["rules"]:
        advisor._RULES_BY_CHAR_SCREEN.setdefault((r["character"], r["screen"]), []).append(r)

    all_kl, ci_kl, stress_ci_kl, hm_ci_kl = [], [], [], []
    by_boss_ci: dict[str, list[float]] = defaultdict(list)
    by_char_ci: dict[str, list[float]] = defaultdict(list)
    pw_t, pw_p, pw_st_t, pw_st_p = [], [], [], []
    for st in val_states:
        sid = st["state_id"]
        v22 = v22_map[sid]
        pred = advisor.predict(st)
        sc = np.array(pred["action_scores"], dtype=np.float64)
        kl = kl_div_np(np.array(v22["probs"], dtype=np.float64), sc)
        is_st = _is_ood_stress_state(st)
        all_kl.append(kl)
        pw_t.append(float(v22["pwin"]))
        pw_p.append(float(pred["predicted_pwin"]))
        if is_st:
            pw_st_t.append(float(v22["pwin"]))
            pw_st_p.append(float(pred["predicted_pwin"]))
        if sid in ci_ids:
            ci_kl.append(kl)
            by_boss_ci[str(st.get("boss", ""))].append(kl)
            by_char_ci[st["character"]].append(kl)
            if is_st:
                stress_ci_kl.append(kl)
            if float(v22.get("margin", 0.0)) >= 2.5:
                hm_ci_kl.append(kl)

    boss_means = [float(np.mean(v)) for v in by_boss_ci.values() if len(v) >= 25]
    char_means = [float(np.mean(v)) for v in by_char_ci.values() if v]
    return {
        "val_overall_kl": round(float(np.mean(all_kl)), 4),
        "val_ci_kl": round(float(np.mean(ci_kl)), 4),
        "val_stress_ci_kl": round(float(np.mean(stress_ci_kl)) if stress_ci_kl else 0.0, 4),
        "val_high_margin_ci_kl": round(float(np.mean(hm_ci_kl)) if hm_ci_kl else 0.0, 4),
        "val_cvar90_ci_kl": round(_cvar90(ci_kl), 4),
        "val_worst_boss_ci_kl": round(max(boss_means) if boss_means else 0.0, 4),
        "val_worst_char_ci_kl": round(max(char_means) if char_means else 0.0, 4),
        "val_pwin_r2": round(_r2_np(np.asarray(pw_t), np.asarray(pw_p)), 4),
        "val_stress_pwin_r2": round(_r2_np(np.asarray(pw_st_t), np.asarray(pw_st_p)), 4),
    }


def _apply_cal_np(sc: np.ndarray, beta: float, cap: float) -> np.ndarray:
    z = sc - float(np.mean(sc))
    if cap > 0.0:
        return beta * cap * np.tanh(z / cap)
    return beta * z


def calibrate_logits_ood_safe(
    rb: dict[str, Any],
    val_states: list[dict[str, Any]],
    v22_map: dict[str, dict[str, Any]],
    ci_ids: set[str],
    *,
    beta_min: float = 0.55,
    beta_max: float = 1.00,
    cap_grid: tuple[float, ...] = (6.0, 8.0, 10.0, 14.0, 0.0),
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    """Out-of-regime tail-safe logit calibration strictly on val.

    Jointly tunes per-(char, screen) inverse-temperature `beta in [beta_min, beta_max]`
    and screen-level strictly monotonic odd soft-margin compressor `c * tanh(z / c)`
    (`c in {6, 8, 10, 14, inf}`) on a blend of IID val KL, stress-regime val KL,
    CVaR_90 high-KL tail, and worst-boss / worst-character val CI KL.
    Keeps finite `c` ONLY if it strictly improves out-of-regime val KL without
    degrading IID val CI KL.
    """
    advisor._ensure_loaded()
    rb_no_cal = dict(rb)
    rb_no_cal.pop("logit_calibration", None)
    advisor._RULEBOOK = rb_no_cal
    advisor._RULES_BY_CHAR_SCREEN.clear()
    for r in rb_no_cal["rules"]:
        advisor._RULES_BY_CHAR_SCREEN.setdefault((r["character"], r["screen"]), []).append(r)

    beta_grid = np.linspace(beta_min, beta_max, 46)
    cal_out: dict[str, dict[str, float]] = {}
    cal_diag: dict[str, Any] = {}

    def _eval_cal_subset(
        raw_sc: list[np.ndarray],
        true_p: list[np.ndarray],
        is_ci: list[bool],
        is_stress: list[bool],
        chars: list[str],
        bosses: list[str],
        beta: float,
        cap: float,
        *,
        include_groups: bool = True,
    ) -> dict[str, float]:
        kls = [kl_div_np(p, _apply_cal_np(sc, beta, cap)) for p, sc in zip(true_p, raw_sc)]
        ov_kl = float(np.mean(kls))
        ci_kls = [k for k, fl in zip(kls, is_ci) if fl]
        ci_kl = float(np.mean(ci_kls)) if ci_kls else ov_kl
        st_kls = [k for k, fl, st in zip(kls, is_ci, is_stress) if fl and st]
        st_kl = float(np.mean(st_kls)) if len(st_kls) >= 8 else ci_kl
        tail_kl = _cvar90(ci_kls if ci_kls else kls)
        if include_groups:
            by_c: dict[str, list[float]] = defaultdict(list)
            by_b: dict[str, list[float]] = defaultdict(list)
            for k, fl, c, b in zip(kls, is_ci, chars, bosses):
                if fl:
                    by_c[c].append(k)
                    by_b[b].append(k)
            wc_kl = max((float(np.mean(v)) for v in by_c.values() if v), default=ci_kl)
            wb_kl = max((float(np.mean(v)) for v in by_b.values() if len(v) >= 12), default=ci_kl)
            wg_kl = 0.5 * (wc_kl + wb_kl)
            obj = 0.25 * ov_kl + 0.30 * ci_kl + 0.15 * st_kl + 0.15 * tail_kl + 0.15 * wg_kl
        else:
            wg_kl = ci_kl
            obj = 0.30 * ov_kl + 0.35 * ci_kl + 0.15 * st_kl + 0.20 * tail_kl
        return {"obj": obj, "ov_kl": ov_kl, "ci_kl": ci_kl, "st_kl": st_kl, "tail_kl": tail_kl, "wg_kl": wg_kl}

    for scr in SCREENS:
        sub_scr = [s for s in val_states if s["screen"] == scr]
        raw_scr = [np.array(advisor.predict(s)["action_scores"], dtype=np.float64) for s in sub_scr]
        tp_scr = [np.array(v22_map[s["state_id"]]["probs"], dtype=np.float64) for s in sub_scr]
        ci_scr = [s["state_id"] in ci_ids for s in sub_scr]
        st_scr = [_is_ood_stress_state(s) for s in sub_scr]
        ch_scr = [s["character"] for s in sub_scr]
        bs_scr = [str(s.get("boss", "")) for s in sub_scr]

        # 1. Baseline c = inf (0.0)
        best_inf: dict[str, float] = {"obj": 1e9, "beta": 1.0, "ci_kl": 1e9, "st_kl": 1e9, "tail_kl": 1e9}
        for b in beta_grid:
            m = _eval_cal_subset(raw_scr, tp_scr, ci_scr, st_scr, ch_scr, bs_scr, float(b), 0.0, include_groups=True)
            if m["obj"] < best_inf["obj"]:
                best_inf = {**m, "beta": float(b), "c": 0.0}

        # 2. Candidate finite compressors c in {6, 8, 10, 14}
        best_fin: dict[str, float] = {"obj": 1e9, "beta": 1.0, "c": 0.0, "ci_kl": 1e9, "st_kl": 1e9, "tail_kl": 1e9}
        for cap in cap_grid:
            if cap <= 0.0:
                continue
            for b in beta_grid:
                m = _eval_cal_subset(raw_scr, tp_scr, ci_scr, st_scr, ch_scr, bs_scr, float(b), float(cap), include_groups=True)
                if m["obj"] < best_fin["obj"]:
                    best_fin = {**m, "beta": float(b), "c": float(cap)}

        # Strict adoption gate: keep finite compressor ONLY if it improves OOD/tail val KL without degrading IID val CI KL
        ood_improved = (
            best_fin["obj"] < best_inf["obj"] - 5e-4
            and (best_fin["st_kl"] < best_inf["st_kl"] or best_fin["tail_kl"] < best_inf["tail_kl"])
        )
        iid_preserved = best_fin["ci_kl"] <= best_inf["ci_kl"] + 1e-3
        if ood_improved and iid_preserved:
            chosen_scr = best_fin
        else:
            chosen_scr = best_inf

        beta_scr = float(chosen_scr["beta"])
        cap_scr = float(chosen_scr["c"])
        cal_diag[scr] = {
            "beta_scr": round(beta_scr, 4),
            "c_scr": round(cap_scr, 2) if cap_scr > 0.0 else None,
            "inf_obj": round(best_inf["obj"], 4),
            "inf_ci_kl": round(best_inf["ci_kl"], 4),
            "inf_stress_kl": round(best_inf["st_kl"], 4),
            "inf_tail_kl": round(best_inf["tail_kl"], 4),
            "fin_best_c": round(best_fin["c"], 2) if best_fin["c"] > 0.0 else None,
            "fin_obj": round(best_fin["obj"], 4),
            "fin_ci_kl": round(best_fin["ci_kl"], 4),
            "fin_stress_kl": round(best_fin["st_kl"], 4),
            "fin_tail_kl": round(best_fin["tail_kl"], 4),
            "adopted_compressor": bool(cap_scr > 0.0),
        }

        # 3. Per-character shrunk beta around screen-level beta (0.55 screen + 0.45 cell)
        for ch in CHARACTERS:
            idx_c = [i for i, c in enumerate(ch_scr) if c == ch]
            if not idx_c:
                continue
            r_c = [raw_scr[i] for i in idx_c]
            p_c = [tp_scr[i] for i in idx_c]
            ci_c = [ci_scr[i] for i in idx_c]
            st_c = [st_scr[i] for i in idx_c]
            ch_c = [ch_scr[i] for i in idx_c]
            bs_c = [bs_scr[i] for i in idx_c]
            best_bc = beta_scr
            best_obj_c = 1e9
            for b in beta_grid:
                m = _eval_cal_subset(r_c, p_c, ci_c, st_c, ch_c, bs_c, float(b), cap_scr, include_groups=False)
                if m["obj"] < best_obj_c:
                    best_obj_c = m["obj"]
                    best_bc = float(b)
            beta_final = min(beta_max, max(beta_min, 0.55 * beta_scr + 0.45 * best_bc))
            entry: dict[str, float] = {"beta": round(beta_final, 4)}
            if cap_scr > 0.0:
                entry["c"] = round(cap_scr, 2)
            cal_out[f"{ch}_{scr}"] = entry

    rb["logit_calibration"] = cal_out
    return cal_out, cal_diag


def paired_bootstrap_ci(
    a_vals: np.ndarray, b_vals: np.ndarray, *, B: int = 2000, seed: int = 42
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    diff = a_vals - b_vals
    n = len(diff)
    idx = rng.integers(0, n, size=(B, n))
    means = diff[idx].mean(axis=1)
    obs = float(diff.mean())
    lo, hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    p_pos = float(np.mean(means <= 0.0))
    p_neg = float(np.mean(means >= 0.0))
    pval = min(1.0, 2.0 * min(p_pos, p_neg))
    return {"diff": round(obs, 4), "ci95_lo": round(lo, 4), "ci95_hi": round(hi, 4), "p_value": round(pval, 6)}


def audit_protocol_conformance(sample_states: list[dict[str, Any]], sample_probe: dict[str, Any]) -> dict[str, Any]:
    adv_path = _WS / "src" / "non_neural_advisor.py"
    rb_path = _WS / "results" / "rulebook.json"
    mf_path = _WS / "results" / "mechanistic_features.json"

    forbidden = {
        "torch", "tensorflow", "jax", "onnxruntime", "transformers",
        "safetensors", "sklearn", "pickle", "joblib", "marshal",
    }
    tree = ast.parse(adv_path.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    bad_imports = sorted(imported & forbidden)
    assert not bad_imports, f"Forbidden imports found: {bad_imports}"

    rb_bytes = rb_path.stat().st_size
    assert rb_bytes <= 512 * 1024, f"rulebook.json too large: {rb_bytes} bytes"
    rb = json.loads(rb_path.read_text(encoding="utf-8"))
    assert 1 <= len(rb["rules"]) <= 120, f"Invalid rule count: {len(rb['rules'])}"
    active_rule_ids = set()
    for r in rb["rules"]:
        assert isinstance(r.get("rule_id"), str) and r["rule_id"].strip()
        assert isinstance(r.get("hypothesis"), str) and r["hypothesis"].strip()
        assert isinstance(r.get("weight"), (int, float)) and math.isfinite(r["weight"])
        active_rule_ids.add(r["rule_id"])

    max_num_arr = 0

    def _walk_arrays(obj: Any) -> None:
        nonlocal max_num_arr
        if isinstance(obj, list):
            if obj and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in obj):
                max_num_arr = max(max_num_arr, len(obj))
            for item in obj:
                _walk_arrays(item)
        elif isinstance(obj, dict):
            for v in obj.values():
                _walk_arrays(v)

    _walk_arrays(rb)
    assert max_num_arr <= 64, f"Numeric array exceeds 64 elements: {max_num_arr}"

    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    feats = mf["features"]
    non_art = [f for f in feats if not f.get("is_artifact", False)]
    assert len(non_art) >= 4
    chars_covered = {f["character"] for f in non_art}
    assert len(chars_covered) >= 2
    for f in feats:
        ch = f["character"]
        assert ch in CHARACTERS
        lyr = f["layer"]
        assert isinstance(lyr, int) and 0 <= lyr < (12 if ch == "DEFECT" else 8)
        assert f["token_scope"] in ("global", "decision", "all")
        d = f["direction"]
        assert isinstance(d, list) and len(d) == 384 and all(isinstance(x, (int, float)) and math.isfinite(x) for x in d)
        assert math.sqrt(sum(x * x for x in d)) > 1e-6
        assert f.get("rule_id") in active_rule_ids, f"Unlinked mechanistic feature rule_id: {f.get('rule_id')}"

    spec = importlib.util.spec_from_file_location("non_neural_advisor_fresh", str(adv_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    for st in sample_states:
        o1 = mod.predict(st)
        o2 = mod.predict(st)
        assert o1 == o2, "Non-deterministic predict!"
        assert len(o1["action_scores"]) == len(st["actions"])
        assert all(math.isfinite(x) for x in o1["action_scores"])
        assert 0.0 <= o1["predicted_pwin"] <= 1.0

    fid0 = non_art[0]["feature_id"]
    fe1 = mod.predict_feature_effect(fid0, sample_states[0])
    fe2 = mod.predict_feature_effect(fid0, sample_states[0])
    assert fe1 == fe2
    assert len(fe1["action_deltas"]) == len(sample_states[0]["actions"])
    assert math.isfinite(fe1["pwin_delta"])

    pr1 = mod.classify_diagnostic_probe(sample_probe)
    pr2 = mod.classify_diagnostic_probe(sample_probe)
    assert pr1 == pr2
    assert pr1["label"] in ("principle", "artifact")
    assert 0.0 <= pr1["artifact_prob"] <= 1.0
    assert math.isfinite(pr1["predicted_emergence_score"])

    return {
        "passed": True,
        "imports": sorted(imported),
        "rulebook_bytes": rb_bytes,
        "num_rules": len(rb["rules"]),
        "max_numeric_array_len": max_num_arr,
        "num_mechanistic_features": len(feats),
        "num_non_artifact_features": len(non_art),
        "characters_covered": sorted(chars_covered),
    }


def main() -> None:
    t0 = time.time()
    gen_dir = _WS / "datasets" / "generated"
    res_dir = _WS / "results"
    ont = STS2Ontology()

    primary = json.loads((gen_dir / "primary_states.json").read_text(encoding="utf-8"))
    v22_map = json.loads((gen_dir / "v22_outputs.json").read_text(encoding="utf-8"))
    ci_ids = set(json.loads((gen_dir / "ci_state_ids.json").read_text(encoding="utf-8")))
    probes = json.loads((gen_dir / "diagnostic_probes.json").read_text(encoding="utf-8"))
    probe_multigen = json.loads((gen_dir / "probe_multigen_outputs.json").read_text(encoding="utf-8"))
    mech_features = json.loads((res_dir / "mechanistic_features.json").read_text(encoding="utf-8"))["features"]
    feature_effects = json.loads((res_dir / "feature_effect_params.json").read_text(encoding="utf-8"))

    # Snapshot HEAD rulebook for frozen probe_classifier & paired bootstrap vs prior Iter 5
    rb_path = res_dir / "rulebook.json"
    orig_rb = json.loads(rb_path.read_text(encoding="utf-8")) if rb_path.exists() else {}
    orig_probe_classifier = orig_rb.get("probe_classifier", {})

    test_states = [s for s in primary if s["split"] == "test"]
    val_states = [s for s in primary if s["split"] == "val"]

    prior_iter5_metrics: dict[str, Any] = {}
    prior_iter5_ps: dict[str, tuple[float, float]] = {}
    try:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            p_adv_src = subprocess.check_output(
                ["git", "-C", str(_WS), "show", "HEAD:src/non_neural_advisor.py"], text=True
            )
            p_rb_src = subprocess.check_output(
                ["git", "-C", str(_WS), "show", "HEAD:results/rulebook.json"], text=True
            )
            head_rb_obj = json.loads(p_rb_src)
            if head_rb_obj.get("probe_classifier"):
                orig_probe_classifier = head_rb_obj["probe_classifier"]
            p_adv_f = td_p / "prior_advisor.py"
            p_rb_f = td_p / "prior_rulebook.json"
            p_adv_f.write_text(p_adv_src, encoding="utf-8")
            p_rb_f.write_text(p_rb_src, encoding="utf-8")
            spec_p = importlib.util.spec_from_file_location("prior_advisor_head", str(p_adv_f))
            assert spec_p is not None and spec_p.loader is not None
            mod_p = importlib.util.module_from_spec(spec_p)
            spec_p.loader.exec_module(mod_p)
            mod_p._VOCAB_DIR = _WS / "code" / "spire-advisor" / "vocab"
            mod_p._RULEBOOK_PATH = p_rb_f
            mod_p._LOADED = False
            mod_p._ensure_loaded()
            all_acc_p, all_kl_p, all_yt_p, all_yp_p = [], [], [], []
            ci_acc_p, ci_kl_p = [], []
            for st in test_states:
                sid = st["state_id"]
                v22 = v22_map[sid]
                pr = mod_p.predict(st)
                sc = np.array(pr["action_scores"], dtype=np.float64)
                acc = 1.0 if int(np.argmax(sc)) == v22["action"] else 0.0
                kl = kl_div_np(np.array(v22["probs"], dtype=np.float64), sc)
                prior_iter5_ps[sid] = (acc, kl)
                all_acc_p.append(acc)
                all_kl_p.append(kl)
                all_yt_p.append(v22["pwin"])
                all_yp_p.append(pr["predicted_pwin"])
                if sid in ci_ids:
                    ci_acc_p.append(acc)
                    ci_kl_p.append(kl)
            yt_p = np.array(all_yt_p)
            yp_p = np.array(all_yp_p)
            r2_p = float(1.0 - np.sum((yt_p - yp_p) ** 2) / max(1e-12, np.sum((yt_p - np.mean(yt_p)) ** 2)))
            prior_iter5_metrics = {
                "overall_top1_acc": round(float(np.mean(all_acc_p)), 4),
                "overall_kl": round(float(np.mean(all_kl_p)), 4),
                "value_pwin_r2": round(r2_p, 4),
                "counterintuitive_top1_acc": round(float(np.mean(ci_acc_p)), 4),
                "counterintuitive_kl": round(float(np.mean(ci_kl_p)), 4),
            }
            print(
                f"Exact HEAD (prior Iter 5) snapshot (TEST): Overall Acc={prior_iter5_metrics['overall_top1_acc']:.4f} "
                f"KL={prior_iter5_metrics['overall_kl']:.4f} R2={prior_iter5_metrics['value_pwin_r2']:.4f} | "
                f"CI Acc={prior_iter5_metrics['counterintuitive_top1_acc']:.4f} "
                f"KL={prior_iter5_metrics['counterintuitive_kl']:.4f}"
            )
    except Exception as exc:
        print(f"Warning: could not snapshot HEAD prior Iter 5 ({exc}); skipping prior bootstrap.")

    # Load expanded diverse train states (disjoint from primary val & test!)
    train_states = [s for s in primary if s["split"] == "train"]
    exp_states_path = gen_dir / "expanded_train_states.json"
    exp_v22_path = gen_dir / "expanded_train_v22_outputs.json"
    if exp_states_path.exists() and exp_v22_path.exists():
        exp_states = json.loads(exp_states_path.read_text(encoding="utf-8"))
        exp_v22 = json.loads(exp_v22_path.read_text(encoding="utf-8"))
        prim_val_test_ids = {s["state_id"] for s in val_states} | {s["state_id"] for s in test_states}
        exp_ids = {s["state_id"] for s in exp_states}
        assert prim_val_test_ids.isdisjoint(exp_ids), "Leakage detected between expanded train and val/test!"
        train_states = train_states + exp_states
        v22_map = {**v22_map, **exp_v22}
        print(f"Combined training set: {len(train_states)} states (primary_train + {len(exp_states)} expanded)")
    else:
        print(f"Using primary training set only: {len(train_states)} states")

    # Stage 1: Empirical Stage-1 tiers + SpireNet 96-d Embedding-Prior Ridge + PCA/SVD Concept Axes
    print("\nStage 1: Extracting empirical tiers, 5-fold CV embedding priors, and PCA/SVD concept axes...")
    emb_dir = gen_dir / "embeddings"
    vdata = json.loads((_WS / "code/spire-advisor/vocab/vocab.json").read_text(encoding="utf-8"))
    c_idx = {nm: i for i, nm in enumerate(vdata["categories"]["card"]["entries"])}
    r_idx = {nm: i for i, nm in enumerate(vdata["categories"]["relic"]["entries"])}

    advisor._RULEBOOK = {}  # Clean context extraction for Stage 1
    emp_card_tiers: dict[str, dict[str, float]] = {}
    emp_up_tiers: dict[str, dict[str, float]] = {}
    emp_relic_tiers: dict[str, dict[str, float]] = {}
    prior_card_tiers: dict[str, dict[str, float]] = {}
    prior_up_tiers: dict[str, dict[str, float]] = {}
    prior_relic_tiers: dict[str, dict[str, float]] = {}
    card_emb_axes: dict[str, dict[str, list[float]]] = {}
    relic_emb_axes: dict[str, dict[str, list[float]]] = {}
    emb_axis_summaries: dict[str, Any] = {}
    emb_align_r2: dict[str, Any] = {}

    for ch in CHARACTERS:
        _, ct, c_cnt = extract_entity_tiers_kl(
            train_states, v22_map, ch=ch, screen="CARD_REWARD", entity_key="card",
            action_type_filter="PICK_CARD",
            base_feat_keys=[
                "is_pick", "rating_c", "upgraded", "upgraded_cost_red", "upgraded_var_delta",
                "is_rare", "is_uncommon", "is_attack", "is_skill", "is_power",
                "atk_act1", "atk_act3", "is_0cost", "high_cost", "high_cost_3e",
                "gains_block", "gains_block_lowhp", "block_need", "is_aoe", "aoe_need",
                "has_draw", "draw_need", "has_energy", "energy_need", "dup_cnt", "dup_power",
                "already_upg_copy", "atk_sat", "pwr_act", "syn_overlap", "pick_bloat",
                "is_skip", "skip_act", "skip_floor", "skip_deck_size", "skip_bloat",
                "skip_avg_rating", "skip_upg_frac", "skip_basic_frac",
            ],
            reg_feat=0.0005, reg_entity=0.0008,
        )
        emp_card_tiers[ch] = ct

        _, ut, u_cnt = extract_entity_tiers_kl(
            train_states, v22_map, ch=ch, screen="DECK_UPGRADE", entity_key="card",
            action_type_filter="UPGRADE_CARD",
            base_feat_keys=[
                "rating_c", "is_basic", "is_starter_nonbasic", "is_rare", "is_uncommon", "is_power", "is_attack",
                "is_skill", "is_0cost", "high_cost", "gains_block", "has_draw", "has_energy",
                "cost_red", "cost_red_3e", "dmg_delta", "blk_delta", "drw_delta",
                "magic_var_delta", "desc_changed", "removes_exhaust", "gains_innate",
                "gains_retain", "is_aoe", "already_upg_copy", "dup_cnt", "syn_overlap", "up_act",
            ],
            reg_feat=0.0005, reg_entity=0.0008,
        )
        emp_up_tiers[ch] = ut

        _, rt, r_cnt = extract_entity_tiers_kl(
            train_states, v22_map, ch=ch, screen="SHOP", entity_key="relic",
            action_type_filter="BUY_RELIC",
            base_feat_keys=[
                "is_buy_card", "rating_c", "price_norm", "price_frac", "rem_gold",
                "is_buy_relic", "relic_rare", "relic_uncommon", "relic_price_norm",
                "relic_price_frac", "relic_rem_gold", "relic_act", "relic_n_owned",
                "relic_low_hp", "relic_strike_cnt",
                "is_remove", "rem_price_norm", "rem_cheap_hinge", "rem_n_basic", "rem_n_curse",
                "is_leave", "leave_gold", "leave_act", "leave_late_act3",
            ],
            reg_feat=0.0005, reg_entity=0.0010,
        )
        emp_relic_tiers[ch] = rt

        # Load SpireNet v2.2 96-d embeddings
        emb_npz = np.load(emb_dir / f"{ch.lower()}_v22_embs.npz")
        card_emb = emb_npz["card"]
        relic_emb = emb_npz["relic"]

        class_cards_fit = sorted(set(ont.char_cards[ch]["All"]) | set(ont.char_info[ch]["starting_deck"]))
        all_ch_cards = sorted(
            set(class_cards_fit)
            | set(ont.colorless_cards)
            | set(ct.keys())
            | set(ut.keys())
        )
        all_ch_relics = sorted(
            set(ont.pool_relics[ch])
            | set(ont.shop_relics[ch])
            | set(ont.char_info[ch]["starting_relics"])
            | set(rt.keys())
        )

        # Compute orthonormal PCA/SVD concept coordinates strictly from static ontology pools
        c_axes, c_sum = compute_embedding_concept_axes(
            card_emb, c_idx, class_cards_fit, all_ch_cards, n_axes=N_CARD_AXES
        )
        r_axes, r_sum = compute_embedding_concept_axes(
            relic_emb, r_idx, all_ch_relics, all_ch_relics, n_axes=N_RELIC_AXES
        )
        card_emb_axes[ch] = c_axes
        relic_emb_axes[ch] = r_axes
        emb_axis_summaries[ch] = {"card_axes": c_sum, "relic_axes": r_sum}

        # Fit 5-fold CV embedding priors
        p_ct, st_ct = fit_embedding_priors(ct, c_cnt, card_emb, c_idx, all_ch_cards, min_obs=5)
        p_ut, st_ut = fit_embedding_priors(ut, u_cnt, card_emb, c_idx, all_ch_cards, min_obs=5)
        p_rt, st_rt = fit_embedding_priors(rt, r_cnt, relic_emb, r_idx, all_ch_relics, min_obs=5)

        prior_card_tiers[ch] = p_ct
        prior_up_tiers[ch] = p_ut
        prior_relic_tiers[ch] = p_rt
        emb_align_r2[ch] = {
            "cv_r2": st_ct["cv_r2"],
            "cv_spearman": st_ct["cv_spearman"],
            "n_cards": st_ct["n_fit"],
            "upgrade_cv_spearman": st_ut["cv_spearman"],
            "relic_cv_spearman": st_rt["cv_spearman"],
            "card_pca8_var_explained": round(sum(x["var_explained"] for x in c_sum), 4),
            "relic_pca6_var_explained": round(sum(x["var_explained"] for x in r_sum), 4),
        }
        print(
            f"  [{ch:11s}] priors: card_rho={st_ct['cv_spearman']:.3f}, up_rho={st_ut['cv_spearman']:.3f}, "
            f"relic_rho={st_rt['cv_spearman']:.3f} | PCA var: card8={emb_align_r2[ch]['card_pca8_var_explained']:.3f}, "
            f"relic6={emb_align_r2[ch]['relic_pca6_var_explained']:.3f}"
        )

    # Identify CI training states strictly on train_states (zero val/test leakage)
    train_ci_ids: set[str] = set()
    for st in train_states:
        sid = st["state_id"]
        if sid in ci_ids:
            train_ci_ids.add(sid)
        else:
            v22 = v22_map[sid]
            if float(v22.get("margin", 0.0)) >= 0.50:
                sp_sc = static_base.predict(st)["action_scores"]
                if int(np.argmax(sp_sc)) != int(v22["action"]):
                    train_ci_ids.add(sid)
    print(f"Identified {len(train_ci_ids)}/{len(train_states)} ({100.0 * len(train_ci_ids) / max(1, len(train_states)):.1f}%) CI training states.")

    # Stage 2: Pass-1 warm tiers + training-set [p01, p99] OOD bounds + per-screen reg & w_ci tuning on VAL
    print("\nStage 2: Pass-1 warm tiers + OOD feature bounds + per-screen joint convex KL tuning on val split...")
    dummy_pwin = {ch: {"bias": 0.0} for ch in CHARACTERS}
    p1 = fit_joint_convex_distillation(
        train_states, v22_map, ont=ont,
        prior_card_tiers=prior_card_tiers,
        prior_up_tiers=prior_up_tiers,
        prior_relic_tiers=prior_relic_tiers,
        card_emb_axes=card_emb_axes,
        relic_emb_axes=relic_emb_axes,
    )

    ctx_w_best: dict[tuple[str, str], dict[str, float]] = dict(p1["ctx_weights"])
    cur_tiers: dict[str, dict[str, dict[str, float]]] = {
        k: {ch: dict(p1[k][ch]) for ch in CHARACTERS}
        for k in (
            "card_tiers", "shop_card_tiers", "upgrade_tiers", "relic_tiers",
            "card_act_tiers", "upgrade_act_tiers", "relic_act_tiers",
        )
    }

    # Compute smooth training-set [1%, 99%] OOD feature bounds strictly on train_states
    advisor._RULEBOOK = {
        **{k: {ch: dict(cur_tiers[k][ch]) for ch in CHARACTERS} for k in cur_tiers},
        "card_emb_axes": card_emb_axes,
        "relic_emb_axes": relic_emb_axes,
    }
    feature_bounds, pwin_bounds = compute_train_feature_bounds(train_states, stride=2)
    print(f"Computed training-set [p01, p99] smooth OOD bounds: {len(feature_bounds)} action features, {len(pwin_bounds)} pwin features.")

    per_screen_grids: dict[str, list[dict[str, float]]] = {
        "DECK_UPGRADE": [
            {"reg_feat": 0.00004, "reg_bilinear": 0.0010, "reg_emb_ctx": 0.0004, "reg_boss": 0.002, "reg_entity": 0.00006, "reg_slope": 0.0003},
            {"reg_feat": 0.00004, "reg_bilinear": 0.0025, "reg_emb_ctx": 0.0008, "reg_boss": 0.002, "reg_entity": 0.00008, "reg_slope": 0.0004},
            {"reg_feat": 0.00006, "reg_bilinear": 0.0050, "reg_emb_ctx": 0.0015, "reg_boss": 0.003, "reg_entity": 0.00010, "reg_slope": 0.0005},
            {"reg_feat": 0.00008, "reg_bilinear": 0.0100, "reg_emb_ctx": 0.0030, "reg_boss": 0.004, "reg_entity": 0.00014, "reg_slope": 0.0006},
            {"reg_feat": 0.00015, "reg_bilinear": 0.0150, "reg_emb_ctx": 0.0050, "reg_boss": 0.005, "reg_entity": 0.00022, "reg_slope": 0.0010},
        ],
        "CARD_REWARD": [
            {"reg_feat": 0.00003, "reg_bilinear": 0.0015, "reg_emb_ctx": 0.0005, "reg_boss": 0.0030, "reg_entity": 0.00005, "reg_slope": 0.00025},
            {"reg_feat": 0.00004, "reg_bilinear": 0.0040, "reg_emb_ctx": 0.0012, "reg_boss": 0.0050, "reg_entity": 0.00006, "reg_slope": 0.00030},
            {"reg_feat": 0.00005, "reg_bilinear": 0.0080, "reg_emb_ctx": 0.0025, "reg_boss": 0.0080, "reg_entity": 0.00008, "reg_slope": 0.00040},
            {"reg_feat": 0.00008, "reg_bilinear": 0.0120, "reg_emb_ctx": 0.0040, "reg_boss": 0.0120, "reg_entity": 0.00012, "reg_slope": 0.00060},
            {"reg_feat": 0.00012, "reg_bilinear": 0.0200, "reg_emb_ctx": 0.0060, "reg_boss": 0.0200, "reg_entity": 0.00018, "reg_slope": 0.00080},
        ],
        "SHOP": [
            {"reg_feat": 0.00004, "reg_bilinear": 0.0020, "reg_emb_ctx": 0.0008, "reg_boss": 0.003, "reg_shop_card": 0.00016, "reg_relic": 0.00009, "reg_relic_slope": 0.0005},
            {"reg_feat": 0.00005, "reg_bilinear": 0.0050, "reg_emb_ctx": 0.0018, "reg_boss": 0.003, "reg_shop_card": 0.00020, "reg_relic": 0.00012, "reg_relic_slope": 0.0008},
            {"reg_feat": 0.00006, "reg_bilinear": 0.0100, "reg_emb_ctx": 0.0035, "reg_boss": 0.004, "reg_shop_card": 0.00025, "reg_relic": 0.00015, "reg_relic_slope": 0.0012},
            {"reg_feat": 0.00010, "reg_bilinear": 0.0160, "reg_emb_ctx": 0.0050, "reg_boss": 0.005, "reg_shop_card": 0.00035, "reg_relic": 0.00022, "reg_relic_slope": 0.0020},
            {"reg_feat": 0.00015, "reg_bilinear": 0.0240, "reg_emb_ctx": 0.0080, "reg_boss": 0.006, "reg_shop_card": 0.00050, "reg_relic": 0.00030, "reg_relic_slope": 0.0030},
        ],
        "REST": [
            {"reg_feat": 0.0003, "reg_boss": 0.004},
            {"reg_feat": 0.0008, "reg_boss": 0.008},
            {"reg_feat": 0.0015, "reg_boss": 0.012},
            {"reg_feat": 0.0035, "reg_boss": 0.020},
            {"reg_feat": 0.0080, "reg_boss": 0.030},
        ],
    }

    by_cs_train: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for st in train_states:
        by_cs_train[(st["character"], st["screen"])].append(st)

    best_screen_regs: dict[str, dict[str, float]] = {}
    best_w_ci_by_screen: dict[str, float] = {}

    for scr in ("DECK_UPGRADE", "CARD_REWARD", "SHOP", "REST"):
        t_scr0 = time.time()
        va_scr = [s for s in val_states if s["screen"] == scr]

        # Set advisor._RULEBOOK once with current best tiers, embedding axes, & OOD bounds, then pack ONCE
        advisor._RULEBOOK = {
            **{k: {ch: dict(cur_tiers[k][ch]) for ch in CHARACTERS} for k in cur_tiers},
            "card_emb_axes": card_emb_axes,
            "relic_emb_axes": relic_emb_axes,
            "feature_bounds": feature_bounds,
            "pwin_bounds": pwin_bounds,
        }
        packed_by_ch = {
            ch: _pack_screen_data_for_char(
                ch, scr, by_cs_train[(ch, scr)], v22_map,
                prior_card_tiers=prior_card_tiers,
                prior_up_tiers=prior_up_tiers,
                prior_relic_tiers=prior_relic_tiers,
                cur_card_tiers=cur_tiers["card_tiers"],
            )
            for ch in CHARACTERS
        }

        def _eval_solved_on_val(solved_obj: dict[str, Any]) -> tuple[float, dict[str, Any], dict[str, dict[str, dict[str, float]]]]:
            cand_tiers = {k: {ch: dict(cur_tiers[k][ch]) for ch in CHARACTERS} for k in cur_tiers}
            for ch in CHARACTERS:
                ex = solved_obj["extra"][ch]
                if scr == "DECK_UPGRADE":
                    cand_tiers["upgrade_tiers"][ch] = ex["tiers"]
                    cand_tiers["upgrade_act_tiers"][ch] = ex["slopes"]
                elif scr == "CARD_REWARD":
                    cand_tiers["card_tiers"][ch] = ex["tiers"]
                    cand_tiers["card_act_tiers"][ch] = ex["slopes"]
                elif scr == "SHOP":
                    cand_tiers["shop_card_tiers"][ch] = ex["shop_cards"]
                    cand_tiers["relic_tiers"][ch] = ex["relics"]
                    cand_tiers["relic_act_tiers"][ch] = ex["relic_slopes"]

            merged_cw = {**ctx_w_best, **solved_obj["ctx_weights"]}
            rb_tmp = assemble_rulebook_from_weights(
                4, merged_cw,
                card_tiers=cand_tiers["card_tiers"],
                shop_card_tiers=cand_tiers["shop_card_tiers"],
                upgrade_tiers=cand_tiers["upgrade_tiers"],
                relic_tiers=cand_tiers["relic_tiers"],
                card_act_tiers=cand_tiers["card_act_tiers"],
                upgrade_act_tiers=cand_tiers["upgrade_act_tiers"],
                relic_act_tiers=cand_tiers["relic_act_tiers"],
                card_emb_axes=card_emb_axes,
                relic_emb_axes=relic_emb_axes,
                emb_axis_summaries=emb_axis_summaries,
                pwin_models=dummy_pwin,
                feature_effects=feature_effects,
                probe_classifier=orig_probe_classifier,
                mech_features=mech_features,
                feature_bounds=feature_bounds,
                pwin_bounds=pwin_bounds,
            )
            m_val_s, _ = evaluate_rulebook(rb_tmp, va_scr, v22_map, ci_ids, split_name="val")
            ood_s = evaluate_ood_stress_val(rb_tmp, va_scr, v22_map, ci_ids)
            obj_s = (
                0.35 * m_val_s["overall_kl"]
                + 0.40 * m_val_s["counterintuitive_kl"]
                + 0.15 * ood_s["val_stress_ci_kl"]
                + 0.10 * ood_s["val_cvar90_ci_kl"]
            )
            return obj_s, {**m_val_s, **ood_s}, cand_tiers

        best_obj_s = 1e9
        best_cfg_s = per_screen_grids[scr][0]
        best_solved_s = None

        for cfg_s in per_screen_grids[scr]:
            solved = _solve_packed_screen(
                packed_by_ch, scr, cfg_s,
                ont=ont,
                prior_card_tiers=prior_card_tiers,
                prior_up_tiers=prior_up_tiers,
                prior_relic_tiers=prior_relic_tiers,
                cur_card_tiers=cur_tiers["card_tiers"],
                train_ci_ids=train_ci_ids,
                w_ci=1.0,
            )
            obj_s, m_s, cand_tiers = _eval_solved_on_val(solved)
            print(
                f"  [{scr:12s}] reg={cfg_s} -> VAL ov_acc={m_s['overall_top1_acc']:.4f} "
                f"ci_acc={m_s['counterintuitive_top1_acc']:.4f} ov_kl={m_s['overall_kl']:.4f} "
                f"ci_kl={m_s['counterintuitive_kl']:.4f} stress_kl={m_s['val_stress_ci_kl']:.4f} obj={obj_s:.4f}"
            )
            if obj_s < best_obj_s:
                best_obj_s = obj_s
                best_cfg_s = cfg_s
                best_solved_s = (solved, cand_tiers)

        # Tune modest CI-state upweighting w_ci in {1.0, 1.35, 1.75} on val (for non-REST screens)
        best_wci = 1.0
        if scr != "REST":
            for cand_wci in (1.35, 1.75):
                solved_w = _solve_packed_screen(
                    packed_by_ch, scr, best_cfg_s,
                    ont=ont,
                    prior_card_tiers=prior_card_tiers,
                    prior_up_tiers=prior_up_tiers,
                    prior_relic_tiers=prior_relic_tiers,
                    cur_card_tiers=cur_tiers["card_tiers"],
                    train_ci_ids=train_ci_ids,
                    w_ci=cand_wci,
                )
                obj_w, m_w, cand_tiers_w = _eval_solved_on_val(solved_w)
                print(
                    f"  [{scr:12s}] w_ci={cand_wci:.2f} -> VAL ov_acc={m_w['overall_top1_acc']:.4f} "
                    f"ci_acc={m_w['counterintuitive_top1_acc']:.4f} ov_kl={m_w['overall_kl']:.4f} "
                    f"ci_kl={m_w['counterintuitive_kl']:.4f} stress_kl={m_w['val_stress_ci_kl']:.4f} obj={obj_w:.4f}"
                )
                if obj_w < best_obj_s - 5e-4:
                    best_obj_s = obj_w
                    best_wci = cand_wci
                    best_solved_s = (solved_w, cand_tiers_w)

        assert best_solved_s is not None
        best_screen_regs[scr] = best_cfg_s
        best_w_ci_by_screen[scr] = best_wci
        solved_win, cand_tiers_win = best_solved_s
        ctx_w_best.update(solved_win["ctx_weights"])
        cur_tiers = cand_tiers_win
        print(f"  => Selected [{scr}] reg={best_cfg_s}, w_ci={best_wci:.2f} (val obj={best_obj_s:.4f}, {time.time() - t_scr0:.1f}s)")

    # Stage 2b: Fit upgraded OOD-bounded P(Win) models + shallow depth-2 symbolic residual trees
    print("\nStage 2b: Fitting OOD-bounded probability-calibrated P(Win) models + depth-2 residual trees...")
    advisor._RULEBOOK = {
        **cur_tiers,
        "card_emb_axes": card_emb_axes,
        "relic_emb_axes": relic_emb_axes,
        "feature_bounds": feature_bounds,
        "pwin_bounds": pwin_bounds,
    }
    pwin_models, pwin_trees = fit_pwin_models(train_states, val_states, v22_map)

    # Stage 2c: Fit compact stagewise Newton KL-boosted symbolic conditional residual trees on top of Iter 4 base
    print("\nStage 2c: Fitting stagewise KL-boosted symbolic conditional residual trees per (character, screen)...")
    rb_iter4_base = assemble_rulebook_from_weights(
        4, ctx_w_best,
        card_tiers=cur_tiers["card_tiers"],
        shop_card_tiers=cur_tiers["shop_card_tiers"],
        upgrade_tiers=cur_tiers["upgrade_tiers"],
        relic_tiers=cur_tiers["relic_tiers"],
        card_act_tiers=cur_tiers["card_act_tiers"],
        upgrade_act_tiers=cur_tiers["upgrade_act_tiers"],
        relic_act_tiers=cur_tiers["relic_act_tiers"],
        card_emb_axes=card_emb_axes,
        relic_emb_axes=relic_emb_axes,
        emb_axis_summaries=emb_axis_summaries,
        pwin_models=pwin_models,
        feature_effects=feature_effects,
        probe_classifier=orig_probe_classifier,
        mech_features=mech_features,
        feature_bounds=feature_bounds,
        pwin_bounds=pwin_bounds,
        pwin_trees=pwin_trees,
    )
    symbolic_trees, tree_fit_summary = fit_symbolic_kl_boosted_trees(
        rb_iter4_base, train_states, val_states, v22_map, ci_ids, train_ci_ids,
        w_ci_by_screen=best_w_ci_by_screen,
    )

    # Stage 3: Build Iter 1..5 progression + Iter 4b tree ablation + OOD-safe tail calibration on Iter 5
    iter_descriptions = {
        1: "Iter 1: Static catalog additive rules (KL-fitted, no mechanistic tiers)",
        2: "Iter 2: + Embedding-prior SpireNet card/relic/upgrade tiers",
        3: "Iter 3: + Set-contextual non-IIA, cross-screen upgrade, shop-economy, & bounded context rules",
        4: "Iter 4: + Mechanistic 96-d embedding bilinear synergy & OOD-bounded joint convex KL solve (73k states)",
        5: "Iter 5: + Stagewise KL-boosted symbolic conditional residual trees & out-of-regime tail-safe logit calibration",
    }

    iterations_log = []
    ablation_log: dict[str, Any] = {}
    final_rb = None
    final_per_state = None
    chosen_cal: dict[str, dict[str, float]] = {}
    cal_diag: dict[str, Any] = {}

    for it in range(1, 6):
        if it <= 3:
            rb_i = build_rulebook_for_early_iter(
                it, train_states, v22_map,
                card_tiers=cur_tiers["card_tiers"],
                shop_card_tiers=cur_tiers["shop_card_tiers"],
                upgrade_tiers=cur_tiers["upgrade_tiers"],
                relic_tiers=cur_tiers["relic_tiers"],
                pwin_models=pwin_models,
                feature_effects=feature_effects,
                probe_classifier=orig_probe_classifier,
                mech_features=mech_features,
                reg_val=0.003 if it <= 2 else 0.001,
            )
            if it == 3:
                rb_i["feature_bounds"] = feature_bounds
                rb_i["pwin_bounds"] = pwin_bounds
                rb_i["pwin_trees"] = pwin_trees
        elif it == 4:
            rb_i = rb_iter4_base
            ablation_log["iter4_linear_bilinear_ood_val"] = evaluate_ood_stress_val(rb_i, val_states, v22_map, ci_ids)
        else:
            # First record Iter 4b (+ symbolic residual trees, before OOD calibration) for clean ablation
            rb_4b = assemble_rulebook_from_weights(
                5, ctx_w_best,
                card_tiers=cur_tiers["card_tiers"],
                shop_card_tiers=cur_tiers["shop_card_tiers"],
                upgrade_tiers=cur_tiers["upgrade_tiers"],
                relic_tiers=cur_tiers["relic_tiers"],
                card_act_tiers=cur_tiers["card_act_tiers"],
                upgrade_act_tiers=cur_tiers["upgrade_act_tiers"],
                relic_act_tiers=cur_tiers["relic_act_tiers"],
                card_emb_axes=card_emb_axes,
                relic_emb_axes=relic_emb_axes,
                emb_axis_summaries=emb_axis_summaries,
                pwin_models=pwin_models,
                feature_effects=feature_effects,
                probe_classifier=orig_probe_classifier,
                mech_features=mech_features,
                feature_bounds=feature_bounds,
                pwin_bounds=pwin_bounds,
                pwin_trees=pwin_trees,
                symbolic_trees=symbolic_trees,
                prune_eps=0.0005,
                bilinear_prune_eps=0.003,
            )
            m4b_val, _ = evaluate_rulebook(rb_4b, primary, v22_map, ci_ids, split_name="val")
            m4b_test, _ = evaluate_rulebook(rb_4b, primary, v22_map, ci_ids, split_name="test")
            ablation_log["iter4b_plus_trees_val"] = m4b_val
            ablation_log["iter4b_plus_trees_ood_val"] = evaluate_ood_stress_val(rb_4b, val_states, v22_map, ci_ids)
            ablation_log["iter4b_plus_trees_test"] = m4b_test
            print(
                f"[Iter 4b +Trees] VAL CI Acc={m4b_val['counterintuitive_top1_acc']:.4f} KL={m4b_val['counterintuitive_kl']:.4f} "
                f"(stress={ablation_log['iter4b_plus_trees_ood_val']['val_stress_ci_kl']:.4f}) | "
                f"TEST CI Acc={m4b_test['counterintuitive_top1_acc']:.4f} KL={m4b_test['counterintuitive_kl']:.4f} "
                f"Overall Acc={m4b_test['overall_top1_acc']:.4f} KL={m4b_test['overall_kl']:.4f}"
            )

            rb_i = rb_4b
            chosen_cal, cal_diag = calibrate_logits_ood_safe(
                rb_i, val_states, v22_map, ci_ids,
                beta_min=0.55, beta_max=1.00, cap_grid=(6.0, 8.0, 10.0, 14.0, 0.0),
            )
            print("\nOut-of-regime tail-safe logit calibration (val):", json.dumps(cal_diag, indent=2))
            ablation_log["iter5_calibrated_ood_val"] = evaluate_ood_stress_val(rb_i, val_states, v22_map, ci_ids)
            print("Iter 5 OOD stress val summary:", json.dumps(ablation_log["iter5_calibrated_ood_val"], indent=2))

        if it < 5:
            m_val, _ = evaluate_rulebook(rb_i, primary, v22_map, ci_ids, split_name="val")
            m_test, ps_test = evaluate_rulebook(rb_i, primary, v22_map, ci_ids, split_name="test")
            iterations_log.append({
                "iteration": it,
                "description": iter_descriptions[it],
                "val": m_val,
                "test": m_test,
            })
            print(
                f"[Iter {it}] TEST Overall: Acc={m_test['overall_top1_acc']:.4f} KL={m_test['overall_kl']:.4f} R2={m_test['value_pwin_r2']:.4f} | "
                f"CI: Acc={m_test['counterintuitive_top1_acc']:.4f} KL={m_test['counterintuitive_kl']:.4f} | Rules={m_test['num_active_rules']}"
            )
        else:
            final_rb = rb_i

    assert final_rb is not None

    # Stage 4: Strictly preserve FROZEN probe_classifier from HEAD & verify zero regression
    final_rb["probe_classifier"] = orig_probe_classifier

    # Compact rulebook serialization targeting <= 470 KB (hard cap <= 512 KB)
    rb_text = json.dumps(final_rb, separators=(",", ":"))
    rb_bytes = len(rb_text.encode("utf-8"))
    if rb_bytes > 470 * 1024:
        # Round embedding axes to 2 decimals (~20 KB savings, <0.005 error on unit-std axes)
        for tbl_k in ("card_emb_axes", "relic_emb_axes"):
            if tbl_k in final_rb:
                final_rb[tbl_k] = {
                    ch: {nm: [round(float(x), 2) for x in vec] for nm, vec in d.items()}
                    for ch, d in final_rb[tbl_k].items()
                }
        rb_text = json.dumps(final_rb, separators=(",", ":"))
        rb_bytes = len(rb_text.encode("utf-8"))
        print(f"Rounded embedding axes to 2 decimals -> {rb_bytes} bytes ({rb_bytes/1024:.1f} KB)")
    if rb_bytes > 470 * 1024:
        # Round feature_effects terms to 4 decimals & drop emb_axis_summaries metadata if still > 470 KB
        if "emb_axis_summaries" in final_rb:
            final_rb.pop("emb_axis_summaries", None)
        for b_eps in (0.005, 0.008, 0.012, 0.016):
            for r in final_rb["rules"]:
                if "embedding_synergy" in r.get("rule_id", "") and isinstance(r.get("terms"), dict):
                    r["terms"] = {k: v for k, v in r["terms"].items() if abs(v) >= b_eps}
            rb_text = json.dumps(final_rb, separators=(",", ":"))
            rb_bytes = len(rb_text.encode("utf-8"))
            if rb_bytes <= 470 * 1024:
                print(f"Tightened bilinear prune eps to {b_eps} -> {rb_bytes} bytes ({rb_bytes/1024:.1f} KB)")
                break
    assert rb_bytes <= 512 * 1024, f"rulebook.json exceeds 512 KB: {rb_bytes}"
    rb_path.write_text(rb_text, encoding="utf-8")
    print(f"\nWrote results/rulebook.json ({rb_bytes} bytes = {rb_bytes/1024:.1f} KB, {len(final_rb['rules'])} rules)")

    # Re-evaluate EXACT serialized rulebook.json on val & test so all reported numbers match disk bit-for-bit!
    final_rb_disk = json.loads(rb_path.read_text(encoding="utf-8"))
    m5_val, _ = evaluate_rulebook(final_rb_disk, primary, v22_map, ci_ids, split_name="val")
    m5_test, final_per_state = evaluate_rulebook(final_rb_disk, primary, v22_map, ci_ids, split_name="test")
    ablation_log["iter5_final_serialized_ood_val"] = evaluate_ood_stress_val(final_rb_disk, val_states, v22_map, ci_ids)
    iterations_log.append({
        "iteration": 5,
        "description": iter_descriptions[5],
        "val": m5_val,
        "test": m5_test,
    })
    print(
        f"[Iter 5 FINAL] VAL Overall: Acc={m5_val['overall_top1_acc']:.4f} KL={m5_val['overall_kl']:.4f} R2={m5_val['value_pwin_r2']:.4f} | "
        f"CI: Acc={m5_val['counterintuitive_top1_acc']:.4f} KL={m5_val['counterintuitive_kl']:.4f}"
    )
    print(
        f"[Iter 5 FINAL] TEST Overall: Acc={m5_test['overall_top1_acc']:.4f} KL={m5_test['overall_kl']:.4f} R2={m5_test['value_pwin_r2']:.4f} | "
        f"CI: Acc={m5_test['counterintuitive_top1_acc']:.4f} KL={m5_test['counterintuitive_kl']:.4f} | Rules={m5_test['num_active_rules']}"
    )
    print("\n=== ITER 5 BY SCREEN (TEST) ===", json.dumps(m5_test["by_screen"], indent=2))
    print("=== ITER 5 BY CHARACTER (TEST) ===", json.dumps(m5_test["by_character"], indent=2))

    # Evaluate strictly FROZEN probe_classifier on upgraded advisor (plus LOFO/LOSO verification)
    advisor._RULEBOOK = final_rb_disk
    advisor._RULES_BY_CHAR_SCREEN.clear()
    for r in final_rb_disk["rules"]:
        advisor._RULES_BY_CHAR_SCREEN.setdefault((r["character"], r["screen"]), []).append(r)

    preserved_probe_eval = eval_existing_probe_classifier(orig_probe_classifier, probes, probe_multigen) if orig_probe_classifier else {}
    _, refit_probe_cv_ref = fit_and_eval_probe_classifier(probes, probe_multigen)
    final_probe_eval = {
        **refit_probe_cv_ref,
        **preserved_probe_eval,
        "probe_classifier_frozen": True,
    }
    print("\n=== FROZEN PROBE CLASSIFIER VERIFICATION (WITH UPGRADED ADVISOR) ===")
    print(json.dumps(preserved_probe_eval, indent=2))

    # Stage 5: Paired bootstrap statistical significance vs Static Heuristic, Iter 1, AND Prior HEAD Iter 5
    test_ci_ids = [s["state_id"] for s in test_states if s["state_id"] in ci_ids]
    test_all_ids = [s["state_id"] for s in test_states]

    static_ps = {}
    for st in test_states:
        sid = st["state_id"]
        sp = static_base.predict(st)
        v22 = v22_map[sid]
        sc = np.array(sp["action_scores"], dtype=np.float64)
        static_ps[sid] = (1.0 if int(np.argmax(sc)) == v22["action"] else 0.0, kl_div_np(np.array(v22["probs"]), sc))

    rb_it1 = build_rulebook_for_early_iter(
        1, train_states, v22_map,
        card_tiers=cur_tiers["card_tiers"],
        shop_card_tiers=cur_tiers["shop_card_tiers"],
        upgrade_tiers=cur_tiers["upgrade_tiers"],
        relic_tiers=cur_tiers["relic_tiers"],
        pwin_models=pwin_models,
        feature_effects=feature_effects,
        probe_classifier=final_rb_disk["probe_classifier"],
        mech_features=mech_features,
        reg_val=0.003,
    )
    _, it1_ps = evaluate_rulebook(rb_it1, primary, v22_map, ci_ids, split_name="test")

    bootstrap_tests: dict[str, Any] = {
        "final_vs_static_overall_acc": paired_bootstrap_ci(
            np.array([final_per_state[i][0] for i in test_all_ids]),
            np.array([static_ps[i][0] for i in test_all_ids]),
        ),
        "final_vs_static_overall_kl": paired_bootstrap_ci(
            np.array([final_per_state[i][1] for i in test_all_ids]),
            np.array([static_ps[i][1] for i in test_all_ids]),
        ),
        "final_vs_static_ci_acc": paired_bootstrap_ci(
            np.array([final_per_state[i][0] for i in test_ci_ids]),
            np.array([static_ps[i][0] for i in test_ci_ids]),
        ),
        "final_vs_static_ci_kl": paired_bootstrap_ci(
            np.array([final_per_state[i][1] for i in test_ci_ids]),
            np.array([static_ps[i][1] for i in test_ci_ids]),
        ),
        "final_vs_iter1_ci_acc": paired_bootstrap_ci(
            np.array([final_per_state[i][0] for i in test_ci_ids]),
            np.array([it1_ps[i][0] for i in test_ci_ids]),
        ),
        "final_vs_iter1_ci_kl": paired_bootstrap_ci(
            np.array([final_per_state[i][1] for i in test_ci_ids]),
            np.array([it1_ps[i][1] for i in test_ci_ids]),
        ),
    }
    if prior_iter5_ps:
        bootstrap_tests.update({
            "final_vs_prior_iter5_overall_acc": paired_bootstrap_ci(
                np.array([final_per_state[i][0] for i in test_all_ids]),
                np.array([prior_iter5_ps[i][0] for i in test_all_ids]),
            ),
            "final_vs_prior_iter5_overall_kl": paired_bootstrap_ci(
                np.array([final_per_state[i][1] for i in test_all_ids]),
                np.array([prior_iter5_ps[i][1] for i in test_all_ids]),
            ),
            "final_vs_prior_iter5_ci_acc": paired_bootstrap_ci(
                np.array([final_per_state[i][0] for i in test_ci_ids]),
                np.array([prior_iter5_ps[i][0] for i in test_ci_ids]),
            ),
            "final_vs_prior_iter5_ci_kl": paired_bootstrap_ci(
                np.array([final_per_state[i][1] for i in test_ci_ids]),
                np.array([prior_iter5_ps[i][1] for i in test_ci_ids]),
            ),
        })

    # Stage 6: Protocol conformance audit
    sample_probe_rec = probes[0]
    p_mg = probe_multigen[sample_probe_rec["probe_id"]]
    v22_k = [k for k in p_mg["generations"] if k.startswith("v2.2")][0]
    sample_probe = {
        "probe_id": sample_probe_rec["probe_id"],
        "character": sample_probe_rec["character"],
        "screen": sample_probe_rec["screen"],
        "state_a": sample_probe_rec["state_a"],
        "state_b": sample_probe_rec["state_b"],
        "v22_outputs": {
            "state_a": p_mg["generations"][v22_k]["state_a"],
            "state_b": p_mg["generations"][v22_k]["state_b"],
        },
    }
    audit = audit_protocol_conformance(test_states[:24], sample_probe)

    print("\n=== PROTOCOL AUDIT ===", json.dumps(audit, indent=2))
    print("\n=== BOOTSTRAP SIGNIFICANCE (TEST) ===", json.dumps(bootstrap_tests, indent=2))

    # Save complete summary + metrics.json
    full_summary = {
        "iterations": iterations_log,
        "ablations": ablation_log,
        "prior_iter5_test_snapshot": prior_iter5_metrics,
        "best_joint_kl_config": best_screen_regs,
        "best_w_ci_by_screen": best_w_ci_by_screen,
        "symbolic_residual_trees": tree_fit_summary,
        "logit_calibration": chosen_cal,
        "logit_calibration_diagnostics": cal_diag,
        "ci_aware_temperatures": {k: v["beta"] for k, v in chosen_cal.items()},
        "n_train_states": len(train_states),
        "bootstrap_tests": bootstrap_tests,
        "probe_classifier_test_eval": final_probe_eval,
        "embedding_to_tier_alignment": emb_align_r2,
        "protocol_audit": audit,
        "mechanistic_features_frozen": True,
        "probe_classifier_frozen": True,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (res_dir / "autoresearch_iterations.json").write_text(json.dumps(full_summary, indent=2), encoding="utf-8")

    mech_sum = json.loads((res_dir / "mechanistic_decomp_summary.json").read_text(encoding="utf-8"))
    agg_t = mech_sum.get("aggregate_test", {})
    sv_t = mech_sum.get("steering_verification_test") or mech_sum["steering_verification"]
    mean_lg_ratio = float(agg_t.get("mean_logit_snr", np.mean([x["logit_ratio_vs_rand"] for x in sv_t])))
    mean_test_cos = float(agg_t.get("mean_action_cosine", np.mean([x.get("test_action_cosine", x.get("val_action_cosine", 0.0)) for x in sv_t])))
    causal_score = round(0.5 * min(1.0, mean_lg_ratio / 5.0) + 0.5 * max(0.0, mean_test_cos), 4)
    final_test = iterations_log[-1]["test"]
    metrics_out = {
        "counterintuitive_top1_acc": final_test["counterintuitive_top1_acc"],
        "counterintuitive_kl": final_test["counterintuitive_kl"],
        "overall_top1_acc": final_test["overall_top1_acc"],
        "overall_kl": final_test["overall_kl"],
        "value_r2": final_test["value_pwin_r2"],
        "causal_faithfulness_score": causal_score,
        "causal_test_mean_logit_snr": round(mean_lg_ratio, 4),
        "causal_test_mean_pwin_snr": agg_t.get("mean_pwin_snr", 0.0),
        "causal_test_mean_action_cosine": round(mean_test_cos, 4),
        "causal_test_mean_one_sided_cosine": agg_t.get("mean_one_sided_action_cosine", 0.0),
        "causal_test_mean_pwin_sign_acc": agg_t.get("mean_pwin_sign_acc", 0.0),
        "causal_test_mean_pwin_corr": agg_t.get("mean_pwin_corr", 0.0),
        "developmental_emergence_corr": final_probe_eval["emergence_spearman_rho"],
        "artifact_detection_recall": final_probe_eval["artifact_recall"],
        "num_active_hypotheses": final_test["num_active_rules"],
        "artifact_macro_f1": final_probe_eval["macro_f1"],
        "artifact_and_emergence_internal": final_probe_eval["combined_score"],
        "lofo_macro_f1": final_probe_eval["lofo_cv"]["macro_f1"],
        "lofo_emergence_rho": final_probe_eval["lofo_cv"]["emergence_spearman_rho"],
        "loso_macro_f1": final_probe_eval["loso_cv"]["macro_f1"],
        "loso_emergence_rho": final_probe_eval["loso_cv"]["emergence_spearman_rho"],
    }
    (res_dir / "metrics.json").write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")
    print("\n=== FINAL INTERNAL METRICS ===", json.dumps(metrics_out, indent=2))


if __name__ == "__main__":
    main()
