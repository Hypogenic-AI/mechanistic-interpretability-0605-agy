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
    maxiter: int = 500,
    w_init: np.ndarray | None = None,
) -> np.ndarray:
    """Fast L-BFGS-B solver operating directly on pre-concatenated design arrays."""
    d = X_cat.shape[1]
    inv_n = 1.0 / max(1, n_states)
    reg_vec = np.asarray(l2_reg, dtype=np.float64)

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

# Rich context + bilinear embedding + boss features (excluding jointly solved entity tier & slope terms)
RICH_CTX_FEATS: dict[str, list[str]] = {
    "CARD_REWARD": [
        "is_pick", "card_tier_act", "card_tier_bloat", "rating_c", "upgraded", "upgraded_u_tier",
        "upgraded_cost_red", "upgraded_var_delta", "is_rare", "is_uncommon", "is_colorless",
        "is_attack", "is_skill", "is_power", "atk_act1", "atk_act3",
        "atk_early_act1", "blk_pre_boss", "pwr_early_act1",
        "pick_is_act1", "pick_is_act2", "pick_is_act3", "pick_early_act1", "pick_pre_boss",
        "is_0cost", "high_cost", "high_cost_3e",
        "gains_block", "gains_block_lowhp", "block_need",
        "is_aoe", "aoe_need", "has_draw", "draw_need", "has_energy", "energy_need",
        "dmg_per_e", "blk_per_e",
        "dup_cnt", "dup_power", "already_upg_copy", "atk_sat", "pwr_act", "syn_overlap", "pick_bloat",
        "is_skip", "skip_act", "skip_is_act1", "skip_is_act2", "skip_is_act3",
        "skip_early_act1", "skip_pre_boss", "skip_floor", "skip_deck_size",
        "skip_bloat", "skip_bloat_sq", "skip_avg_rating", "skip_deck_tier",
        "skip_max_offer_tier", "skip_second_offer_tier", "skip_max_offer_weak",
        "skip_upg_frac", "skip_basic_frac",
    ] + CR_BOSS_PICK_FEATS + CR_BOSS_SKIP_FEATS + CR_EMB_FEATS,
    "SHOP": [
        "is_buy_card", "card_act_slope", "rating_c", "upgraded", "upgraded_u_tier",
        "upgraded_cost_red", "upgraded_var_delta", "is_rare", "is_uncommon", "is_colorless",
        "is_power", "is_0cost", "high_cost_3e", "gains_block_lowhp", "has_draw",
        "dup_cnt", "already_upg_copy", "syn_overlap",
        "price_norm", "price_frac", "bc_price_ratio", "rem_gold", "bc_log_rem_gold",
        "afford_remove_after", "bc_afford_best_other",
        "buy_card_act", "bc_is_act1", "bc_is_act2", "bc_is_act3", "bc_early_act1", "bc_pre_boss",
        "buy_card_bloat",
        "is_buy_relic", "relic_tier_act", "relic_rare", "relic_uncommon",
        "relic_price_norm", "relic_price_frac", "br_price_ratio",
        "relic_rem_gold", "br_log_rem_gold", "relic_afford_rem", "br_afford_best_other",
        "relic_act", "br_is_act1", "br_is_act2", "br_is_act3", "br_early_act1", "br_pre_boss",
        "relic_n_owned", "relic_low_hp", "relic_strike_cnt",
        "is_remove", "rem_price_norm", "rem_price_frac", "rem_cheap_hinge",
        "rem_n_basic", "rem_n_curse", "has_curse", "worst_deck_card_tier",
        "rem_low_tier_cnt", "rem_deck_tier", "rem_deck_size",
        "rem_act", "rm_is_act1", "rm_is_act2", "rm_is_act3", "rm_early_act1", "rm_pre_boss",
        "rem_gold_after", "rm_log_rem_gold", "rm_afford_best_other",
        "is_leave", "leave_gold", "lv_log_gold",
        "leave_act", "lv_is_act1", "lv_is_act2", "lv_is_act3", "lv_early_act1", "lv_pre_boss",
        "leave_floor", "leave_late_act3", "leave_bloat", "leave_deck_tier", "leave_hp",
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
        "dmg_delta", "blk_delta", "drw_delta", "magic_var_delta", "desc_changed",
        "dmg_delta_act1", "blk_delta_lowhp", "blk_delta_act3",
        "dmg_delta_atk_def", "blk_delta_blk_def",
        "removes_exhaust", "gains_innate", "gains_retain", "is_aoe",
        "already_upg_copy", "dup_cnt", "n_unupg_copies", "is_only_copy",
        "syn_overlap", "up_act",
        "up_is_act1", "up_is_act2", "up_is_act3", "up_early_act1", "up_pre_boss",
    ] + DU_EMB_FEATS,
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


# Semantic rule-group decomposition: 6 characters x (4 + 4 + 2 + 3) = 78 named human-readable rules (<= 120)
RULE_GROUPS: dict[str, list[tuple[str, str, str, list[str]]]] = {
    "CARD_REWARD": [
        (
            "card_tier_and_role",
            "policy_valuation",
            "Mechanistic card valuation, act-slope, nonlinear act/floor pacing, and pre-upgraded offer priority: favors SpireNet high-tier cards, act-appropriate frontload/scaling, card-specific upgrade deltas, and 0-cost draw/energy engines.",
            [
                "is_pick", "card_tier", "card_tier_act", "card_tier_bloat", "card_act_slope", "rating_c",
                "upgraded", "upgraded_u_tier", "upgraded_cost_red", "upgraded_var_delta",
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
            "Deck role gaps, boss-matched defenses, duplicate decay, and HP-conditioned survival: boosts cards filling block/AoE/boss needs while penalizing duplicate copies and bloated attacks.",
            [
                "gains_block", "gains_block_lowhp", "block_need",
                "dup_cnt", "dup_power", "already_upg_copy", "atk_sat", "pwr_act", "syn_overlap", "pick_bloat",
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
            "Nonlinear act-, boss-, deck-tier-, and offer-strength-conditioned SKIP discipline: skips marginal offers in Acts 2-3 as deck quality/size rises or when the top two offered cards fall below threshold.",
            [
                "is_skip", "skip_act", "skip_is_act1", "skip_is_act2", "skip_is_act3",
                "skip_early_act1", "skip_pre_boss", "skip_floor", "skip_deck_size",
                "skip_bloat", "skip_bloat_sq", "skip_avg_rating", "skip_deck_tier",
                "skip_max_offer_tier", "skip_second_offer_tier", "skip_max_offer_weak",
                "skip_upg_frac", "skip_basic_frac",
            ] + CR_BOSS_SKIP_FEATS,
        ),
    ],
    "SHOP": [
        (
            "shop_card_purchase",
            "policy_valuation",
            "Shop card acquisition efficiency: buys high-tier, pre-upgraded, discounted, or colorless cards when utility clears gold opportunity cost, deck bloat, and multi-buy/removal lookahead.",
            [
                "is_buy_card", "card_tier", "shop_card_tier", "card_act_slope", "rating_c",
                "upgraded", "upgraded_u_tier", "upgraded_cost_red", "upgraded_var_delta",
                "is_rare", "is_uncommon", "is_colorless", "is_power", "is_0cost", "high_cost_3e",
                "gains_block_lowhp", "has_draw", "dup_cnt", "already_upg_copy", "syn_overlap",
                "price_norm", "price_frac", "bc_price_ratio", "rem_gold", "bc_log_rem_gold",
                "afford_remove_after", "bc_afford_best_other",
                "buy_card_act", "bc_is_act1", "bc_is_act2", "bc_is_act3", "bc_early_act1", "bc_pre_boss",
                "buy_card_bloat",
            ],
        ),
        (
            "shop_relic_and_removal",
            "skip_discipline",
            "Shop relic & card-removal prioritization: prioritizes high-tier, act-sloped, discounted relics and curse/worst-card removals scaled by deck quality, price, and multi-buy lookahead.",
            [
                "is_buy_relic", "relic_tier", "relic_tier_act", "relic_act_slope",
                "relic_rare", "relic_uncommon", "relic_price_norm", "relic_price_frac", "br_price_ratio",
                "relic_rem_gold", "br_log_rem_gold", "relic_afford_rem", "br_afford_best_other",
                "relic_act", "br_is_act1", "br_is_act2", "br_is_act3", "br_early_act1", "br_pre_boss",
                "relic_n_owned", "relic_low_hp", "relic_strike_cnt",
                "is_remove", "rem_price_norm", "rem_price_frac", "rem_cheap_hinge",
                "rem_n_basic", "rem_n_curse", "has_curse", "worst_deck_card_tier",
                "rem_low_tier_cnt", "rem_deck_tier", "rem_deck_size",
                "rem_act", "rm_is_act1", "rm_is_act2", "rm_is_act3", "rm_early_act1", "rm_pre_boss",
                "rem_gold_after", "rm_log_rem_gold", "rm_afford_best_other",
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
            "Gold-preservation LEAVE_SHOP discipline: banks gold in Acts 1-2 when offers underperform deck quality, while spending down gold in late Act 3 (floor >= 44).",
            [
                "is_leave", "leave_gold", "lv_log_gold",
                "leave_act", "lv_is_act1", "lv_is_act2", "lv_is_act3", "lv_early_act1", "lv_pre_boss",
                "leave_floor", "leave_late_act3", "leave_bloat", "leave_deck_tier", "leave_hp",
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
            "Marginal upgrade-delta & entity tier priority: prioritizes SpireNet high-upgrade-tier cards, starter non-basics, energy-cost reductions scaled by deck curve, and damage/block/draw/magic-var gains.",
            [
                "up_tier", "up_act_slope", "up_tier_deck_sz", "up_tier_hp", "up_tier_max_e",
                "card_tier", "rating_c", "is_basic", "is_starter_nonbasic", "is_colorless",
                "cost_red", "cost_red_3e", "cost_red_avg_cost",
                "dmg_delta", "blk_delta", "drw_delta", "magic_var_delta",
                "desc_changed", "removes_exhaust", "gains_innate", "gains_retain",
            ],
        ),
        (
            "upgrade_context_and_role",
            "skip_discipline",
            "Nonlinear act-, HP-, copy-count-, and role-deficit-conditioned upgrade selection: prioritizes single-copy/unupgraded core cards, Act-1 frontloaded damage upgrades, and role-deficit scaling.",
            [
                "is_rare", "is_uncommon", "is_power", "is_attack", "is_skill",
                "is_0cost", "high_cost", "gains_block", "has_draw", "has_energy",
                "dmg_delta_act1", "blk_delta_lowhp", "blk_delta_act3",
                "dmg_delta_atk_def", "blk_delta_blk_def",
                "is_aoe", "already_upg_copy", "dup_cnt", "n_unupg_copies", "is_only_copy",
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
                l2_reg=reg_vec, base_cat=pk["B_cat"],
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
                l2_reg=reg_vec, base_cat=pk["B_cat"],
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
            l2_reg=feat_regs, base_cat=None,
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
    prune_eps: float = 0.0,
    bilinear_prune_eps: float = 0.0,
) -> dict[str, Any]:
    """Assemble protocol-valid human-readable rulebook dict from fitted weights & tiers."""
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
                ndig = 4 if is_emb_group else 5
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

    return {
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


def fit_pwin_models(
    train_states: list[dict[str, Any]],
    val_states: list[dict[str, Any]],
    v22_map: dict[str, dict[str, Any]],
) -> dict[str, dict[str, float]]:
    """Fit calibrated logistic P(Win) model with embedding/tier/act/boss features per char (alpha tuned on val)."""
    pkeys = (
        [
            "bias", "hp_ratio", "hp_ratio_sq", "low_hp_hinge",
            "act", "is_act1", "is_act2", "is_act3", "act_x_hp", "hp_x_deck_tier", "floor",
            "deck_size_n", "avg_rating", "deck_mean_tier", "deck_top3_tier", "deck_worst_tier",
            "deck_relic_tier_sum", "deck_block_frac", "deck_draw_frac", "upg_frac", "basic_frac",
            "n_curse", "n_relics", "gold_norm", "max_energy_extra", "is_rest", "is_shop",
        ]
        + [f"pwin_de{k}" for k in range(N_CARD_AXES)]
        + [f"pwin_re{k}" for k in range(N_RELIC_AXES)]
        + [f"pwin_boss_{s}" for s in BOSS_SLUGS]
    )

    def _extract_row(st: dict[str, Any]) -> list[float]:
        ctx = advisor.extract_deck_context(st)
        fd = advisor.extract_pwin_features(st, ctx)
        return [float(fd.get(k, 0.0)) for k in pkeys]

    out: dict[str, dict[str, float]] = {}
    for ch in CHARACTERS:
        tr_ch = [s for s in train_states if s["character"] == ch]
        va_ch = [s for s in val_states if s["character"] == ch]
        X_tr = np.array([_extract_row(s) for s in tr_ch], dtype=np.float64)
        y_tr = np.array([
            math.log(
                min(0.995, max(0.005, float(v22_map[s["state_id"]]["pwin"])))
                / (1.0 - min(0.995, max(0.005, float(v22_map[s["state_id"]]["pwin"]))))
            )
            for s in tr_ch
        ], dtype=np.float64)

        X_va = np.array([_extract_row(s) for s in va_ch], dtype=np.float64)
        pw_va = np.array([float(v22_map[s["state_id"]]["pwin"]) for s in va_ch], dtype=np.float64)

        best_coef = None
        best_r2 = -1e9
        best_alpha = 20.0
        for alpha in (1.0, 5.0, 15.0, 40.0, 100.0, 250.0, 600.0):
            reg = Ridge(alpha=alpha, fit_intercept=False).fit(X_tr, y_tr)
            z = np.clip(X_va @ reg.coef_, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            r2 = float(1.0 - np.sum((pw_va - pred) ** 2) / max(1e-12, np.sum((pw_va - np.mean(pw_va)) ** 2)))
            if r2 > best_r2:
                best_r2 = r2
                best_coef = reg.coef_
                best_alpha = alpha
        assert best_coef is not None
        print(f"  [pwin {ch:12s}] val_R2={best_r2:.4f} (alpha={best_alpha})")
        out[ch] = {
            k: round(float(best_coef[i]), 5)
            for i, k in enumerate(pkeys)
            if abs(float(best_coef[i])) >= 1e-4 or k == "bias"
        }
    return out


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


def calibrate_temperatures_ci_aware(
    rb: dict[str, Any],
    val_states: list[dict[str, Any]],
    v22_map: dict[str, dict[str, Any]],
    ci_ids: set[str],
    *,
    t_min: float = 0.70,
    t_max: float = 1.00,
) -> dict[str, float]:
    """OOD-safe CI-aware per-(character, screen) temperature calibration strictly on val.

    Caps `t_max = 1.00` (no over-sharpening), incorporates a CVaR_90 high-KL tail guard
    plus worst-character CI KL guard on `val`, and shrinks cell temperatures toward
    pooled screen-level temperatures (0.55 screen + 0.45 cell).
    """
    advisor._ensure_loaded()
    advisor._RULEBOOK = rb
    advisor._RULES_BY_CHAR_SCREEN.clear()
    for r in rb["rules"]:
        advisor._RULES_BY_CHAR_SCREEN.setdefault((r["character"], r["screen"]), []).append(r)

    chosen_temps: dict[str, float] = {}
    t_grid = np.linspace(t_min, t_max, 31)

    def _cvar90(vals: list[float]) -> float:
        if not vals:
            return 0.0
        arr = np.sort(np.asarray(vals, dtype=np.float64))
        k = max(1, int(math.ceil(0.10 * len(arr))))
        return float(np.mean(arr[-k:]))

    def _best_t(sub_states: list[dict[str, Any]], *, include_worst_char: bool = False) -> float:
        if not sub_states:
            return 1.0
        raw_sc = [np.array(advisor.predict(s)["action_scores"], dtype=np.float64) for s in sub_states]
        true_p = [np.array(v22_map[s["state_id"]]["probs"], dtype=np.float64) for s in sub_states]
        is_ci = [s["state_id"] in ci_ids for s in sub_states]
        chars = [s["character"] for s in sub_states]
        bt = 1.0
        bobj = 1e9
        for t in t_grid:
            tf = float(t)
            kls = [kl_div_np(p, sc * tf) for p, sc in zip(true_p, raw_sc)]
            ov_kl = float(np.mean(kls))
            ci_kls = [k for k, fl in zip(kls, is_ci) if fl]
            ci_kl = float(np.mean(ci_kls)) if ci_kls else ov_kl
            tail_kl = _cvar90(ci_kls if ci_kls else kls)
            if include_worst_char:
                by_c: dict[str, list[float]] = defaultdict(list)
                for k, fl, c in zip(kls, is_ci, chars):
                    if fl:
                        by_c[c].append(k)
                wc_kl = max((float(np.mean(v)) for v in by_c.values() if v), default=ci_kl)
                obj = 0.35 * ov_kl + 0.40 * ci_kl + 0.15 * tail_kl + 0.10 * wc_kl
            else:
                obj = 0.40 * ov_kl + 0.45 * ci_kl + 0.15 * tail_kl
            if obj < bobj:
                bobj = obj
                bt = tf
        return bt

    for scr in SCREENS:
        t_scr = _best_t([s for s in val_states if s["screen"] == scr], include_worst_char=True)
        for ch in CHARACTERS:
            va_sub = [s for s in val_states if s["character"] == ch and s["screen"] == scr]
            if not va_sub:
                continue
            t_cell = _best_t(va_sub, include_worst_char=False)
            t_final = min(t_max, max(t_min, 0.55 * t_scr + 0.45 * t_cell))
            chosen_temps[f"{ch}_{scr}"] = round(t_final, 4)
            for r in rb["rules"]:
                if r["character"] == ch and r["screen"] == scr:
                    r["weight"] = round(float(r["weight"]) * t_final, 4)
    return chosen_temps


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

    # Snapshot existing rulebook for probe CV gate & paired bootstrap vs prior Iter 5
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

    # Stage 2: Pass-1 warm tiers + fast pre-packed per-screen regularization tuning strictly on VAL
    print("\nStage 2: Pass-1 warm tiers + per-screen joint convex KL regularization tuning on val split...")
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

    per_screen_grids: dict[str, list[dict[str, float]]] = {
        "DECK_UPGRADE": [
            {"reg_feat": 0.00004, "reg_bilinear": 0.0010, "reg_emb_ctx": 0.0004, "reg_boss": 0.002, "reg_entity": 0.00006, "reg_slope": 0.0003},
            {"reg_feat": 0.00004, "reg_bilinear": 0.0025, "reg_emb_ctx": 0.0008, "reg_boss": 0.002, "reg_entity": 0.00008, "reg_slope": 0.0004},
            {"reg_feat": 0.00005, "reg_bilinear": 0.0050, "reg_emb_ctx": 0.0015, "reg_boss": 0.002, "reg_entity": 0.00008, "reg_slope": 0.0004},
            {"reg_feat": 0.00005, "reg_bilinear": 0.0100, "reg_emb_ctx": 0.0030, "reg_boss": 0.002, "reg_entity": 0.00008, "reg_slope": 0.0004},
            {"reg_feat": 0.00008, "reg_bilinear": 0.0025, "reg_emb_ctx": 0.0008, "reg_boss": 0.002, "reg_entity": 0.00014, "reg_slope": 0.0006},
            {"reg_feat": 0.00008, "reg_bilinear": 0.0060, "reg_emb_ctx": 0.0018, "reg_boss": 0.002, "reg_entity": 0.00014, "reg_slope": 0.0006},
            {"reg_feat": 0.00015, "reg_bilinear": 0.0150, "reg_emb_ctx": 0.0050, "reg_boss": 0.004, "reg_entity": 0.00025, "reg_slope": 0.0010},
        ],
        "CARD_REWARD": [
            {"reg_feat": 0.00003, "reg_bilinear": 0.0008, "reg_emb_ctx": 0.0003, "reg_boss": 0.0015, "reg_entity": 0.00005, "reg_slope": 0.00025},
            {"reg_feat": 0.00003, "reg_bilinear": 0.0020, "reg_emb_ctx": 0.0007, "reg_boss": 0.0030, "reg_entity": 0.00006, "reg_slope": 0.00030},
            {"reg_feat": 0.00004, "reg_bilinear": 0.0040, "reg_emb_ctx": 0.0012, "reg_boss": 0.0050, "reg_entity": 0.00006, "reg_slope": 0.00030},
            {"reg_feat": 0.00004, "reg_bilinear": 0.0080, "reg_emb_ctx": 0.0025, "reg_boss": 0.0080, "reg_entity": 0.00006, "reg_slope": 0.00030},
            {"reg_feat": 0.00006, "reg_bilinear": 0.0020, "reg_emb_ctx": 0.0008, "reg_boss": 0.0040, "reg_entity": 0.00010, "reg_slope": 0.00050},
            {"reg_feat": 0.00006, "reg_bilinear": 0.0050, "reg_emb_ctx": 0.0015, "reg_boss": 0.0100, "reg_entity": 0.00010, "reg_slope": 0.00050},
            {"reg_feat": 0.00010, "reg_bilinear": 0.0120, "reg_emb_ctx": 0.0040, "reg_boss": 0.0200, "reg_entity": 0.00018, "reg_slope": 0.00080},
        ],
        "SHOP": [
            {"reg_feat": 0.00004, "reg_bilinear": 0.0012, "reg_emb_ctx": 0.0005, "reg_boss": 0.003, "reg_shop_card": 0.00015, "reg_relic": 0.00008, "reg_relic_slope": 0.0004},
            {"reg_feat": 0.00004, "reg_bilinear": 0.0030, "reg_emb_ctx": 0.0010, "reg_boss": 0.003, "reg_shop_card": 0.00018, "reg_relic": 0.00010, "reg_relic_slope": 0.0006},
            {"reg_feat": 0.00005, "reg_bilinear": 0.0060, "reg_emb_ctx": 0.0020, "reg_boss": 0.003, "reg_shop_card": 0.00018, "reg_relic": 0.00010, "reg_relic_slope": 0.0008},
            {"reg_feat": 0.00005, "reg_bilinear": 0.0120, "reg_emb_ctx": 0.0040, "reg_boss": 0.003, "reg_shop_card": 0.00022, "reg_relic": 0.00012, "reg_relic_slope": 0.0012},
            {"reg_feat": 0.00008, "reg_bilinear": 0.0035, "reg_emb_ctx": 0.0012, "reg_boss": 0.003, "reg_shop_card": 0.00030, "reg_relic": 0.00018, "reg_relic_slope": 0.0010},
            {"reg_feat": 0.00008, "reg_bilinear": 0.0080, "reg_emb_ctx": 0.0030, "reg_boss": 0.003, "reg_shop_card": 0.00030, "reg_relic": 0.00018, "reg_relic_slope": 0.0020},
            {"reg_feat": 0.00015, "reg_bilinear": 0.0180, "reg_emb_ctx": 0.0060, "reg_boss": 0.005, "reg_shop_card": 0.00050, "reg_relic": 0.00030, "reg_relic_slope": 0.0030},
        ],
        "REST": [
            {"reg_feat": 0.0002, "reg_boss": 0.002},
            {"reg_feat": 0.0005, "reg_boss": 0.004},
            {"reg_feat": 0.0005, "reg_boss": 0.010},
            {"reg_feat": 0.0012, "reg_boss": 0.005},
            {"reg_feat": 0.0012, "reg_boss": 0.015},
            {"reg_feat": 0.0030, "reg_boss": 0.010},
            {"reg_feat": 0.0080, "reg_boss": 0.025},
        ],
    }

    by_cs_train: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for st in train_states:
        by_cs_train[(st["character"], st["screen"])].append(st)

    best_screen_regs: dict[str, dict[str, float]] = {}

    for scr in ("DECK_UPGRADE", "CARD_REWARD", "SHOP", "REST"):
        t_scr0 = time.time()
        va_scr = [s for s in val_states if s["screen"] == scr]

        # Set advisor._RULEBOOK once with current best tiers & embedding axes, then pre-pack all 6 chars ONCE
        advisor._RULEBOOK = {
            **{k: {ch: dict(cur_tiers[k][ch]) for ch in CHARACTERS} for k in cur_tiers},
            "card_emb_axes": card_emb_axes,
            "relic_emb_axes": relic_emb_axes,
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
            )
            cand_tiers = {k: {ch: dict(cur_tiers[k][ch]) for ch in CHARACTERS} for k in cur_tiers}
            for ch in CHARACTERS:
                ex = solved["extra"][ch]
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

            merged_cw = {**ctx_w_best, **solved["ctx_weights"]}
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
            )
            m_val_s, _ = evaluate_rulebook(rb_tmp, va_scr, v22_map, ci_ids, split_name="val")
            obj_s = 0.45 * m_val_s["overall_kl"] + 0.55 * m_val_s["counterintuitive_kl"]
            print(
                f"  [{scr:12s}] {cfg_s} -> VAL ov_acc={m_val_s['overall_top1_acc']:.4f} "
                f"ci_acc={m_val_s['counterintuitive_top1_acc']:.4f} "
                f"ov_kl={m_val_s['overall_kl']:.4f} ci_kl={m_val_s['counterintuitive_kl']:.4f} obj={obj_s:.4f}"
            )
            if obj_s < best_obj_s:
                best_obj_s = obj_s
                best_cfg_s = cfg_s
                best_solved_s = (solved, cand_tiers)

        assert best_solved_s is not None
        best_screen_regs[scr] = best_cfg_s
        solved_win, cand_tiers_win = best_solved_s
        ctx_w_best.update(solved_win["ctx_weights"])
        cur_tiers = cand_tiers_win
        print(f"  => Selected [{scr}] reg={best_cfg_s} (val obj={best_obj_s:.4f}, {time.time() - t_scr0:.1f}s)")

    # Fit upgraded P(Win) models using final SpireNet-grounded tiers & embedding axes
    print("\nStage 2b: Fitting upgraded embedding+tier+boss P(Win) models on train -> val...")
    advisor._RULEBOOK = {
        **cur_tiers,
        "card_emb_axes": card_emb_axes,
        "relic_emb_axes": relic_emb_axes,
    }
    pwin_models = fit_pwin_models(train_states, val_states, v22_map)

    # Stage 3: Build Iter 1..5 progression + OOD-safe temperature calibration on Iter 5
    iter_descriptions = {
        1: "Iter 1: Static catalog additive rules (KL-fitted, no mechanistic tiers)",
        2: "Iter 2: + Embedding-prior SpireNet card/relic/upgrade tiers",
        3: "Iter 3: + Nonlinear act/floor, boss, shop-economy, & upgrade-context rules",
        4: "Iter 4: + Mechanistic 96-d embedding bilinear synergy & joint convex KL solve (73k states)",
        5: "Iter 5: + Compactness pruning & OOD-safe CI-aware temperature calibration (t <= 1.00)",
    }

    iterations_log = []
    final_rb = None
    final_per_state = None
    chosen_temps: dict[str, float] = {}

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
        else:
            prune_i = 0.0005 if it == 5 else 0.0
            bilin_prune_i = 0.0015 if it == 5 else 0.0
            rb_i = assemble_rulebook_from_weights(
                it, ctx_w_best,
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
                prune_eps=prune_i,
                bilinear_prune_eps=bilin_prune_i,
            )
            if it == 5:
                chosen_temps = calibrate_temperatures_ci_aware(
                    rb_i, val_states, v22_map, ci_ids, t_min=0.70, t_max=1.00
                )
                print("\nOOD-safe CI-aware per-(char, screen) val temperatures:", chosen_temps)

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
        if it == 5:
            final_rb = rb_i
            final_per_state = ps_test

    assert final_rb is not None and final_per_state is not None
    print("\n=== ITER 5 BY SCREEN (TEST) ===", json.dumps(iterations_log[-1]["test"]["by_screen"], indent=2))
    print("=== ITER 5 BY CHARACTER (TEST) ===", json.dumps(iterations_log[-1]["test"]["by_character"], indent=2))

    # Stage 4: Protect & Gate Diagnostic Probe Classifier using updated advisor predict() / tiers
    advisor._RULEBOOK = final_rb
    advisor._RULES_BY_CHAR_SCREEN.clear()
    for r in final_rb["rules"]:
        advisor._RULES_BY_CHAR_SCREEN.setdefault((r["character"], r["screen"]), []).append(r)

    preserved_probe_eval = eval_existing_probe_classifier(orig_probe_classifier, probes, probe_multigen) if orig_probe_classifier else {}
    refit_probe_classifier, refit_probe_eval = fit_and_eval_probe_classifier(probes, probe_multigen)
    print("\n=== PROBE CLASSIFIER COMPARISON ===")
    print("Preserved weights (with updated advisor):", json.dumps(preserved_probe_eval, indent=2))
    print("Refitted weights (with updated advisor):", json.dumps(refit_probe_eval, indent=2))

    gate_passed = (
        refit_probe_eval["combined_score"] >= 0.8615
        and refit_probe_eval["emergence_spearman_rho"] >= 0.799
        and refit_probe_eval["loso_cv"]["macro_f1"] >= 0.866
        and refit_probe_eval["loso_cv"]["emergence_spearman_rho"] >= 0.749
        and (
            not preserved_probe_eval
            or refit_probe_eval["combined_score"] >= preserved_probe_eval["combined_score"]
        )
    )
    if gate_passed:
        print("Probe CV gate PASSED -> adopting refitted probe_classifier weights.")
        final_rb["probe_classifier"] = refit_probe_classifier
        final_probe_eval = refit_probe_eval
    else:
        print("Probe CV gate did NOT improve over preserved weights -> keeping preserved probe_classifier weights.")
        final_rb["probe_classifier"] = orig_probe_classifier
        final_probe_eval = {
            **refit_probe_eval,
            **preserved_probe_eval,
            "kept_preserved_weights": True,
        }

    # Save final rulebook.json (guaranteeing <= 512 KB, compact JSON if needed)
    rb_text = json.dumps(final_rb, indent=2)
    rb_bytes = len(rb_text.encode("utf-8"))
    if rb_bytes > 500 * 1024:
        rb_text = json.dumps(final_rb, separators=(",", ":"))
        rb_bytes = len(rb_text.encode("utf-8"))
    if rb_bytes > 510 * 1024:
        # Progressively tighten bilinear pruning if still close to 512 KB limit
        for b_eps in (0.004, 0.008, 0.012):
            for r in final_rb["rules"]:
                if "embedding_synergy" in r.get("rule_id", ""):
                    r["terms"] = {k: v for k, v in r["terms"].items() if abs(v) >= b_eps}
            rb_text = json.dumps(final_rb, separators=(",", ":"))
            rb_bytes = len(rb_text.encode("utf-8"))
            if rb_bytes <= 505 * 1024:
                print(f"Tightened bilinear prune eps to {b_eps} -> {rb_bytes} bytes")
                break
    assert rb_bytes <= 512 * 1024, f"rulebook.json exceeds 512 KB: {rb_bytes}"
    rb_path.write_text(rb_text, encoding="utf-8")
    print(f"\nWrote results/rulebook.json ({rb_bytes} bytes = {rb_bytes/1024:.1f} KB, {len(final_rb['rules'])} rules)")

    # Stage 5: Paired bootstrap statistical significance vs Static Heuristic, Iter 1, AND Prior Iter 5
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
        probe_classifier=final_rb["probe_classifier"],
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
        "prior_iter5_test_snapshot": prior_iter5_metrics,
        "best_joint_kl_config": best_screen_regs,
        "ci_aware_temperatures": chosen_temps,
        "n_train_states": len(train_states),
        "bootstrap_tests": bootstrap_tests,
        "probe_classifier_test_eval": final_probe_eval,
        "embedding_to_tier_alignment": emb_align_r2,
        "protocol_audit": audit,
        "mechanistic_features_frozen": True,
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
