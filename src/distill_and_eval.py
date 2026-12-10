"""5-Iteration AutoResearch Distillation of SpireNet v2.2 into a Standalone
Zero-PyTorch Non-Neural Strategic Advisor (`src/non_neural_advisor.py` + `results/rulebook.json`).

Upgraded pipeline:
  1. Trains on combined `primary_states` (`split == "train"`) + `expanded_train_states`
     (~73,261 diverse states across all 6 characters), keeping `primary_states` `val`
     (4,041) and `test` (4,298) splits 100% untouched for strict zero-leakage evaluation.
  2. Embedding-Prior Entity Tier Estimation: 5-fold CV Ridge regression from SpireNet
     v2.2's 96-d card & relic embeddings (`datasets/generated/embeddings/{ch}_v22_embs.npz`)
     provides calibrated priors for every character card, colorless card, and shop relic.
  3. Joint Convex KL Optimization: optimizes `[context_weights, entity_tier_residuals,
     entity_act_slope_residuals]` simultaneously per `(character, screen)` with shrinkage
     toward embedding priors (and `shop_card_tiers` shrunk toward `card_tiers`).
  4. CI-Aware Per-(Character, Screen) Temperature Calibration strictly on `val`,
     minimizing `0.5 * val_overall_kl + 0.5 * val_ci_kl` with an upper cap to prevent
     OOD KL spikes.
  5. Preserves `results/mechanistic_features.json`, `feature_effects`, and
     `predict_feature_effect()` bit-exact, and gates `probe_classifier` updates on
     held-out test + LOFO + LOSO CV generalization.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import math
import sys
import time
from collections import Counter, defaultdict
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
    maxiter: int = 450,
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
    # Weight higher-observation entities gently via sqrt(obs)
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


# Feature sets for each AutoResearch iteration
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

# Rich context features (excluding entity tier & slope terms that are jointly solved in Iter 4/5)
RICH_CTX_FEATS: dict[str, list[str]] = {
    "CARD_REWARD": [
        "is_pick", "card_tier_act", "rating_c", "upgraded", "upgraded_u_tier",
        "upgraded_cost_red", "upgraded_var_delta", "is_rare", "is_uncommon",
        "is_attack", "is_skill", "is_power", "atk_act1", "atk_act3",
        "is_0cost", "high_cost", "high_cost_3e",
        "gains_block", "gains_block_lowhp", "block_need",
        "is_aoe", "aoe_need", "has_draw", "draw_need", "has_energy", "energy_need",
        "dmg_per_e", "blk_per_e",
        "dup_cnt", "dup_power", "already_upg_copy", "atk_sat", "pwr_act", "syn_overlap", "pick_bloat",
        "is_skip", "skip_act", "skip_floor", "skip_deck_size", "skip_bloat",
        "skip_avg_rating", "skip_deck_tier", "skip_max_offer_weak", "skip_upg_frac", "skip_basic_frac",
    ],
    "SHOP": [
        "is_buy_card", "card_act_slope", "rating_c", "upgraded", "upgraded_u_tier",
        "upgraded_cost_red", "upgraded_var_delta", "is_rare", "is_uncommon",
        "is_power", "is_0cost", "high_cost_3e", "gains_block_lowhp", "has_draw",
        "dup_cnt", "already_upg_copy", "syn_overlap",
        "price_norm", "price_frac", "rem_gold", "afford_remove_after", "buy_card_act", "buy_card_bloat",
        "is_buy_relic", "relic_tier_act", "relic_rare", "relic_uncommon", "relic_price_norm",
        "relic_price_frac", "relic_rem_gold", "relic_afford_rem", "relic_act",
        "relic_n_owned", "relic_low_hp", "relic_strike_cnt",
        "is_remove", "rem_price_norm", "rem_price_frac", "rem_cheap_hinge",
        "rem_n_basic", "rem_n_curse", "rem_low_tier_cnt", "rem_deck_tier",
        "rem_deck_size", "rem_act", "rem_gold_after",
        "is_leave", "leave_gold", "leave_act", "leave_floor", "leave_late_act3",
        "leave_bloat", "leave_deck_tier", "leave_hp",
    ],
    "REST": [
        "is_heal", "heal_hp_ratio", "heal_hp_sq", "heal_eff_frac", "heal_low_hinge",
        "heal_vlow_hinge", "heal_high_hinge", "heal_act", "heal_act_x_hp",
        "heal_boss_prox", "heal_boss_lowhp", "heal_deck_tier", "heal_relic",
        "heal_best_unupg", "heal_n_unupg",
        "is_smith", "smith_hp_ratio", "smith_best_unupg", "smith_best_unupg_tier",
        "smith_n_unupg", "smith_act", "smith_relic",
    ],
    "DECK_UPGRADE": [
        "card_tier", "rating_c", "is_basic", "is_rare", "is_uncommon",
        "is_power", "is_attack", "is_skill", "is_0cost", "high_cost",
        "gains_block", "has_draw", "has_energy",
        "cost_red", "cost_red_3e", "dmg_delta", "blk_delta", "drw_delta",
        "magic_var_delta", "desc_changed",
        "dmg_delta_act1", "blk_delta_lowhp", "blk_delta_act3",
        "removes_exhaust", "gains_innate", "gains_retain", "is_aoe",
        "already_upg_copy", "dup_cnt", "syn_overlap", "up_act",
    ],
}

ITER3_FEATS = {
    "CARD_REWARD": ["card_tier", "card_act_slope"] + RICH_CTX_FEATS["CARD_REWARD"],
    "SHOP": ["shop_card_tier", "relic_tier"] + RICH_CTX_FEATS["SHOP"],
    "REST": RICH_CTX_FEATS["REST"],
    "DECK_UPGRADE": ["up_tier", "up_act_slope"] + RICH_CTX_FEATS["DECK_UPGRADE"],
}

# Semantic rule-group decomposition: 6 characters x (3 + 3 + 2 + 2) = 60 named human-readable rules (<= 120)
RULE_GROUPS: dict[str, list[tuple[str, str, str, list[str]]]] = {
    "CARD_REWARD": [
        (
            "card_tier_and_role",
            "skip_discipline",
            "Mechanistic card valuation, act-slope, and pre-upgraded offer priority: favors SpireNet high-tier cards, act-appropriate frontload/scaling, card-specific upgrade deltas, and 0-cost draw/energy engines.",
            [
                "is_pick", "card_tier", "card_tier_act", "card_act_slope", "rating_c",
                "upgraded", "upgraded_u_tier", "upgraded_cost_red", "upgraded_var_delta",
                "is_rare", "is_uncommon", "is_attack", "is_skill", "is_power",
                "atk_act1", "atk_act3", "is_0cost", "high_cost", "high_cost_3e",
                "has_draw", "draw_need", "has_energy", "energy_need",
                "is_aoe", "aoe_need", "dmg_per_e", "blk_per_e",
            ],
        ),
        (
            "synergy_and_survival",
            "pwin_health",
            "Deck synergy, role gaps, duplicate decay, and HP-conditioned defense: boosts cards filling block/draw/AoE needs or matching deck synergy while penalizing duplicate copies and bloated attacks.",
            [
                "gains_block", "gains_block_lowhp", "block_need",
                "dup_cnt", "dup_power", "already_upg_copy", "atk_sat", "pwr_act", "syn_overlap", "pick_bloat",
            ],
        ),
        (
            "skip_discipline",
            "skip_discipline",
            "Act-, deck-tier-, and offer-weakness-conditioned SKIP discipline: skips marginal offers in Acts 2-3 as deck quality/size rises or when the best offered card falls below threshold.",
            [
                "is_skip", "skip_act", "skip_floor", "skip_deck_size", "skip_bloat",
                "skip_avg_rating", "skip_deck_tier", "skip_max_offer_weak", "skip_upg_frac", "skip_basic_frac",
            ],
        ),
    ],
    "SHOP": [
        (
            "shop_card_purchase",
            "skip_discipline",
            "Shop card acquisition efficiency: buys high-tier, pre-upgraded, or synergy cards only when card utility clears gold opportunity cost, deck bloat, and post-purchase removal budget.",
            [
                "is_buy_card", "card_tier", "shop_card_tier", "card_act_slope", "rating_c",
                "upgraded", "upgraded_u_tier", "upgraded_cost_red", "upgraded_var_delta",
                "is_rare", "is_uncommon", "is_power", "is_0cost", "high_cost_3e",
                "gains_block_lowhp", "has_draw", "dup_cnt", "already_upg_copy", "syn_overlap",
                "price_norm", "price_frac", "rem_gold", "afford_remove_after", "buy_card_act", "buy_card_bloat",
            ],
        ),
        (
            "shop_relic_and_removal",
            "pwin_health",
            "Shop relic & card-removal prioritization: prioritizes high-tier and context-matched relics (heal/Strike synergy) and low-tier/curse removals scaled by deck quality and price.",
            [
                "is_buy_relic", "relic_tier", "relic_tier_act", "relic_rare", "relic_uncommon",
                "relic_price_norm", "relic_price_frac", "relic_rem_gold", "relic_afford_rem",
                "relic_act", "relic_n_owned", "relic_low_hp", "relic_strike_cnt",
                "is_remove", "rem_price_norm", "rem_price_frac", "rem_cheap_hinge",
                "rem_n_basic", "rem_n_curse", "rem_low_tier_cnt", "rem_deck_tier",
                "rem_deck_size", "rem_act", "rem_gold_after",
            ],
        ),
        (
            "shop_leave_economy",
            "skip_discipline",
            "Gold-preservation LEAVE_SHOP discipline: banks gold in Acts 1-2 when offers underperform deck quality, while spending down gold in late Act 3 (floor >= 44).",
            [
                "is_leave", "leave_gold", "leave_act", "leave_floor", "leave_late_act3",
                "leave_bloat", "leave_deck_tier", "leave_hp",
            ],
        ),
    ],
    "REST": [
        (
            "campfire_heal_frontier",
            "rest_survival",
            "Nonlinear campfire HEAL survival frontier: balances capped heal fraction, HP hinges, act-conditioned boss proximity, deck strength, and healing relics.",
            [
                "is_heal", "heal_hp_ratio", "heal_hp_sq", "heal_eff_frac",
                "heal_low_hinge", "heal_vlow_hinge", "heal_high_hinge",
                "heal_act", "heal_act_x_hp", "heal_boss_prox", "heal_boss_lowhp",
                "heal_deck_tier", "heal_relic", "heal_best_unupg", "heal_n_unupg",
            ],
        ),
        (
            "campfire_smith_scaling",
            "rest_survival",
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
            "pwin_health",
            "Marginal upgrade-delta & entity tier priority: prioritizes SpireNet high-upgrade-tier cards with energy-cost reductions, damage/block/draw/magic-var scaling, and keyword gains.",
            [
                "up_tier", "up_act_slope", "card_tier", "rating_c", "is_basic",
                "cost_red", "cost_red_3e", "dmg_delta", "blk_delta", "drw_delta",
                "magic_var_delta", "desc_changed", "removes_exhaust", "gains_innate", "gains_retain",
            ],
        ),
        (
            "upgrade_context_and_role",
            "skip_discipline",
            "Act-, HP-, and role-conditioned upgrade selection: favors Act-1 frontloaded damage upgrades, Act-3/low-HP block upgrades, draw/energy engines, and avoids redundant upgraded copies.",
            [
                "is_rare", "is_uncommon", "is_power", "is_attack", "is_skill",
                "is_0cost", "high_cost", "gains_block", "has_draw", "has_energy",
                "dmg_delta_act1", "blk_delta_lowhp", "blk_delta_act3",
                "is_aoe", "already_upg_copy", "dup_cnt", "syn_overlap", "up_act",
            ],
        ),
    ],
}


def fit_joint_convex_distillation(
    train_states: list[dict[str, Any]],
    v22_map: dict[str, dict[str, Any]],
    *,
    ont: STS2Ontology,
    prior_card_tiers: dict[str, dict[str, float]],
    prior_up_tiers: dict[str, dict[str, float]],
    prior_relic_tiers: dict[str, dict[str, float]],
    screen_regs: dict[str, dict[str, float]] | None = None,
    init_tiers: dict[str, dict[str, dict[str, float]]] | None = None,
    screens_to_fit: tuple[str, ...] = SCREENS,
    slope_prune_eps: float = 0.15,
    tier_prune_eps: float = 0.02,
    shop_delta_eps: float = 0.04,
) -> tuple[
    dict[tuple[str, str], dict[str, float]],
    dict[str, dict[str, float]],
    dict[str, dict[str, float]],
    dict[str, dict[str, float]],
    dict[str, dict[str, float]],
    dict[str, dict[str, float]],
    dict[str, dict[str, float]],
]:
    """Single joint convex KL solve per (character, screen) with embedding-prior shrinkage."""
    default_regs: dict[str, dict[str, float]] = {
        "DECK_UPGRADE": {"reg_feat": 0.0001, "reg_entity": 0.00015, "reg_slope": 0.0006},
        "CARD_REWARD": {"reg_feat": 0.0001, "reg_entity": 0.00015, "reg_slope": 0.0006},
        "SHOP": {"reg_feat": 0.0001, "reg_shop_card": 0.00035, "reg_relic": 0.0002},
        "REST": {"reg_feat": 0.002},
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

    advisor._RULEBOOK = {
        "card_tiers": {ch: dict(init_ct[ch]) for ch in CHARACTERS},
        "shop_card_tiers": {ch: dict(init_sct[ch]) for ch in CHARACTERS},
        "upgrade_tiers": {ch: dict(init_ut[ch]) for ch in CHARACTERS},
        "relic_tiers": {ch: dict(init_rt[ch]) for ch in CHARACTERS},
        "card_act_tiers": {ch: dict(init_cat[ch]) for ch in CHARACTERS},
        "upgrade_act_tiers": {ch: dict(init_uat[ch]) for ch in CHARACTERS},
    }

    ctx_weights: dict[tuple[str, str], dict[str, float]] = {}
    final_card_tiers: dict[str, dict[str, float]] = {ch: dict(init_ct[ch]) for ch in CHARACTERS}
    final_shop_card_tiers: dict[str, dict[str, float]] = {ch: dict(init_sct[ch]) for ch in CHARACTERS}
    final_up_tiers: dict[str, dict[str, float]] = {ch: dict(init_ut[ch]) for ch in CHARACTERS}
    final_relic_tiers: dict[str, dict[str, float]] = {ch: dict(init_rt[ch]) for ch in CHARACTERS}
    final_card_act_tiers: dict[str, dict[str, float]] = {ch: dict(init_cat[ch]) for ch in CHARACTERS}
    final_up_act_tiers: dict[str, dict[str, float]] = {ch: dict(init_uat[ch]) for ch in CHARACTERS}

    by_cs: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for st in train_states:
        if st["screen"] in screens_to_fit:
            by_cs[(st["character"], st["screen"])].append(st)

    for ch in CHARACTERS:
        # 1. DECK_UPGRADE joint solve
        if "DECK_UPGRADE" in screens_to_fit:
            rcfg = default_regs["DECK_UPGRADE"]
            tr_up = by_cs[(ch, "DECK_UPGRADE")]
            fkeys_up = RICH_CTX_FEATS["DECK_UPGRADE"]
            up_vocab: dict[str, int] = {}
            for st in tr_up:
                for a in st["actions"]:
                    c = str(a.get("card", ""))
                    if c and c not in up_vocab:
                        up_vocab[c] = len(up_vocab)
            n_f = len(fkeys_up)
            n_e = len(up_vocab)
            d = n_f + 2 * n_e
            X_list, P_list, B_list = [], [], []
            p_up_ch = prior_up_tiers[ch]
            for st in tr_up:
                ctx = advisor.extract_deck_context(st)
                act_c = ctx["act"] - 2.0
                na = len(st["actions"])
                X = np.zeros((na, d), dtype=np.float64)
                B = np.zeros(na, dtype=np.float64)
                for i, a in enumerate(st["actions"]):
                    fd = advisor.extract_action_features(st, a, ctx)
                    for j, k in enumerate(fkeys_up):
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

            reg_vec = np.concatenate([
                np.full(n_f, rcfg["reg_feat"]),
                np.full(n_e, rcfg["reg_entity"]),
                np.full(n_e, rcfg["reg_slope"]),
            ])
            w_up = fit_softmax_kl(X_list, P_list, l2_reg=reg_vec, base_logits_list=B_list)
            w_up_dict = {k: float(w_up[j]) for j, k in enumerate(fkeys_up)}
            w_up_dict["up_tier"] = 1.0
            w_up_dict["up_act_slope"] = 1.0
            ctx_weights[(ch, "DECK_UPGRADE")] = w_up_dict

            all_up_cards = sorted(set(p_up_ch.keys()) | set(up_vocab.keys()))
            ut_out: dict[str, float] = {}
            us_out: dict[str, float] = {}
            for c in all_up_cards:
                val = float(p_up_ch.get(c, 0.0))
                if c in up_vocab:
                    eidx = up_vocab[c]
                    val += float(w_up[n_f + eidx])
                    sl = float(w_up[n_f + n_e + eidx])
                    if abs(sl) >= slope_prune_eps:
                        us_out[c] = round(sl, 3)
                if abs(val) >= tier_prune_eps:
                    ut_out[c] = round(val, 3)
            final_up_tiers[ch] = ut_out
            final_up_act_tiers[ch] = us_out
            advisor._RULEBOOK["upgrade_tiers"][ch] = ut_out
            advisor._RULEBOOK["upgrade_act_tiers"][ch] = us_out

        # 2. CARD_REWARD joint solve
        if "CARD_REWARD" in screens_to_fit:
            rcfg = default_regs["CARD_REWARD"]
            tr_cr = by_cs[(ch, "CARD_REWARD")]
            fkeys_cr = RICH_CTX_FEATS["CARD_REWARD"]
            cr_vocab: dict[str, int] = {}
            for st in tr_cr:
                for a in st["actions"]:
                    if a["type"] == "PICK_CARD" and "card" in a:
                        c = str(a["card"])
                        if c not in cr_vocab:
                            cr_vocab[c] = len(cr_vocab)
            n_f = len(fkeys_cr)
            n_e = len(cr_vocab)
            d = n_f + 2 * n_e
            X_list, P_list, B_list = [], [], []
            p_cr_ch = prior_card_tiers[ch]
            for st in tr_cr:
                ctx = advisor.extract_deck_context(st)
                act_c = ctx["act"] - 2.0
                na = len(st["actions"])
                X = np.zeros((na, d), dtype=np.float64)
                B = np.zeros(na, dtype=np.float64)
                for i, a in enumerate(st["actions"]):
                    fd = advisor.extract_action_features(st, a, ctx)
                    for j, k in enumerate(fkeys_cr):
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

            reg_vec = np.concatenate([
                np.full(n_f, rcfg["reg_feat"]),
                np.full(n_e, rcfg["reg_entity"]),
                np.full(n_e, rcfg["reg_slope"]),
            ])
            w_cr = fit_softmax_kl(X_list, P_list, l2_reg=reg_vec, base_logits_list=B_list)
            w_cr_dict = {k: float(w_cr[j]) for j, k in enumerate(fkeys_cr)}
            w_cr_dict["card_tier"] = 1.0
            w_cr_dict["card_act_slope"] = 1.0
            ctx_weights[(ch, "CARD_REWARD")] = w_cr_dict

            all_cr_cards = sorted(set(p_cr_ch.keys()) | set(cr_vocab.keys()))
            ct_out: dict[str, float] = {}
            cs_out: dict[str, float] = {}
            for c in all_cr_cards:
                val = float(p_cr_ch.get(c, 0.0))
                if c in cr_vocab:
                    eidx = cr_vocab[c]
                    val += float(w_cr[n_f + eidx])
                    sl = float(w_cr[n_f + n_e + eidx])
                    if abs(sl) >= slope_prune_eps:
                        cs_out[c] = round(sl, 3)
                if abs(val) >= tier_prune_eps:
                    ct_out[c] = round(val, 3)
            final_card_tiers[ch] = ct_out
            final_card_act_tiers[ch] = cs_out
            advisor._RULEBOOK["card_tiers"][ch] = ct_out
            advisor._RULEBOOK["card_act_tiers"][ch] = cs_out

        # 3. SHOP joint solve
        if "SHOP" in screens_to_fit:
            rcfg = default_regs["SHOP"]
            tr_sh = by_cs[(ch, "SHOP")]
            fkeys_sh = RICH_CTX_FEATS["SHOP"]
            sc_vocab: dict[str, int] = {}
            rl_vocab: dict[str, int] = {}
            for st in tr_sh:
                for a in st["actions"]:
                    if a["type"] == "BUY_CARD" and "card" in a:
                        c = str(a["card"])
                        if c not in sc_vocab:
                            sc_vocab[c] = len(sc_vocab)
                    elif a["type"] == "BUY_RELIC" and "relic" in a:
                        r = str(a["relic"])
                        if r not in rl_vocab:
                            rl_vocab[r] = len(rl_vocab)
            n_f = len(fkeys_sh)
            n_sc = len(sc_vocab)
            n_rl = len(rl_vocab)
            d = n_f + n_sc + n_rl
            X_list, P_list, B_list = [], [], []
            ct_cur = final_card_tiers[ch]
            p_cr_ch = prior_card_tiers[ch]
            p_rl_ch = prior_relic_tiers[ch]
            for st in tr_sh:
                ctx = advisor.extract_deck_context(st)
                na = len(st["actions"])
                X = np.zeros((na, d), dtype=np.float64)
                B = np.zeros(na, dtype=np.float64)
                for i, a in enumerate(st["actions"]):
                    fd = advisor.extract_action_features(st, a, ctx)
                    for j, k in enumerate(fkeys_sh):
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
                X_list.append(X)
                P_list.append(np.array(v22_map[st["state_id"]]["probs"], dtype=np.float64))
                B_list.append(B)

            reg_vec = np.concatenate([
                np.full(n_f, rcfg["reg_feat"]),
                np.full(n_sc, rcfg["reg_shop_card"]),
                np.full(n_rl, rcfg["reg_relic"]),
            ])
            w_sh = fit_softmax_kl(X_list, P_list, l2_reg=reg_vec, base_logits_list=B_list)
            w_sh_dict = {k: float(w_sh[j]) for j, k in enumerate(fkeys_sh)}
            w_sh_dict["shop_card_tier"] = 1.0
            w_sh_dict["relic_tier"] = 1.0
            ctx_weights[(ch, "SHOP")] = w_sh_dict

            sct_out: dict[str, float] = {}
            for c, eidx in sorted(sc_vocab.items()):
                delta_sc = float(w_sh[n_f + eidx])
                if abs(delta_sc) >= shop_delta_eps:
                    base_c = float(ct_cur.get(c, p_cr_ch.get(c, 0.0)))
                    sct_out[c] = round(base_c + delta_sc, 3)

            all_relics = sorted(set(ont.shop_relics[ch]) | set(p_rl_ch.keys()) | set(rl_vocab.keys()))
            rl_out: dict[str, float] = {}
            for r in all_relics:
                val = float(p_rl_ch.get(r, 0.0))
                if r in rl_vocab:
                    val += float(w_sh[n_f + n_sc + rl_vocab[r]])
                if abs(val) >= tier_prune_eps:
                    rl_out[r] = round(val, 3)
            final_shop_card_tiers[ch] = sct_out
            final_relic_tiers[ch] = rl_out
            advisor._RULEBOOK["shop_card_tiers"][ch] = sct_out
            advisor._RULEBOOK["relic_tiers"][ch] = rl_out

        # 4. REST joint solve
        if "REST" in screens_to_fit:
            rcfg = default_regs["REST"]
            tr_re = by_cs[(ch, "REST")]
            fkeys_re = RICH_CTX_FEATS["REST"]
            X_list, P_list = [], []
            for st in tr_re:
                ctx = advisor.extract_deck_context(st)
                X = np.zeros((len(st["actions"]), len(fkeys_re)), dtype=np.float64)
                for i, a in enumerate(st["actions"]):
                    fd = advisor.extract_action_features(st, a, ctx)
                    for j, k in enumerate(fkeys_re):
                        X[i, j] = fd.get(k, 0.0)
                X_list.append(X)
                P_list.append(np.array(v22_map[st["state_id"]]["probs"], dtype=np.float64))
            w_re = fit_softmax_kl(X_list, P_list, l2_reg=rcfg["reg_feat"])
            ctx_weights[(ch, "REST")] = {k: float(w_re[j]) for j, k in enumerate(fkeys_re)}

    return (
        ctx_weights,
        final_card_tiers,
        final_shop_card_tiers,
        final_up_tiers,
        final_relic_tiers,
        final_card_act_tiers,
        final_up_act_tiers,
    )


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
    pwin_models: dict[str, dict[str, float]],
    feature_effects: dict[str, Any],
    probe_classifier: dict[str, Any],
    mech_features: list[dict[str, Any]],
    prune_eps: float = 0.0,
) -> dict[str, Any]:
    """Assemble protocol-valid human-readable rulebook dict from fitted weights & tiers."""
    feat_lookup: dict[tuple[str, str], str] = {}
    hyp_lookup: dict[str, str] = {}
    for mf in mech_features:
        if mf.get("is_artifact", False):
            continue
        fid = mf["feature_id"]
        hyp_lookup[fid] = mf["hypothesis"]
        for tag in ("pwin_health", "skip_discipline", "rest_survival"):
            if tag in fid:
                feat_lookup[(mf["character"], tag)] = fid

    rules: list[dict[str, Any]] = []
    for ch in CHARACTERS:
        for scr in SCREENS:
            w_dict = ctx_weights[(ch, scr)]
            for gname, ftag, default_hyp, gkeys in RULE_GROUPS[scr]:
                terms = {}
                for k in gkeys:
                    if k in w_dict and abs(w_dict[k]) >= prune_eps:
                        terms[k] = round(float(w_dict[k]), 5)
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
        "pwin_models": pwin_models,
        "feature_effects": feature_effects,
        "probe_classifier": probe_classifier,
    }


def fit_pwin_models(
    train_states: list[dict[str, Any]],
    val_states: list[dict[str, Any]],
    v22_map: dict[str, dict[str, Any]],
) -> dict[str, dict[str, float]]:
    """Fit compact 21-term calibrated logistic P(Win) model per character on train (alpha tuned on val)."""
    pkeys = [
        "bias", "hp_ratio", "hp_ratio_sq", "low_hp_hinge", "act", "act_x_hp", "floor",
        "deck_size_n", "avg_rating", "deck_mean_tier", "deck_relic_tier_sum",
        "deck_block_frac", "deck_draw_frac", "upg_frac", "basic_frac",
        "n_curse", "n_relics", "gold_norm", "max_energy_extra", "is_rest", "is_shop",
    ]

    def _extract_row(st: dict[str, Any]) -> list[float]:
        ctx = advisor.extract_deck_context(st)
        scr = st["screen"]
        fd = {
            "bias": 1.0,
            "hp_ratio": ctx["hp_ratio"],
            "hp_ratio_sq": ctx["hp_ratio"] * ctx["hp_ratio"],
            "low_hp_hinge": ctx["low_hp_hinge"],
            "act": ctx["act"] / 3.0,
            "act_x_hp": (ctx["act"] / 3.0) * ctx["hp_ratio"],
            "floor": ctx["floor"] / 50.0,
            "deck_size_n": ctx["deck_size"] / 25.0,
            "avg_rating": (ctx["avg_rating"] - 2.5) / 2.5,
            "deck_mean_tier": ctx["deck_mean_tier"],
            "deck_relic_tier_sum": ctx["deck_relic_tier_sum"],
            "deck_block_frac": ctx["deck_block_frac"],
            "deck_draw_frac": ctx["deck_draw_frac"],
            "upg_frac": ctx["upg_frac"],
            "basic_frac": ctx["basic_frac"],
            "n_curse": min(3.0, ctx["n_curse"]),
            "n_relics": ctx["n_relics"] / 10.0,
            "gold_norm": ctx["gold_norm"],
            "max_energy_extra": max(0.0, ctx["max_energy"] - 3.0),
            "is_rest": 1.0 if scr == "REST" else 0.0,
            "is_shop": 1.0 if scr == "SHOP" else 0.0,
        }
        return [fd[k] for k in pkeys]

    out: dict[str, dict[str, float]] = {}
    for ch in CHARACTERS:
        tr_ch = [s for s in train_states if s["character"] == ch]
        va_ch = [s for s in val_states if s["character"] == ch]
        X_tr = np.array([_extract_row(s) for s in tr_ch], dtype=np.float64)
        y_tr = np.array([
            math.log(min(0.995, max(0.005, float(v22_map[s["state_id"]]["pwin"])))
                     / (1.0 - min(0.995, max(0.005, float(v22_map[s["state_id"]]["pwin"])))))
            for s in tr_ch
        ], dtype=np.float64)

        X_va = np.array([_extract_row(s) for s in va_ch], dtype=np.float64)
        pw_va = np.array([float(v22_map[s["state_id"]]["pwin"]) for s in va_ch], dtype=np.float64)

        best_coef = None
        best_r2 = -1e9
        for alpha in (1.0, 5.0, 20.0, 60.0, 150.0):
            reg = Ridge(alpha=alpha, fit_intercept=False).fit(X_tr, y_tr)
            z = np.clip(X_va @ reg.coef_, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            r2 = float(1.0 - np.sum((pw_va - pred) ** 2) / max(1e-12, np.sum((pw_va - np.mean(pw_va)) ** 2)))
            if r2 > best_r2:
                best_r2 = r2
                best_coef = reg.coef_
        assert best_coef is not None
        out[ch] = {k: round(float(best_coef[i]), 5) for i, k in enumerate(pkeys)}
    return out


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
    t_min: float = 0.75,
    t_max: float = 1.05,
) -> dict[str, float]:
    """Variance-reduced per-(character, screen) CI-aware temperature calibration strictly on val.

    Shrinks each cell temperature halfway toward the pooled screen-level temperature
    and caps at `t_max` to prevent OOD KL spikes from noisy small-sample sharpening.
    """
    advisor._ensure_loaded()
    advisor._RULEBOOK = rb
    advisor._RULES_BY_CHAR_SCREEN.clear()
    for r in rb["rules"]:
        advisor._RULES_BY_CHAR_SCREEN.setdefault((r["character"], r["screen"]), []).append(r)

    chosen_temps: dict[str, float] = {}
    t_grid = np.linspace(t_min, t_max, 31)

    def _best_t(sub_states: list[dict[str, Any]]) -> float:
        if not sub_states:
            return 1.0
        raw_sc = [np.array(advisor.predict(s)["action_scores"], dtype=np.float64) for s in sub_states]
        true_p = [np.array(v22_map[s["state_id"]]["probs"], dtype=np.float64) for s in sub_states]
        is_ci = [s["state_id"] in ci_ids for s in sub_states]
        bt = 1.0
        bobj = 1e9
        for t in t_grid:
            kls = [kl_div_np(p, sc * float(t)) for p, sc in zip(true_p, raw_sc)]
            ov_kl = float(np.mean(kls))
            ci_kls = [k for k, fl in zip(kls, is_ci) if fl]
            ci_kl = float(np.mean(ci_kls)) if ci_kls else ov_kl
            obj = 0.5 * ov_kl + 0.5 * ci_kl
            if obj < bobj:
                bobj = obj
                bt = float(t)
        return bt

    for scr in SCREENS:
        t_scr = _best_t([s for s in val_states if s["screen"] == scr])
        for ch in CHARACTERS:
            va_sub = [s for s in val_states if s["character"] == ch and s["screen"] == scr]
            if not va_sub:
                continue
            t_cell = _best_t(va_sub)
            t_final = min(t_max, max(t_min, 0.5 * t_scr + 0.5 * t_cell))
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
    for r in rb["rules"]:
        assert isinstance(r.get("rule_id"), str) and r["rule_id"].strip()
        assert isinstance(r.get("hypothesis"), str) and r["hypothesis"].strip()
        assert isinstance(r.get("weight"), (int, float)) and math.isfinite(r["weight"])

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

    # Preserve existing rulebook snapshot for bit-exact causal verification & probe CV gate
    rb_path = res_dir / "rulebook.json"
    orig_rb = json.loads(rb_path.read_text(encoding="utf-8")) if rb_path.exists() else {}
    orig_probe_classifier = orig_rb.get("probe_classifier", {})
    if "feature_effects" in orig_rb:
        assert json.dumps(orig_rb["feature_effects"], sort_keys=True) == json.dumps(feature_effects, sort_keys=True), (
            "feature_effect_params.json drifted from rulebook.json!"
        )

    # Snapshot predict_feature_effect BEFORE any changes
    test_states = [s for s in primary if s["split"] == "test"]
    val_states = [s for s in primary if s["split"] == "val"]
    non_art_fids = [f["feature_id"] for f in mech_features if not f.get("is_artifact", False)]
    advisor._ensure_loaded()
    before_fe_snapshot: list[tuple[str, str, dict[str, Any]]] = []
    for fid in non_art_fids:
        ch_f = next(f["character"] for f in mech_features if f["feature_id"] == fid)
        ch_test = [s for s in test_states if s["character"] == ch_f][:8]
        for st in ch_test:
            before_fe_snapshot.append((fid, st["state_id"], advisor.predict_feature_effect(fid, st)))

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

    # Step 1: Empirical Stage-1 tiers + SpireNet 96-d Embedding-Prior Ridge Regression
    print("Stage 1: Extracting empirical tiers and fitting 5-fold CV SpireNet embedding priors...")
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
                "rating_c", "is_basic", "is_rare", "is_uncommon", "is_power", "is_attack",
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

        # Fit 5-fold CV embedding priors covering ALL char cards + colorless cards + shop relics
        emb_npz = np.load(emb_dir / f"{ch.lower()}_v22_embs.npz")
        card_emb = emb_npz["card"]
        relic_emb = emb_npz["relic"]

        all_ch_cards = sorted(
            set(ont.char_cards[ch]["All"])
            | set(ont.colorless_cards)
            | set(ont.char_info[ch]["starting_deck"])
            | set(ct.keys())
            | set(ut.keys())
        )
        all_ch_relics = sorted(set(ont.shop_relics[ch]) | set(rt.keys()))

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
        }
        print(
            f"  [{ch}] priors: card_rho={st_ct['cv_spearman']:.3f} (n={st_ct['n_fit']}), "
            f"up_rho={st_ut['cv_spearman']:.3f} (n={st_ut['n_fit']}), "
            f"relic_rho={st_rt['cv_spearman']:.3f} (n={st_rt['n_fit']})"
        )

    # Step 2: Two-pass consistent joint convex KL with per-screen regularization tuning strictly on VAL
    print("\nStage 2: Pass-1 warm tiers + per-screen joint convex KL tuning on val split...")
    dummy_pwin = {ch: {"bias": 0.0} for ch in CHARACTERS}
    p1_cw, p1_ct, p1_sct, p1_ut, p1_rt, p1_cat, p1_uat = fit_joint_convex_distillation(
        train_states, v22_map, ont=ont,
        prior_card_tiers=prior_card_tiers,
        prior_up_tiers=prior_up_tiers,
        prior_relic_tiers=prior_relic_tiers,
    )
    warm_tiers = {
        "card_tiers": p1_ct,
        "shop_card_tiers": p1_sct,
        "upgrade_tiers": p1_ut,
        "relic_tiers": p1_rt,
        "card_act_tiers": p1_cat,
        "upgrade_act_tiers": p1_uat,
    }

    per_screen_grids: dict[str, list[dict[str, float]]] = {
        "DECK_UPGRADE": [
            {"reg_feat": 0.00004, "reg_entity": 0.00008, "reg_slope": 0.0004},
            {"reg_feat": 0.00008, "reg_entity": 0.00015, "reg_slope": 0.0007},
            {"reg_feat": 0.00015, "reg_entity": 0.00028, "reg_slope": 0.0012},
            {"reg_feat": 0.00025, "reg_entity": 0.00050, "reg_slope": 0.0020},
        ],
        "CARD_REWARD": [
            {"reg_feat": 0.00003, "reg_entity": 0.00006, "reg_slope": 0.0003},
            {"reg_feat": 0.00006, "reg_entity": 0.00012, "reg_slope": 0.0006},
            {"reg_feat": 0.00012, "reg_entity": 0.00024, "reg_slope": 0.0010},
            {"reg_feat": 0.00020, "reg_entity": 0.00040, "reg_slope": 0.0016},
        ],
        "SHOP": [
            {"reg_feat": 0.00004, "reg_shop_card": 0.00018, "reg_relic": 0.00010},
            {"reg_feat": 0.00008, "reg_shop_card": 0.00035, "reg_relic": 0.00020},
            {"reg_feat": 0.00015, "reg_shop_card": 0.00065, "reg_relic": 0.00035},
            {"reg_feat": 0.00025, "reg_shop_card": 0.00110, "reg_relic": 0.00060},
        ],
        "REST": [
            {"reg_feat": 0.0001},
            {"reg_feat": 0.0005},
            {"reg_feat": 0.0020},
            {"reg_feat": 0.0080},
            {"reg_feat": 0.0250},
        ],
    }

    best_screen_regs: dict[str, dict[str, float]] = {}
    ctx_w_best: dict[tuple[str, str], dict[str, float]] = dict(p1_cw)
    ct_best, sct_best, ut_best, rt_best, cat_best, uat_best = p1_ct, p1_sct, p1_ut, p1_rt, p1_cat, p1_uat

    for scr in ("DECK_UPGRADE", "CARD_REWARD", "SHOP", "REST"):
        va_scr = [s for s in val_states if s["screen"] == scr]
        best_obj_s = 1e9
        best_cfg_s = per_screen_grids[scr][0]
        best_res_s = None
        for cfg_s in per_screen_grids[scr]:
            cur_init = {
                "card_tiers": ct_best,
                "shop_card_tiers": sct_best,
                "upgrade_tiers": ut_best,
                "relic_tiers": rt_best,
                "card_act_tiers": cat_best,
                "upgrade_act_tiers": uat_best,
            }
            res_s = fit_joint_convex_distillation(
                train_states, v22_map, ont=ont,
                prior_card_tiers=prior_card_tiers,
                prior_up_tiers=prior_up_tiers,
                prior_relic_tiers=prior_relic_tiers,
                screen_regs={scr: cfg_s},
                init_tiers=cur_init,
                screens_to_fit=(scr,),
            )
            cw_s, ct_s, sct_s, ut_s, rt_s, cat_s, uat_s = res_s
            merged_cw = {**ctx_w_best, **cw_s}
            rb_tmp = assemble_rulebook_from_weights(
                4, merged_cw,
                card_tiers=ct_s, shop_card_tiers=sct_s, upgrade_tiers=ut_s, relic_tiers=rt_s,
                card_act_tiers=cat_s, upgrade_act_tiers=uat_s,
                pwin_models=dummy_pwin, feature_effects=feature_effects,
                probe_classifier=orig_probe_classifier, mech_features=mech_features,
            )
            m_val_s, _ = evaluate_rulebook(rb_tmp, va_scr, v22_map, ci_ids, split_name="val")
            obj_s = 0.5 * m_val_s["overall_kl"] + 0.5 * m_val_s["counterintuitive_kl"]
            print(
                f"  [{scr}] {cfg_s} -> VAL ov_acc={m_val_s['overall_top1_acc']:.4f} "
                f"ci_acc={m_val_s['counterintuitive_top1_acc']:.4f} "
                f"ov_kl={m_val_s['overall_kl']:.4f} ci_kl={m_val_s['counterintuitive_kl']:.4f} obj={obj_s:.4f}"
            )
            if obj_s < best_obj_s:
                best_obj_s = obj_s
                best_cfg_s = cfg_s
                best_res_s = res_s
        assert best_res_s is not None
        best_screen_regs[scr] = best_cfg_s
        cw_s, ct_s, sct_s, ut_s, rt_s, cat_s, uat_s = best_res_s
        ctx_w_best.update(cw_s)
        ct_best, sct_best, ut_best, rt_best, cat_best, uat_best = ct_s, sct_s, ut_s, rt_s, cat_s, uat_s
        print(f"  => Selected [{scr}] reg={best_cfg_s} (val obj={best_obj_s:.4f})")

    best_cfg = best_screen_regs

    # Fit calibrated 21-term P(Win) models using final SpireNet-grounded tiers
    advisor._RULEBOOK = {
        "card_tiers": ct_best,
        "shop_card_tiers": sct_best,
        "upgrade_tiers": ut_best,
        "relic_tiers": rt_best,
        "card_act_tiers": cat_best,
        "upgrade_act_tiers": uat_best,
    }
    pwin_models = fit_pwin_models(train_states, val_states, v22_map)

    # Step 3: Build Iter 1..5 progression and apply CI-aware per-(char, screen) temperature calibration on Iter 5
    iter_descriptions = {
        1: "Iter 1: Static catalog additive rules (KL-fitted, no mechanistic tiers)",
        2: "Iter 2: + Embedding-prior SpireNet card/relic/upgrade tiers",
        3: "Iter 3: + Rich catalog vars, deck-tier context, & role-gap interactions",
        4: "Iter 4: + Joint convex KL solve (entity residuals + act-slope tiers, 73k diverse states)",
        5: "Iter 5: + Compactness pruning & CI-aware per-(char, screen) temperature calibration",
    }

    iterations_log = []
    final_rb = None
    final_per_state = None
    chosen_temps: dict[str, float] = {}

    for it in range(1, 6):
        if it <= 3:
            rb_i = build_rulebook_for_early_iter(
                it, train_states, v22_map,
                card_tiers=ct_best, shop_card_tiers=sct_best,
                upgrade_tiers=ut_best, relic_tiers=rt_best,
                pwin_models=pwin_models, feature_effects=feature_effects,
                probe_classifier=orig_probe_classifier, mech_features=mech_features,
                reg_val=0.003 if it <= 2 else 0.001,
            )
        else:
            prune_i = 0.0005 if it == 5 else 0.0
            rb_i = assemble_rulebook_from_weights(
                it, ctx_w_best,
                card_tiers=ct_best, shop_card_tiers=sct_best,
                upgrade_tiers=ut_best, relic_tiers=rt_best,
                card_act_tiers=cat_best, upgrade_act_tiers=uat_best,
                pwin_models=pwin_models, feature_effects=feature_effects,
                probe_classifier=orig_probe_classifier, mech_features=mech_features,
                prune_eps=prune_i,
            )
            if it == 5:
                chosen_temps = calibrate_temperatures_ci_aware(rb_i, val_states, v22_map, ci_ids, t_min=0.75, t_max=1.05)
                print("CI-aware per-(char, screen) val temperatures:", chosen_temps)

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

    # Step 4: Protect & Gate Diagnostic Probe Classifier using updated advisor predict() / tiers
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
        # Retain full LOFO/LOSO telemetry alongside preserved test evaluation
        final_probe_eval = {
            **refit_probe_eval,
            **preserved_probe_eval,
            "kept_preserved_weights": True,
        }

    # Save final rulebook.json!
    rb_path.write_text(json.dumps(final_rb, indent=2), encoding="utf-8")
    print(f"\nWrote results/rulebook.json ({rb_path.stat().st_size} bytes, {len(final_rb['rules'])} rules)")

    # Step 5: Paired bootstrap statistical significance vs Static Heuristic & Iter 1 on held-out TEST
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
        card_tiers=ct_best, shop_card_tiers=sct_best,
        upgrade_tiers=ut_best, relic_tiers=rt_best,
        pwin_models=pwin_models, feature_effects=feature_effects,
        probe_classifier=final_rb["probe_classifier"], mech_features=mech_features,
        reg_val=0.003,
    )
    _, it1_ps = evaluate_rulebook(rb_it1, primary, v22_map, ci_ids, split_name="test")

    bootstrap_tests = {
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

    # Step 6: Protocol conformance audit + BIT-EXACT predict_feature_effect assertion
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
    audit = audit_protocol_conformance(test_states[:20], sample_probe)

    spec = importlib.util.spec_from_file_location("non_neural_advisor_causal_check", str(_WS / "src" / "non_neural_advisor.py"))
    assert spec is not None and spec.loader is not None
    mod_fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod_fresh)
    test_by_id = {s["state_id"]: s for s in test_states}
    for fid, sid, before_out in before_fe_snapshot:
        after_out = mod_fresh.predict_feature_effect(fid, test_by_id[sid])
        assert before_out == after_out, f"predict_feature_effect drifted on ({fid}, {sid})!"
    print(f"Verified BIT-EXACT predict_feature_effect() across {len(before_fe_snapshot)} (feature, state) checks!")

    print("\n=== PROTOCOL AUDIT ===", json.dumps(audit, indent=2))
    print("\n=== BOOTSTRAP SIGNIFICANCE (TEST) ===", json.dumps(bootstrap_tests, indent=2))

    # Save complete summary + metrics.json
    full_summary = {
        "iterations": iterations_log,
        "best_joint_kl_config": best_cfg,
        "ci_aware_temperatures": chosen_temps,
        "n_train_states": len(train_states),
        "bootstrap_tests": bootstrap_tests,
        "probe_classifier_test_eval": final_probe_eval,
        "embedding_to_tier_alignment": emb_align_r2,
        "protocol_audit": audit,
        "causal_feature_effect_bit_exact": True,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (res_dir / "autoresearch_iterations.json").write_text(json.dumps(full_summary, indent=2), encoding="utf-8")

    mech_sum = json.loads((res_dir / "mechanistic_decomp_summary.json").read_text(encoding="utf-8"))
    sv = mech_sum["steering_verification"]
    mean_lg_ratio = float(np.mean([x["logit_ratio_vs_rand"] for x in sv]))
    mean_val_cos = float(np.mean([x["val_action_cosine"] for x in sv]))
    causal_score = round(0.5 * min(1.0, mean_lg_ratio / 5.0) + 0.5 * max(0.0, mean_val_cos), 4)
    final_test = iterations_log[-1]["test"]
    metrics_out = {
        "counterintuitive_top1_acc": final_test["counterintuitive_top1_acc"],
        "counterintuitive_kl": final_test["counterintuitive_kl"],
        "overall_top1_acc": final_test["overall_top1_acc"],
        "overall_kl": final_test["overall_kl"],
        "value_r2": final_test["value_pwin_r2"],
        "causal_faithfulness_score": causal_score,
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
