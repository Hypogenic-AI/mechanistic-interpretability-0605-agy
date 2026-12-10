"""5-Iteration AutoResearch Distillation of SpireNet v2.2 into a Standalone
Zero-PyTorch Non-Neural Strategic Advisor (`src/non_neural_advisor.py` + `results/rulebook.json`).

Executes 5 progressive AutoResearch iterations strictly on `train` (tuning on `val`),
evaluates every iteration on the held-out `test` split (overall & Counter-Intuitive Subset)
with paired bootstrap 95% CIs and two-sided p-values (B=2000), fits and validates the
diagnostic probe classifier (`classify_diagnostic_probe`), exports `results/rulebook.json`,
and runs a full protocol compliance audit against `scoring/interface.md`.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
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
) -> np.ndarray:
    """Convex L2-regularized multinomial KL minimization via L-BFGS-B.

    Minimizes mean_i KL(P_i || softmax(X_i @ w)) + 0.5 * sum(l2_reg * w^2).
    """
    d = X_list[0].shape[1]
    n = len(X_list)
    reg_vec = np.full(d, float(l2_reg), dtype=np.float64) if np.isscalar(l2_reg) else np.asarray(l2_reg, dtype=np.float64)

    # Concatenate for fast vectorized evaluation using split indices
    lens = [x.shape[0] for x in X_list]
    X_cat = np.concatenate(X_list, axis=0)  # (M, d)
    P_cat = np.concatenate(P_list, axis=0)  # (M,)
    offsets = np.cumsum([0] + lens)

    def _loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        logits = X_cat @ w
        loss = 0.0
        diff = np.empty_like(logits)
        for i in range(n):
            a, b = offsets[i], offsets[i + 1]
            lg = logits[a:b]
            m = np.max(lg)
            ex = np.exp(lg - m)
            Z = np.sum(ex)
            q = ex / Z
            p = P_cat[a:b]
            # Cross-entropy term (KL up to constant -H(p))
            loss += float(-np.sum(p * (lg - m - math.log(Z))))
            diff[a:b] = q - p
        inv_n = 1.0 / max(1, n)
        loss = loss * inv_n + 0.5 * float(np.sum(reg_vec * (w * w)))
        grad = (X_cat.T @ diff) * inv_n + reg_vec * w
        return loss, grad

    w0 = np.zeros(d, dtype=np.float64)
    res = minimize(_loss_and_grad, w0, jac=True, method="L-BFGS-B", options={"maxiter": 400, "ftol": 1e-10})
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
    reg_feat: float = 0.01,
    reg_entity: float = 0.04,
) -> tuple[dict[str, float], dict[str, float]]:
    """Jointly fit compact symbolic context weights + regularized per-entity (card/relic) tiers via KL minimization."""
    # Pre-extract contexts & action features
    tr = [s for s in states if s["split"] == "train" and s["character"] == ch and s["screen"] == screen]
    entity_vocab: dict[str, int] = {}
    for st in tr:
        for a in st["actions"]:
            if (action_type_filter is None or a["type"] == action_type_filter) and entity_key in a:
                nm = str(a[entity_key])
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
    ent_w = {inv_vocab[i]: round(float(w[n_f + i]), 4) for i in range(n_e) if abs(float(w[n_f + i])) >= 0.04}
    return feat_w, ent_w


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

ITER3_FEATS = {
    "CARD_REWARD": [
        "is_pick", "card_tier", "card_tier_act", "rating_c", "upgraded", "is_rare", "is_uncommon",
        "is_attack", "is_skill", "is_power", "is_0cost", "high_cost", "high_cost_3e",
        "gains_block", "gains_block_lowhp", "is_aoe", "has_draw", "has_energy",
        "dup_cnt", "dup_power", "atk_sat", "pwr_act", "syn_overlap", "pick_bloat",
        "is_skip", "skip_act", "skip_floor", "skip_deck_size", "skip_bloat",
        "skip_avg_rating", "skip_upg_frac", "skip_basic_frac",
    ],
    "SHOP": [
        "is_buy_card", "card_tier", "shop_card_tier", "rating_c", "upgraded", "is_rare", "is_uncommon",
        "is_power", "is_0cost", "has_draw", "dup_cnt", "syn_overlap", "price_norm", "price_frac",
        "rem_gold", "buy_card_act", "buy_card_bloat",
        "is_buy_relic", "relic_tier", "relic_rare", "relic_uncommon", "relic_price_norm",
        "relic_price_frac", "relic_rem_gold", "relic_act", "relic_n_owned",
        "is_remove", "rem_price_norm", "rem_price_frac", "rem_n_basic", "rem_n_curse",
        "rem_deck_size", "rem_act", "rem_gold_after",
        "is_leave", "leave_gold", "leave_act", "leave_floor", "leave_bloat", "leave_hp",
    ],
    "REST": [
        "is_heal", "heal_hp_ratio", "heal_hp_sq", "heal_low_hinge", "heal_vlow_hinge",
        "heal_high_hinge", "heal_act", "heal_boss_prox", "heal_relic", "heal_best_unupg", "heal_n_unupg",
        "is_smith", "smith_hp_ratio", "smith_best_unupg", "smith_n_unupg", "smith_act", "smith_relic",
    ],
    "DECK_UPGRADE": [
        "up_tier", "card_tier", "rating_c", "is_basic", "is_rare", "is_uncommon",
        "is_power", "is_attack", "cost_red", "dmg_delta", "blk_delta", "drw_delta",
        "removes_exhaust", "gains_innate", "gains_retain", "is_aoe", "syn_overlap", "up_act",
    ],
}

# Semantic rule-group decomposition so each (character, screen) produces 3-4 crisp, named human-readable rules
# Total rules across 6 characters x 4 screens = ~84 rules (comfortably <= 120!)
RULE_GROUPS: dict[str, list[tuple[str, str, str, list[str]]]] = {
    "CARD_REWARD": [
        (
            "card_tier_and_role",
            "skip_discipline",
            "Mechanistic card valuation & role priority: favors SpireNet high-tier cards, upgraded offers, 0-cost draw/energy engines, and penalizes unplayable cost curves or attack saturation.",
            ["is_pick", "card_tier", "card_tier_act", "rating_c", "upgraded", "is_rare", "is_uncommon", "is_attack", "is_skill", "is_power", "is_0cost", "high_cost", "high_cost_3e", "has_draw", "has_energy", "is_aoe"],
        ),
        (
            "synergy_and_survival",
            "pwin_health",
            "Deck synergy, duplicate decay, and HP-conditioned defense: boosts cards matching active deck mechanics and block cards when HP is low, while decaying duplicate powers and bloated attacks.",
            ["gains_block", "gains_block_lowhp", "dup_cnt", "dup_power", "atk_sat", "pwr_act", "syn_overlap", "pick_bloat"],
        ),
        (
            "skip_discipline",
            "skip_discipline",
            "Act- and deck-size-conditioned SKIP discipline: increasingly skips marginal card offers in Acts 2-3 as deck size, average card rating, and upgrade fraction rise.",
            ["is_skip", "skip_act", "skip_floor", "skip_deck_size", "skip_bloat", "skip_avg_rating", "skip_upg_frac", "skip_basic_frac"],
        ),
    ],
    "SHOP": [
        (
            "shop_card_purchase",
            "skip_discipline",
            "Shop card acquisition efficiency: buys high-tier synergy cards only when card utility exceeds gold-fraction opportunity cost and deck bloat penalty.",
            ["is_buy_card", "card_tier", "shop_card_tier", "rating_c", "upgraded", "is_rare", "is_uncommon", "is_power", "is_0cost", "has_draw", "dup_cnt", "syn_overlap", "price_norm", "price_frac", "rem_gold", "buy_card_act", "buy_card_bloat"],
        ),
        (
            "shop_relic_and_removal",
            "pwin_health",
            "Shop relic & card-removal prioritization: prioritizes top-tier relics and basic Strike/Defend/Curse removals scaled by remaining acts, starter bloat, and removal price.",
            ["is_buy_relic", "relic_tier", "relic_rare", "relic_uncommon", "relic_price_norm", "relic_price_frac", "relic_rem_gold", "relic_act", "relic_n_owned", "is_remove", "rem_price_norm", "rem_price_frac", "rem_n_basic", "rem_n_curse", "rem_deck_size", "rem_act", "rem_gold_after"],
        ),
        (
            "shop_leave_economy",
            "skip_discipline",
            "Gold-preservation LEAVE_SHOP discipline: leaves shop to bank gold for future shops/events unless offered items clear the act-conditioned utility threshold.",
            ["is_leave", "leave_gold", "leave_act", "leave_floor", "leave_bloat", "leave_hp"],
        ),
    ],
    "REST": [
        (
            "campfire_heal_frontier",
            "rest_survival",
            "Nonlinear campfire HEAL survival frontier: shifts sharply toward HEAL below character-specific HP hinges and approaching Act bosses, modulated by healing relics.",
            ["is_heal", "heal_hp_ratio", "heal_hp_sq", "heal_low_hinge", "heal_vlow_hinge", "heal_high_hinge", "heal_act", "heal_boss_prox", "heal_relic", "heal_best_unupg", "heal_n_unupg"],
        ),
        (
            "campfire_smith_scaling",
            "rest_survival",
            "Campfire SMITH scaling incentive: favors upgrading when high-impact unupgraded cards exist in the deck and HP comfortably clears the survival frontier.",
            ["is_smith", "smith_hp_ratio", "smith_best_unupg", "smith_n_unupg", "smith_act", "smith_relic"],
        ),
    ],
    "DECK_UPGRADE": [
        (
            "upgrade_catalog_delta",
            "pwin_health",
            "Marginal upgrade-delta priority: prioritizes cards with energy-cost reductions, large damage/block/draw deltas, or keyword improvements (removing Exhaust / gaining Innate or Retain) over basics.",
            ["up_tier", "card_tier", "rating_c", "is_basic", "is_rare", "is_uncommon", "is_power", "is_attack", "cost_red", "dmg_delta", "blk_delta", "drw_delta", "removes_exhaust", "gains_innate", "gains_retain", "is_aoe", "syn_overlap", "up_act"],
        ),
    ],
}


def fit_pwin_models(
    primary: list[dict[str, Any]], v22_map: dict[str, dict[str, Any]]
) -> dict[str, dict[str, float]]:
    """Fit compact 15-term calibrated logistic P(Win) model per character strictly on train."""
    pkeys = [
        "bias", "hp_ratio", "low_hp_hinge", "act", "floor", "deck_size_n",
        "avg_rating", "upg_frac", "basic_frac", "n_curse", "n_relics",
        "gold_norm", "max_energy_extra", "is_rest", "is_shop",
    ]
    out: dict[str, dict[str, float]] = {}
    for ch in CHARACTERS:
        Xs, ys = [], []
        for st in primary:
            if st["split"] != "train" or st["character"] != ch:
                continue
            ctx = advisor.extract_deck_context(st)
            scr = st["screen"]
            fd = {
                "bias": 1.0,
                "hp_ratio": ctx["hp_ratio"],
                "low_hp_hinge": ctx["low_hp_hinge"],
                "act": ctx["act"] / 3.0,
                "floor": ctx["floor"] / 50.0,
                "deck_size_n": ctx["deck_size"] / 25.0,
                "avg_rating": (ctx["avg_rating"] - 2.5) / 2.5,
                "upg_frac": ctx["upg_frac"],
                "basic_frac": ctx["basic_frac"],
                "n_curse": min(3.0, ctx["n_curse"]),
                "n_relics": ctx["n_relics"] / 10.0,
                "gold_norm": ctx["gold_norm"],
                "max_energy_extra": max(0.0, ctx["max_energy"] - 3.0),
                "is_rest": 1.0 if scr == "REST" else 0.0,
                "is_shop": 1.0 if scr == "SHOP" else 0.0,
            }
            Xs.append([fd[k] for k in pkeys])
            pw = min(0.995, max(0.005, float(v22_map[st["state_id"]]["pwin"])))
            ys.append(math.log(pw / (1.0 - pw)))
        reg = Ridge(alpha=10.0, fit_intercept=False).fit(np.array(Xs), np.array(ys))
        out[ch] = {k: round(float(reg.coef_[i]), 5) for i, k in enumerate(pkeys)}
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
    """Strictly label-free single-generation behavioral quality score Q(g)."""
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
    """Compute strictly label-free empirical developmental emergence from multi-gen checkpoints.

    Zero reference to `gt_label`: evaluates per-generation behavioral quality Q(g) via canonical
    action-aligned sensitivity, decisiveness, value calibration, and game-rule polarity across
    `v1.1 -> v2.0 -> v2.1 -> v2.2`, combining developmental gain `Q(v2.2) - Q(v1.1)`, final
    mastery `Q(v2.2)`, and monotonicity with checkpoint Ascension-10 win rate.
    """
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
    """Convex balanced L2 logistic regression with exact mechanistic sign bounds."""
    n, d = X.shape
    n_pos = max(1.0, float(np.sum(y == 1)))
    n_neg = max(1.0, float(np.sum(y == 0)))
    sw = np.where(y == 1, 0.5 * n / n_pos, 0.5 * n / n_neg)
    reg_mask = np.ones(d, dtype=np.float64)
    reg_mask[0] = 0.0  # Do not regularize bias

    def _obj(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = np.clip(X @ w, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        # Numerically stable log-loss: softplus(z) - y * z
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
    """Convex L2 ridge regression with exact mechanistic sign bounds."""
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

    # Tune L2 regularization on val split for balanced macro-F1 & emergence Spearman rho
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

    # Verify every single coefficient satisfies its mechanistic sign bound
    for i, (k, (lo, hi)) in enumerate(PROBE_ARTIFACT_FEATURES):
        assert lo - 1e-7 <= w_art[i] <= hi + 1e-7, f"Artifact sign violation for {k}: {w_art[i]} not in [{lo}, {hi}]"
    for i, (k, (lo, hi)) in enumerate(PROBE_EMERGENCE_FEATURES):
        assert lo - 1e-7 <= w_em[i] <= hi + 1e-7, f"Emergence sign violation for {k}: {w_em[i]} not in [{lo}, {hi}]"

    # Evaluate on held-out TEST split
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

    # Mandatory Generalization Gate 1: Leave-One-Family-Out (LOFO) CV across ALL probes
    lofo_y_true, lofo_p, lofo_em_true, lofo_em_pred = [], [], [], []
    lofo_by_fam: dict[str, float] = {}
    all_fams = sorted(set(r["family"] for r in rows))
    for held_fam in all_fams:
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

    # Mandatory Generalization Gate 2: Leave-One-Screen-Out (LOSO) CV across ALL 8 screens
    loso_y_true, loso_p, loso_em_true, loso_em_pred = [], [], [], []
    loso_by_scr: dict[str, float] = {}
    all_scrs = sorted(set(r["screen"] for r in rows))
    for held_scr in all_scrs:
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


def build_rulebook_for_iteration(
    iter_idx: int,
    primary: list[dict[str, Any]],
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
    reg_val: float = 0.008,
    prune_eps: float = 0.0,
) -> dict[str, Any]:
    """Fit rule weights for iteration `iter_idx` (1..5) and assemble a protocol-valid rulebook dict."""
    if iter_idx == 1:
        fmap = ITER1_FEATS
        use_tiers = False
    elif iter_idx == 2:
        fmap = ITER2_FEATS
        use_tiers = True
    else:
        fmap = ITER3_FEATS
        use_tiers = True

    # Temporarily inject tiers into advisor so extract_action_features sees them
    advisor._ensure_loaded()
    advisor._RULEBOOK = {
        "card_tiers": card_tiers if use_tiers else {},
        "shop_card_tiers": (shop_card_tiers if iter_idx >= 3 else card_tiers) if use_tiers else {},
        "upgrade_tiers": upgrade_tiers if use_tiers else {},
        "relic_tiers": relic_tiers if use_tiers else {},
    }

    # Index mechanistic features by (char, suffix)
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
            fkeys = fmap[scr]
            tr = [s for s in primary if s["split"] == "train" and s["character"] == ch and s["screen"] == scr]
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
            w_dict = {k: float(w[j]) for j, k in enumerate(fkeys)}

            # Split into clean human-readable named rules per RULE_GROUPS
            for gname, ftag, default_hyp, gkeys in RULE_GROUPS[scr]:
                terms = {}
                for k in gkeys:
                    if k in w_dict and abs(w_dict[k]) >= prune_eps:
                        terms[k] = round(w_dict[k], 5)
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

    # Prune tiny tier entries on Iter 5 for maximum compactness
    def _prune_tiers(tdict: dict[str, dict[str, float]], eps: float) -> dict[str, dict[str, float]]:
        return {ch: {k: round(v, 3) for k, v in d.items() if abs(v) >= eps} for ch, d in tdict.items()}

    tier_eps = 0.04 if iter_idx == 5 else 0.04
    rb = {
        "version": "1.0",
        "iteration": iter_idx,
        "rules": rules,
        "card_tiers": _prune_tiers(card_tiers, tier_eps) if use_tiers else {},
        "shop_card_tiers": _prune_tiers(shop_card_tiers, tier_eps) if (use_tiers and iter_idx >= 3) else {},
        "upgrade_tiers": _prune_tiers(upgrade_tiers, tier_eps) if use_tiers else {},
        "relic_tiers": _prune_tiers(relic_tiers, tier_eps) if use_tiers else {},
        "pwin_models": pwin_models,
        "feature_effects": feature_effects,
        "probe_classifier": probe_classifier,
    }
    return rb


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


def paired_bootstrap_ci(
    a_vals: np.ndarray, b_vals: np.ndarray, *, B: int = 2000, seed: int = 42
) -> dict[str, float]:
    """Paired bootstrap mean difference (a - b), 95% CI, and two-sided p-value."""
    rng = np.random.default_rng(seed)
    diff = a_vals - b_vals
    n = len(diff)
    idx = rng.integers(0, n, size=(B, n))
    means = diff[idx].mean(axis=1)
    obs = float(diff.mean())
    lo, hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    # Two-sided bootstrap p-value testing H0: mean(diff) == 0
    p_pos = float(np.mean(means <= 0.0))
    p_neg = float(np.mean(means >= 0.0))
    pval = min(1.0, 2.0 * min(p_pos, p_neg))
    return {"diff": round(obs, 4), "ci95_lo": round(lo, 4), "ci95_hi": round(hi, 4), "p_value": round(pval, 6)}


def audit_protocol_conformance(sample_states: list[dict[str, Any]], sample_probe: dict[str, Any]) -> dict[str, Any]:
    """Strict verification against EVERY rule in `scoring/interface.md`."""
    adv_path = _WS / "src" / "non_neural_advisor.py"
    rb_path = _WS / "results" / "rulebook.json"
    mf_path = _WS / "results" / "mechanistic_features.json"

    # 1. AST forbidden import audit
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

    # 2. Rulebook schema & size & max numeric array check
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

    # 3. Mechanistic features schema check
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

    # 4. importlib.util dynamic load + determinism + return schema test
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

    primary = json.loads((gen_dir / "primary_states.json").read_text(encoding="utf-8"))
    v22_map = json.loads((gen_dir / "v22_outputs.json").read_text(encoding="utf-8"))
    ci_ids = set(json.loads((gen_dir / "ci_state_ids.json").read_text(encoding="utf-8")))
    probes = json.loads((gen_dir / "diagnostic_probes.json").read_text(encoding="utf-8"))
    probe_multigen = json.loads((gen_dir / "probe_multigen_outputs.json").read_text(encoding="utf-8"))
    mech_features = json.loads((res_dir / "mechanistic_features.json").read_text(encoding="utf-8"))["features"]
    feature_effects = json.loads((res_dir / "feature_effect_params.json").read_text(encoding="utf-8"))

    # Step 1: Extract mechanistic per-character card, shop-card, upgrade, and relic strategic tiers strictly on TRAIN
    # Use proper per-sample-scaled L2 regularization (since loss is mean over N states, rare entities need smaller reg_entity)
    print("Extracting regularized per-character SpireNet card/relic/upgrade tiers via convex KL minimization...")
    card_tiers: dict[str, dict[str, float]] = {}
    shop_card_tiers: dict[str, dict[str, float]] = {}
    upgrade_tiers: dict[str, dict[str, float]] = {}
    relic_tiers: dict[str, dict[str, float]] = {}

    for ch in CHARACTERS:
        _, ct = extract_entity_tiers_kl(
            primary, v22_map, ch=ch, screen="CARD_REWARD", entity_key="card",
            action_type_filter="PICK_CARD",
            base_feat_keys=[
                "is_pick", "rating_c", "upgraded", "is_rare", "is_uncommon", "is_attack", "is_skill",
                "is_power", "is_0cost", "high_cost", "high_cost_3e", "gains_block", "gains_block_lowhp",
                "is_aoe", "has_draw", "has_energy", "dup_cnt", "dup_power", "atk_sat", "pwr_act",
                "syn_overlap", "pick_bloat", "is_skip", "skip_act", "skip_floor", "skip_deck_size",
                "skip_bloat", "skip_avg_rating", "skip_upg_frac", "skip_basic_frac",
            ],
            reg_feat=0.001, reg_entity=0.0015,
        )
        card_tiers[ch] = ct

        _, sct = extract_entity_tiers_kl(
            primary, v22_map, ch=ch, screen="SHOP", entity_key="card",
            action_type_filter="BUY_CARD",
            base_feat_keys=[
                "is_buy_card", "rating_c", "upgraded", "is_rare", "is_uncommon", "is_power", "is_0cost",
                "has_draw", "dup_cnt", "syn_overlap", "price_norm", "price_frac", "rem_gold",
                "buy_card_act", "buy_card_bloat", "is_buy_relic", "relic_rare", "relic_uncommon",
                "relic_price_norm", "relic_price_frac", "relic_rem_gold", "relic_act", "relic_n_owned",
                "is_remove", "rem_price_norm", "rem_price_frac", "rem_n_basic", "rem_n_curse",
                "rem_deck_size", "rem_act", "rem_gold_after", "is_leave", "leave_gold", "leave_act",
                "leave_floor", "leave_bloat", "leave_hp",
            ],
            reg_feat=0.001, reg_entity=0.0025,
        )
        shop_card_tiers[ch] = sct

        _, rt = extract_entity_tiers_kl(
            primary, v22_map, ch=ch, screen="SHOP", entity_key="relic",
            action_type_filter="BUY_RELIC",
            base_feat_keys=[
                "is_buy_card", "rating_c", "price_norm", "price_frac", "rem_gold",
                "is_buy_relic", "relic_rare", "relic_uncommon", "relic_price_norm", "relic_price_frac",
                "relic_rem_gold", "relic_act", "relic_n_owned", "is_remove", "rem_price_norm",
                "rem_n_basic", "rem_n_curse", "is_leave", "leave_gold", "leave_act",
            ],
            reg_feat=0.001, reg_entity=0.002,
        )
        relic_tiers[ch] = rt

        _, ut = extract_entity_tiers_kl(
            primary, v22_map, ch=ch, screen="DECK_UPGRADE", entity_key="card",
            action_type_filter="UPGRADE_CARD",
            base_feat_keys=[
                "rating_c", "is_basic", "is_rare", "is_uncommon", "is_power", "is_attack",
                "cost_red", "dmg_delta", "blk_delta", "drw_delta", "removes_exhaust",
                "gains_innate", "gains_retain", "is_aoe", "syn_overlap", "up_act",
            ],
            reg_feat=0.001, reg_entity=0.0015,
        )
        upgrade_tiers[ch] = ut
        print(f"  [{ch}] extracted tiers: card={len(ct)}, shop_card={len(sct)}, relic={len(rt)}, upgrade={len(ut)}")

    # Validate card_tiers alignment with SpireNet internal entity embeddings (`ids + static`)!
    emb_dir = gen_dir / "embeddings"
    vdata = json.loads((_WS / "code/spire-advisor/vocab/vocab.json").read_text(encoding="utf-8"))
    c_idx = {nm: i for i, nm in enumerate(vdata["categories"]["card"]["entries"])}
    emb_align_r2 = {}
    for ch in CHARACTERS:
        emb = np.load(emb_dir / f"{ch.lower()}_v22_embs.npz")["card"]
        cnames = [c for c in card_tiers[ch] if c in c_idx]
        if len(cnames) >= 20:
            Xe = np.stack([emb[c_idx[c]] for c in cnames], axis=0)
            ye = np.array([card_tiers[ch][c] for c in cnames], dtype=np.float64)
            # 5-fold cross-validated R2 from SpireNet's own 96-d card embeddings -> distilled card_tiers
            preds = np.zeros_like(ye)
            for fold in range(5):
                m_te = (np.arange(len(ye)) % 5) == fold
                m_tr = ~m_te
                reg_e = Ridge(alpha=15.0).fit(Xe[m_tr], ye[m_tr])
                preds[m_te] = reg_e.predict(Xe[m_te])
            r2_e = float(1.0 - np.sum((ye - preds) ** 2) / max(1e-12, np.sum((ye - np.mean(ye)) ** 2)))
            rho_e = float(spearmanr(ye, preds).statistic)
            emb_align_r2[ch] = {"cv_r2": round(r2_e, 4), "cv_spearman": round(rho_e, 4), "n_cards": len(cnames)}
    print("Embedding-to-Tier alignment (5-fold CV):", emb_align_r2)

    # Step 2: Fit calibrated P(Win) models and Diagnostic Probe Classifier
    pwin_models = fit_pwin_models(primary, v22_map)
    probe_classifier, probe_eval = fit_and_eval_probe_classifier(probes, probe_multigen)
    print("Diagnostic Probe Classifier (held-out test):", json.dumps(probe_eval, indent=2))

    # Step 3: Run 5 progressive AutoResearch iterations (tuning reg_val on val, evaluating on test)
    iter_descriptions = {
        1: "Iter 1: Static catalog additive rules (KL-fitted, no mechanistic tiers)",
        2: "Iter 2: + Mechanistic SpireNet card/relic/upgrade tier distillation",
        3: "Iter 3: + SAE-discovered nonlinear HP/bloat/synergy/gold interaction rules",
        4: "Iter 4: + agy-verbalized hypotheses & mechanistic feature links (L2 tuned on val)",
        5: "Iter 5: + Compactness pruning & final calibrated standalone rulebook",
    }

    # Tune reg on val for Iter 4/5
    best_reg = 0.0005
    best_val_kl = 1e9
    for cand_reg in (0.0002, 0.0005, 0.001, 0.003, 0.008):
        rb_tmp = build_rulebook_for_iteration(
            3, primary, v22_map,
            card_tiers=card_tiers, shop_card_tiers=shop_card_tiers,
            upgrade_tiers=upgrade_tiers, relic_tiers=relic_tiers,
            pwin_models=pwin_models, feature_effects=feature_effects,
            probe_classifier=probe_classifier, mech_features=mech_features,
            reg_val=cand_reg,
        )
        m_val, _ = evaluate_rulebook(rb_tmp, primary, v22_map, ci_ids, split_name="val")
        if m_val["counterintuitive_kl"] < best_val_kl:
            best_val_kl = m_val["counterintuitive_kl"]
            best_reg = cand_reg
    print(f"Selected best val L2 regularization: reg={best_reg} (val CI KL={best_val_kl:.4f})")

    iterations_log = []
    final_rb = None
    final_per_state = None
    for it in range(1, 6):
        reg_i = 0.01 if it <= 3 else best_reg
        prune_i = 0.0005 if it == 5 else 0.0
        rb_i = build_rulebook_for_iteration(
            it, primary, v22_map,
            card_tiers=card_tiers, shop_card_tiers=shop_card_tiers,
            upgrade_tiers=upgrade_tiers, relic_tiers=relic_tiers,
            pwin_models=pwin_models, feature_effects=feature_effects,
            probe_classifier=probe_classifier, mech_features=mech_features,
            reg_val=reg_i, prune_eps=prune_i,
        )
        # Iter 5: per-screen softmax temperature calibration strictly on val split (minimizes held-out KL!)
        if it == 5:
            for scr in SCREENS:
                va_scr = [s for s in primary if s["split"] == "val" and s["screen"] == scr]
                advisor._ensure_loaded()
                advisor._RULEBOOK = rb_i
                advisor._RULES_BY_CHAR_SCREEN.clear()
                for r in rb_i["rules"]:
                    advisor._RULES_BY_CHAR_SCREEN.setdefault((r["character"], r["screen"]), []).append(r)
                raw_sc = [np.array(advisor.predict(s)["action_scores"], dtype=np.float64) for s in va_scr]
                true_p = [np.array(v22_map[s["state_id"]]["probs"], dtype=np.float64) for s in va_scr]
                best_t = 1.0
                best_k = 1e9
                for t in np.linspace(0.65, 1.45, 33):
                    k_avg = float(np.mean([kl_div_np(p, sc * t) for p, sc in zip(true_p, raw_sc)]))
                    if k_avg < best_k:
                        best_k = k_avg
                        best_t = float(t)
                for r in rb_i["rules"]:
                    if r["screen"] == scr:
                        r["weight"] = round(float(r["weight"]) * best_t, 4)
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
    # Save final rulebook.json!
    (res_dir / "rulebook.json").write_text(json.dumps(final_rb, indent=2), encoding="utf-8")

    # Step 4: Paired bootstrap statistical significance vs Static Heuristic & Iter 1 (PR #20 additive) on held-out TEST!
    test_states = [s for s in primary if s["split"] == "test"]
    test_ci_ids = [s["state_id"] for s in test_states if s["state_id"] in ci_ids]
    test_all_ids = [s["state_id"] for s in test_states]

    # Collect per-state static heuristic & Iter-1 scores
    static_ps = {}
    for st in test_states:
        sid = st["state_id"]
        sp = static_base.predict(st)
        v22 = v22_map[sid]
        sc = np.array(sp["action_scores"], dtype=np.float64)
        static_ps[sid] = (1.0 if int(np.argmax(sc)) == v22["action"] else 0.0, kl_div_np(np.array(v22["probs"]), sc))

    # Re-evaluate Iter 1 per-state for paired bootstrap comparison
    rb_it1 = build_rulebook_for_iteration(
        1, primary, v22_map,
        card_tiers=card_tiers, shop_card_tiers=shop_card_tiers,
        upgrade_tiers=upgrade_tiers, relic_tiers=relic_tiers,
        pwin_models=pwin_models, feature_effects=feature_effects,
        probe_classifier=probe_classifier, mech_features=mech_features,
        reg_val=0.01,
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

    # Step 5: Protocol conformance audit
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
    print("\n=== PROTOCOL AUDIT ===", json.dumps(audit, indent=2))
    print("\n=== BOOTSTRAP SIGNIFICANCE (TEST) ===", json.dumps(bootstrap_tests, indent=2))

    # Save complete summary + metrics.json
    full_summary = {
        "iterations": iterations_log,
        "bootstrap_tests": bootstrap_tests,
        "probe_classifier_test_eval": probe_eval,
        "embedding_to_tier_alignment": emb_align_r2,
        "protocol_audit": audit,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (res_dir / "autoresearch_iterations.json").write_text(json.dumps(full_summary, indent=2), encoding="utf-8")

    # Also save top-level metrics.json matching requested fields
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
        "value_r2": final_test["value_pwin_r2"],
        "causal_faithfulness_score": causal_score,
        "developmental_emergence_corr": probe_eval["emergence_spearman_rho"],
        "artifact_detection_recall": probe_eval["artifact_recall"],
        "num_active_hypotheses": final_test["num_active_rules"],
    }
    (res_dir / "metrics.json").write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")
    print("\n=== FINAL INTERNAL METRICS ===", json.dumps(metrics_out, indent=2))


def main_probe_only() -> None:
    """Update ONLY `probe_classifier` in `results/rulebook.json` while keeping all policy/feature sections bit-exact."""
    t0 = time.time()
    gen_dir = _WS / "datasets" / "generated"
    res_dir = _WS / "results"
    rb_path = res_dir / "rulebook.json"

    rb_orig = json.loads(rb_path.read_text(encoding="utf-8"))
    preserved_keys = [k for k in rb_orig.keys() if k != "probe_classifier"]
    preserved_snapshot = {k: json.dumps(rb_orig[k], sort_keys=True) for k in preserved_keys}

    # Ensure advisor uses the exact frozen rulebook while extracting probe diagnostics
    advisor._ensure_loaded()
    advisor._RULEBOOK = rb_orig
    advisor._RULES_BY_CHAR_SCREEN.clear()
    for r in rb_orig["rules"]:
        advisor._RULES_BY_CHAR_SCREEN.setdefault((r["character"], r["screen"]), []).append(r)

    primary = json.loads((gen_dir / "primary_states.json").read_text(encoding="utf-8"))
    test_states = [s for s in primary if s["split"] == "test"]
    mech_features = json.loads((res_dir / "mechanistic_features.json").read_text(encoding="utf-8"))["features"]
    non_art_fids = [f["feature_id"] for f in mech_features if not f.get("is_artifact", False)]

    # Snapshot predict & predict_feature_effect outputs before updating probe_classifier
    before_preds = [advisor.predict(st) for st in test_states[:40]]
    before_fe = [advisor.predict_feature_effect(non_art_fids[0], st) for st in test_states[:20]]

    probes = json.loads((gen_dir / "diagnostic_probes.json").read_text(encoding="utf-8"))
    probe_multigen = json.loads((gen_dir / "probe_multigen_outputs.json").read_text(encoding="utf-8"))

    probe_classifier, probe_eval = fit_and_eval_probe_classifier(probes, probe_multigen)
    print("\n=== NEW PROBE CLASSIFIER PARAMETERS ===")
    print(json.dumps(probe_classifier, indent=2))
    print("\n=== PROBE CLASSIFIER HELD-OUT TEST & LOFO/LOSO CV ===")
    print(json.dumps(probe_eval, indent=2))

    # Update ONLY probe_classifier in rulebook.json and verify bit-exact preservation of everything else
    rb_new = dict(rb_orig)
    rb_new["probe_classifier"] = probe_classifier
    for k in preserved_keys:
        assert json.dumps(rb_new[k], sort_keys=True) == preserved_snapshot[k], f"Modified preserved key: {k}"
    rb_path.write_text(json.dumps(rb_new, indent=2), encoding="utf-8")

    # Reload via fresh importlib.util audit and verify bit-exactness of predict & predict_feature_effect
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

    spec = importlib.util.spec_from_file_location("non_neural_advisor_verify", str(_WS / "src" / "non_neural_advisor.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    after_preds = [mod.predict(st) for st in test_states[:40]]
    after_fe = [mod.predict_feature_effect(non_art_fids[0], st) for st in test_states[:20]]
    assert before_preds == after_preds, "predict() changed after probe_classifier update!"
    assert before_fe == after_fe, "predict_feature_effect() changed after probe_classifier update!"

    # Also verify live classify_diagnostic_probe() across ALL held-out test probes matches fitted metrics
    y_true_live, p_live, em_true_live, em_live = [], [], [], []
    for p in probes:
        if p["split"] != "test":
            continue
        rec = probe_multigen[p["probe_id"]]
        v22_k = [k for k in rec["generations"] if k.startswith("v2.2")][0]
        pin = {
            "probe_id": p["probe_id"],
            "character": p["character"],
            "screen": p["screen"],
            "state_a": p["state_a"],
            "state_b": p["state_b"],
            "v22_outputs": {
                "state_a": rec["generations"][v22_k]["state_a"],
                "state_b": rec["generations"][v22_k]["state_b"],
            },
        }
        out = mod.classify_diagnostic_probe(pin)
        assert out["label"] in ("principle", "artifact")
        assert 0.0 <= out["artifact_prob"] <= 1.0
        assert math.isfinite(out["predicted_emergence_score"])
        y_true_live.append(1 if p["gt_label"] == "artifact" else 0)
        p_live.append(out["artifact_prob"])
        em_true_live.append(compute_empirical_emergence(p, rec))
        em_live.append(out["predicted_emergence_score"])

    live_f1 = float(f1_score(y_true_live, [1 if x >= 0.5 else 0 for x in p_live], average="macro"))
    live_rho = float(spearmanr(em_live, em_true_live).statistic)
    print(f"\n=== LIVE MODULE VERIFICATION (test n={len(y_true_live)}) ===")
    print(f"  predict() bit-exact: True | predict_feature_effect() bit-exact: True")
    print(f"  live macro_f1={live_f1:.4f} | live emergence_spearman_rho={live_rho:.4f} | combined={0.5*(live_f1+live_rho):.4f}")
    print("\n=== PROTOCOL AUDIT ===", json.dumps(audit, indent=2))

    # Refresh autoresearch_iterations.json & metrics.json preserving all policy/causal numbers intact
    auto_path = res_dir / "autoresearch_iterations.json"
    auto = json.loads(auto_path.read_text(encoding="utf-8"))
    auto["probe_classifier_test_eval"] = probe_eval
    auto["protocol_audit"] = audit
    auto["probe_update_elapsed_sec"] = round(time.time() - t0, 2)
    auto_path.write_text(json.dumps(auto, indent=2), encoding="utf-8")

    metrics_path = res_dir / "metrics.json"
    metrics_out = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics_out["developmental_emergence_corr"] = probe_eval["emergence_spearman_rho"]
    metrics_out["artifact_detection_recall"] = probe_eval["artifact_recall"]
    metrics_out["artifact_macro_f1"] = probe_eval["macro_f1"]
    metrics_out["artifact_and_emergence_internal"] = probe_eval["combined_score"]
    metrics_out["lofo_macro_f1"] = probe_eval["lofo_cv"]["macro_f1"]
    metrics_out["lofo_emergence_rho"] = probe_eval["lofo_cv"]["emergence_spearman_rho"]
    metrics_out["loso_macro_f1"] = probe_eval["loso_cv"]["macro_f1"]
    metrics_out["loso_emergence_rho"] = probe_eval["loso_cv"]["emergence_spearman_rho"]
    metrics_path.write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")
    print("\n=== UPDATED METRICS ===", json.dumps(metrics_out, indent=2))


if __name__ == "__main__":
    if "--probe-only" in sys.argv:
        main_probe_only()
    else:
        main()
