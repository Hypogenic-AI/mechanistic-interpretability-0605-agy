"""Standalone Zero-PyTorch Non-Neural Strategic Advisor for Slay the Spire 2.

Distilled from mechanistic interpretability (TopK Sparse Autoencoders, Skip
Transcoders, Sparse Crosscoders, entity embedding geometry, and live residual-stream
causal steering) of SpireNet v2.2 (~91.8% Ascension-10 win rate across all 6 roles).

Strictly pure Python standard library:
  - Zero neural network or serialized binary weight imports.
  - Reads only human-readable JSON: `results/rulebook.json` and static ontology
    files under `code/spire-advisor/vocab/`.
  - Deterministic, side-effect free, importable via `importlib.util`.

Exposes the three protocol entry points:
  - `predict(state: dict) -> dict`
  - `predict_feature_effect(feature_id: str, state: dict) -> dict`
  - `classify_diagnostic_probe(probe: dict) -> dict`
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

_WS = Path(__file__).resolve().parent.parent
_VOCAB_DIR = _WS / "code" / "spire-advisor" / "vocab"
_RULEBOOK_PATH = _WS / "results" / "rulebook.json"

_LOADED = False
_RATINGS: dict[str, int] = {}
_CARD_STATS: dict[str, dict[str, Any]] = {}
_RELIC_STATS: dict[str, dict[str, Any]] = {}
_RULEBOOK: dict[str, Any] = {}
_RULES_BY_CHAR_SCREEN: dict[tuple[str, str], list[dict[str, Any]]] = {}

# Exact STS2 v0.114.0 archetype keyword stems (computed from catalog card text & vars)
_ARCHETYPE_PATTERNS: dict[str, re.Pattern[str]] = {
    "shiv": re.compile(r"\bshiv|blade dance|accuracy|cloak and dagger\b", re.IGNORECASE),
    "poison": re.compile(r"\bpoison|catalyst|envenom|noxious|fumes\b", re.IGNORECASE),
    "discard": re.compile(r"\bdiscard|sly|tactician|reflex|acrobatics\b", re.IGNORECASE),
    "exhaust": re.compile(r"\bexhaust|feel no pain|dark embrace|corruption\b", re.IGNORECASE),
    "strength": re.compile(r"\bstrength|inflame|spot weakness|demon form|limit break\b", re.IGNORECASE),
    "orb": re.compile(r"\bchannel|evoke|orb|lightning|frost|dark|plasma|focus\b", re.IGNORECASE),
    "star": re.compile(r"\bstar|forge|sovereign|radiance\b", re.IGNORECASE),
    "doom": re.compile(r"\bdoom|osty|soul|summon|reap\b", re.IGNORECASE),
    "melody": re.compile(r"\bmelody|tarot|arrow|chord|tempo|lyric\b", re.IGNORECASE),
    "draw": re.compile(r"\bdraw\s+\d|draw\s+\{|draw a card|draw cards\b", re.IGNORECASE),
    "energy": re.compile(r"\bgain\s+\[|gain\s+\d+\s+energy|energy\b", re.IGNORECASE),
    "weak_vuln": re.compile(r"\bweak|vulnerable|frail\b", re.IGNORECASE),
}

# Verified STS2 v0.114.0 enchantment mechanics (matching enchant_select_v1.py)
_ENCH_ATTACK_ONLY = frozenset({"SHARP", "CORRUPTED", "INSTINCT", "MOMENTUM", "VIGOROUS", "TEZCATARAS_EMBER"})
_ENCH_BLOCK_ONLY = frozenset({"NIMBLE", "GOOPY"})
_ENCH_SKILL_ONLY = frozenset({"IMBUED"})
_ENCH_EXHAUST_ONLY = frozenset({"SOULS_POWER"})
_ENCH_HIGH_COST_GOOD = frozenset({"SLITHER", "SLUMBERING_ESSENCE", "TEZCATARAS_EMBER", "IMBUED"})
_ENCH_REPEAT_GOOD = frozenset({"ADROIT", "INKY", "MOMENTUM", "NIMBLE", "SHARP", "SPIRAL"})

_HEAL_RELICS = frozenset({
    "BURNING_BLOOD", "BLACK_BLOOD", "REGAL_PILLOW", "MEAT_ON_THE_BONE",
    "ETERNAL_FEATHER", "BLOOD_VIAL", "MEAL_TICKET", "PANTOGRAPH", "TOY_ORNITHOPTER",
})
_SMITH_RELICS = frozenset({"MOLTEN_EGG", "TOXIC_EGG", "FROZEN_EGG", "DREAM_CATCHER", "SHOVEL", "GIRYA", "PEACE_PIPE"})
_GOLD_RELICS = frozenset({"MEMBERSHIP_CARD", "COURIER", "SMILING_MASK", "GOLDEN_IDOL", "OLD_COIN", "MAW_BANK"})


def _var_val(rec: dict[str, Any], *names: str) -> float:
    vs = rec.get("vars")
    if not isinstance(vs, dict):
        return 0.0
    for nm in names:
        if nm in vs and isinstance(vs[nm], dict):
            v = vs[nm].get("base", 0)
            if isinstance(v, (int, float)):
                return float(v)
    return 0.0


def _ensure_loaded() -> None:
    global _LOADED, _RULEBOOK
    if _LOADED:
        return

    # 1. Load static human ratings
    rpath = _VOCAB_DIR / "removal-ratings.json"
    if rpath.exists():
        rdata = json.loads(rpath.read_text(encoding="utf-8"))
        _RATINGS.update({str(k): int(v) for k, v in rdata.get("ratings", {}).items()})

    # 2. Load static catalog card & relic metadata
    vpath = _VOCAB_DIR / "vocab.json"
    cpath = _VOCAB_DIR / "catalog.json"
    if vpath.exists() and cpath.exists():
        vdata = json.loads(vpath.read_text(encoding="utf-8"))
        cdata = json.loads(cpath.read_text(encoding="utf-8"))
        card_entries = vdata["categories"]["card"]["entries"]
        relic_entries = vdata["categories"]["relic"]["entries"]

        for cid_str, lvls in cdata["categories"]["card"].items():
            cid = int(cid_str)
            if cid < 2 or cid >= len(card_entries):
                continue
            cname = card_entries[cid]
            r0 = lvls[0] if isinstance(lvls, list) and lvls else {}
            r1 = lvls[1] if isinstance(lvls, list) and len(lvls) > 1 else r0
            c0 = r0.get("energy_cost", 1)
            c1 = r1.get("energy_cost", c0)
            cost0 = float(c0) if isinstance(c0, (int, float)) and c0 >= 0 else 1.0
            cost1 = float(c1) if isinstance(c1, (int, float)) and c1 >= 0 else cost0
            dmg0 = _var_val(r0, "Damage", "CalculationBase", "CalculatedDamage")
            dmg1 = _var_val(r1, "Damage", "CalculationBase", "CalculatedDamage")
            blk0 = _var_val(r0, "Block", "CalculatedBlock")
            blk1 = _var_val(r1, "Block", "CalculatedBlock")
            drw0 = _var_val(r0, "Cards", "Draw")
            drw1 = _var_val(r1, "Cards", "Draw")
            txt = str(r0.get("text") or "")
            kws0 = set(str(k) for k in (r0.get("keywords") or ()))
            kws1 = set(str(k) for k in (r1.get("keywords") or ()))
            tags = [tag for tag, pat in _ARCHETYPE_PATTERNS.items() if pat.search(txt) or pat.search(cname)]
            _CARD_STATS[cname] = {
                "rarity": str(r0.get("rarity", "Common")),
                "type": str(r0.get("type", "Skill")),
                "cost0": cost0,
                "cost1": cost1,
                "cost_red": max(0.0, cost0 - cost1),
                "costs_x": bool(r0.get("costs_x", False)),
                "gains_block": bool(r0.get("gains_block", False) or blk0 > 0),
                "is_aoe": str(r0.get("target_type", "")) == "AllEnemies",
                "is_basic": bool(r0.get("is_basic_strike_or_defend", False) or r0.get("rarity") == "Basic"),
                "dmg0": dmg0,
                "dmg_delta": max(0.0, dmg1 - dmg0),
                "blk0": blk0,
                "blk_delta": max(0.0, blk1 - blk0),
                "drw0": drw0,
                "drw_delta": max(0.0, drw1 - drw0),
                "exhaust0": "Exhaust" in kws0,
                "removes_exhaust": ("Exhaust" in kws0) and ("Exhaust" not in kws1),
                "gains_innate": ("Innate" not in kws0) and ("Innate" in kws1),
                "gains_retain": ("Retain" not in kws0) and ("Retain" in kws1),
                "tags": tags,
                "rating": float(_RATINGS.get(cname, 3)),
            }

        for rid_str, rec in cdata["categories"]["relic"].items():
            rid = int(rid_str)
            if rid < 2 or rid >= len(relic_entries):
                continue
            rname = relic_entries[rid]
            mc = rec.get("merchant_cost", 175)
            _RELIC_STATS[rname] = {
                "rarity": str(rec.get("rarity", "Common")),
                "merchant_cost": float(mc) if isinstance(mc, (int, float)) and mc < 10000 else 175.0,
            }

    # 3. Load compact human-readable rulebook
    if _RULEBOOK_PATH.exists():
        _RULEBOOK = json.loads(_RULEBOOK_PATH.read_text(encoding="utf-8"))
        _RULES_BY_CHAR_SCREEN.clear()
        for rule in _RULEBOOK.get("rules", []):
            key = (str(rule.get("character", "ALL")), str(rule.get("screen", "ALL")))
            _RULES_BY_CHAR_SCREEN.setdefault(key, []).append(rule)

    _LOADED = True


def extract_deck_context(state: dict[str, Any]) -> dict[str, Any]:
    """Compute human-readable gameplay summary statistics from a decision state."""
    _ensure_loaded()
    deck = state.get("deck", [])
    relics = [str(r) for r in state.get("relics", [])]
    act = int(state.get("act", 1))
    floor = int(state.get("floor", max(1, (act - 1) * 17 + 4)))
    act_floor = max(1, floor - 17 * max(0, act - 1))
    hp = float(state.get("hp", 60))
    max_hp = max(1.0, float(state.get("max_hp", max(hp, 70))))
    hp_ratio = max(0.0, min(1.0, hp / max_hp))
    gold = float(state.get("gold", 100))
    max_energy = float(state.get("max_energy", 3))
    ch = str(state.get("character", "SILENT"))

    deck_size = 0
    n_atk = 0
    n_skl = 0
    n_pwr = 0
    n_basic = 0
    n_strike = 0
    n_defend = 0
    n_curse = 0
    n_upg = 0
    n_unupg_good = 0
    cost_sum = 0.0
    rating_sum = 0.0
    card_counts: dict[str, int] = {}
    tag_counts: dict[str, int] = {}
    up_tiers = _RULEBOOK.get("upgrade_tiers", {}).get(ch, {})
    best_unupg_val = -2.0

    for entry in deck:
        cname = str(entry.get("card", ""))
        cnt = max(1, int(entry.get("count", 1)))
        up = int(entry.get("upgraded", 0))
        st = _CARD_STATS.get(cname, {})
        deck_size += cnt
        card_counts[cname] = card_counts.get(cname, 0) + cnt
        ctype = st.get("type", "Skill")
        if ctype == "Attack":
            n_atk += cnt
        elif ctype == "Skill":
            n_skl += cnt
        elif ctype == "Power":
            n_pwr += cnt
        elif ctype in ("Curse", "Status"):
            n_curse += cnt
        if st.get("is_basic", False) or "STRIKE" in cname or "DEFEND" in cname:
            n_basic += cnt
        if "STRIKE" in cname:
            n_strike += cnt
        if "DEFEND" in cname:
            n_defend += cnt
        if up > 0:
            n_upg += cnt
        else:
            if not st.get("is_basic", False) and ctype not in ("Curse", "Status"):
                uval = float(up_tiers.get(cname, (st.get("rating", 3.0) - 2.5) * 0.5 + st.get("cost_red", 0.0)))
                if uval > best_unupg_val:
                    best_unupg_val = uval
                if st.get("rating", 3.0) >= 3.0:
                    n_unupg_good += cnt
        cost_sum += float(st.get("cost1" if up > 0 else "cost0", 1.0)) * cnt
        rating_sum += float(st.get("rating", 3.0)) * cnt
        for tg in st.get("tags", ()):
            tag_counts[tg] = tag_counts.get(tg, 0) + cnt

    ds = max(1, deck_size)
    relic_set = set(relics)
    return {
        "act": float(act),
        "floor": float(floor),
        "act_floor": float(act_floor),
        "boss_proximity": float(act_floor) / 17.0,
        "hp_ratio": hp_ratio,
        "missing_hp_frac": 1.0 - hp_ratio,
        "low_hp_hinge": max(0.0, 0.55 - hp_ratio),
        "very_low_hp": max(0.0, 0.35 - hp_ratio),
        "high_hp_hinge": max(0.0, hp_ratio - 0.65),
        "gold": gold,
        "gold_norm": gold / 200.0,
        "max_energy": max_energy,
        "n_relics": float(len(relics)),
        "deck_size": float(deck_size),
        "deck_bloat": max(0.0, float(deck_size) - 16.0) / 15.0,
        "atk_frac": float(n_atk) / ds,
        "skl_frac": float(n_skl) / ds,
        "pwr_frac": float(n_pwr) / ds,
        "basic_frac": float(n_basic) / ds,
        "n_basic": float(n_basic),
        "n_strike": float(n_strike),
        "n_defend": float(n_defend),
        "n_curse": float(n_curse),
        "upg_frac": float(n_upg) / ds,
        "n_unupg_good": float(n_unupg_good),
        "best_unupg_val": best_unupg_val if best_unupg_val > -1.5 else 0.0,
        "avg_cost": cost_sum / ds,
        "avg_rating": rating_sum / ds,
        "card_counts": card_counts,
        "tag_counts": tag_counts,
        "has_heal_relic": 1.0 if (relic_set & _HEAL_RELICS) else 0.0,
        "has_smith_relic": 1.0 if (relic_set & _SMITH_RELICS) else 0.0,
        "has_gold_relic": 1.0 if (relic_set & _GOLD_RELICS) else 0.0,
    }


def extract_action_features(state: dict[str, Any], action: dict[str, Any], ctx: dict[str, Any]) -> dict[str, float]:
    """Compute named human-readable symbolic features for one legal action."""
    _ensure_loaded()
    ch = str(state.get("character", "SILENT"))
    screen = str(state.get("screen", "CARD_REWARD"))
    atype = str(action.get("type", ""))
    cname = str(action.get("card", ""))
    rname = str(action.get("relic", ""))
    up = float(action.get("upgraded", 0))
    price = float(action.get("price", 0))

    cst = _CARD_STATS.get(cname, {})
    rst = _RELIC_STATS.get(rname, {})
    card_tiers = _RULEBOOK.get("card_tiers", {}).get(ch, {})
    up_tiers = _RULEBOOK.get("upgrade_tiers", {}).get(ch, {})
    relic_tiers = _RULEBOOK.get("relic_tiers", {}).get(ch, {})
    shop_card_tiers = _RULEBOOK.get("shop_card_tiers", {}).get(ch, {})

    rating = float(cst.get("rating", 3.0)) if cname else 0.0
    rar = cst.get("rarity", "")
    ctype = cst.get("type", "")
    cost = float(cst.get("cost1" if up > 0 else "cost0", 1.0)) if cname else 0.0
    dup_cnt = float(ctx["card_counts"].get(cname, 0)) if cname else 0.0

    # Archetype synergy overlap between offered card and current deck
    syn_overlap = 0.0
    if cname:
        for tg in cst.get("tags", ()):
            if tg not in ("draw", "energy", "weak_vuln"):
                syn_overlap += min(4.0, float(ctx["tag_counts"].get(tg, 0))) / 4.0

    c_tier = float(card_tiers.get(cname, 0.0)) if cname else 0.0
    u_tier = float(up_tiers.get(cname, 0.0)) if cname else 0.0
    sc_tier = float(shop_card_tiers.get(cname, c_tier)) if cname else 0.0
    r_tier = float(relic_tiers.get(rname, 0.0)) if rname else 0.0

    gold = max(1.0, ctx["gold"])
    price_frac = price / gold if price > 0 else 0.0
    rem_gold = max(0.0, gold - price) / 200.0

    feats: dict[str, float] = {
        "bias": 1.0,
        "act": ctx["act"] / 3.0,
        "boss_prox": ctx["boss_proximity"],
        "hp_ratio": ctx["hp_ratio"],
        "low_hp_hinge": ctx["low_hp_hinge"],
        "very_low_hp": ctx["very_low_hp"],
        "high_hp_hinge": ctx["high_hp_hinge"],
        "deck_size_n": ctx["deck_size"] / 25.0,
        "deck_bloat": ctx["deck_bloat"],
        "basic_frac": ctx["basic_frac"],
        "n_curse": min(3.0, ctx["n_curse"]),
        "gold_norm": ctx["gold_norm"],
        "max_energy_extra": max(0.0, ctx["max_energy"] - 3.0),
    }

    if screen == "CARD_REWARD":
        if atype == "PICK_CARD":
            feats.update({
                "is_pick": 1.0,
                "card_tier": c_tier,
                "card_tier_act": c_tier * (ctx["act"] - 1.0) * 0.5,
                "rating_c": (rating - 2.5) / 2.5,
                "upgraded": up,
                "is_rare": 1.0 if rar == "Rare" else 0.0,
                "is_uncommon": 1.0 if rar == "Uncommon" else 0.0,
                "is_attack": 1.0 if ctype == "Attack" else 0.0,
                "is_skill": 1.0 if ctype == "Skill" else 0.0,
                "is_power": 1.0 if ctype == "Power" else 0.0,
                "is_0cost": 1.0 if (cost == 0.0 and not cst.get("costs_x", False)) else 0.0,
                "high_cost": max(0.0, cost - 1.0),
                "high_cost_3e": max(0.0, cost - 1.0) * (1.0 if ctx["max_energy"] <= 3.0 else 0.0),
                "gains_block": 1.0 if cst.get("gains_block", False) else 0.0,
                "gains_block_lowhp": (1.0 if cst.get("gains_block", False) else 0.0) * ctx["low_hp_hinge"],
                "is_aoe": 1.0 if cst.get("is_aoe", False) else 0.0,
                "has_draw": 1.0 if ("draw" in cst.get("tags", ())) else 0.0,
                "has_energy": 1.0 if ("energy" in cst.get("tags", ())) else 0.0,
                "dup_cnt": min(3.0, dup_cnt),
                "dup_power": min(2.0, dup_cnt) * (1.0 if ctype == "Power" else 0.0),
                "atk_sat": (1.0 if ctype == "Attack" else 0.0) * ctx["atk_frac"],
                "pwr_act": (1.0 if ctype == "Power" else 0.0) * (ctx["act"] / 3.0),
                "syn_overlap": min(2.0, syn_overlap),
                "pick_bloat": ctx["deck_bloat"],
            })
        else:  # SKIP
            feats.update({
                "is_skip": 1.0,
                "skip_act": ctx["act"] / 3.0,
                "skip_floor": ctx["floor"] / 50.0,
                "skip_deck_size": ctx["deck_size"] / 25.0,
                "skip_bloat": ctx["deck_bloat"],
                "skip_avg_rating": (ctx["avg_rating"] - 2.5) / 2.5,
                "skip_upg_frac": ctx["upg_frac"],
                "skip_basic_frac": ctx["basic_frac"],
            })
    elif screen == "SHOP":
        if atype == "BUY_CARD":
            feats.update({
                "is_buy_card": 1.0,
                "card_tier": c_tier,
                "shop_card_tier": sc_tier,
                "rating_c": (rating - 2.5) / 2.5,
                "upgraded": up,
                "is_rare": 1.0 if rar == "Rare" else 0.0,
                "is_uncommon": 1.0 if rar == "Uncommon" else 0.0,
                "is_power": 1.0 if ctype == "Power" else 0.0,
                "is_0cost": 1.0 if (cost == 0.0 and not cst.get("costs_x", False)) else 0.0,
                "has_draw": 1.0 if ("draw" in cst.get("tags", ())) else 0.0,
                "dup_cnt": min(3.0, dup_cnt),
                "syn_overlap": min(2.0, syn_overlap),
                "price_norm": price / 100.0,
                "price_frac": price_frac,
                "rem_gold": rem_gold,
                "buy_card_act": ctx["act"] / 3.0,
                "buy_card_bloat": ctx["deck_bloat"],
            })
        elif atype == "BUY_RELIC":
            rrar = rst.get("rarity", "Common")
            feats.update({
                "is_buy_relic": 1.0,
                "relic_tier": r_tier,
                "relic_rare": 1.0 if rrar in ("Rare", "Shop") else 0.0,
                "relic_uncommon": 1.0 if rrar == "Uncommon" else 0.0,
                "relic_price_norm": price / 150.0,
                "relic_price_frac": price_frac,
                "relic_rem_gold": rem_gold,
                "relic_act": ctx["act"] / 3.0,
                "relic_n_owned": ctx["n_relics"] / 10.0,
            })
        elif atype == "REMOVE_CARD":
            feats.update({
                "is_remove": 1.0,
                "rem_price_norm": price / 100.0,
                "rem_price_frac": price_frac,
                "rem_n_basic": ctx["n_basic"] / 8.0,
                "rem_n_curse": min(3.0, ctx["n_curse"]),
                "rem_deck_size": ctx["deck_size"] / 25.0,
                "rem_act": ctx["act"] / 3.0,
                "rem_gold_after": rem_gold,
            })
        else:  # LEAVE_SHOP
            feats.update({
                "is_leave": 1.0,
                "leave_gold": ctx["gold_norm"],
                "leave_act": ctx["act"] / 3.0,
                "leave_floor": ctx["floor"] / 50.0,
                "leave_bloat": ctx["deck_bloat"],
                "leave_hp": ctx["hp_ratio"],
            })
    elif screen == "REST":
        if atype == "HEAL":
            feats.update({
                "is_heal": 1.0,
                "heal_hp_ratio": ctx["hp_ratio"],
                "heal_hp_sq": ctx["hp_ratio"] * ctx["hp_ratio"],
                "heal_low_hinge": ctx["low_hp_hinge"],
                "heal_vlow_hinge": ctx["very_low_hp"],
                "heal_high_hinge": ctx["high_hp_hinge"],
                "heal_act": ctx["act"] / 3.0,
                "heal_boss_prox": ctx["boss_proximity"],
                "heal_relic": ctx["has_heal_relic"],
                "heal_best_unupg": ctx["best_unupg_val"],
                "heal_n_unupg": min(8.0, ctx["n_unupg_good"]) / 8.0,
            })
        else:  # SMITH
            feats.update({
                "is_smith": 1.0,
                "smith_hp_ratio": ctx["hp_ratio"],
                "smith_best_unupg": ctx["best_unupg_val"],
                "smith_n_unupg": min(8.0, ctx["n_unupg_good"]) / 8.0,
                "smith_act": ctx["act"] / 3.0,
                "smith_relic": ctx["has_smith_relic"],
            })
    elif screen == "DECK_UPGRADE":
        feats.update({
            "is_upgrade": 1.0,
            "up_tier": u_tier,
            "card_tier": c_tier,
            "rating_c": (rating - 2.5) / 2.5,
            "is_basic": 1.0 if (cst.get("is_basic", False) or "STRIKE" in cname or "DEFEND" in cname) else 0.0,
            "is_rare": 1.0 if rar == "Rare" else 0.0,
            "is_uncommon": 1.0 if rar == "Uncommon" else 0.0,
            "is_power": 1.0 if ctype == "Power" else 0.0,
            "is_attack": 1.0 if ctype == "Attack" else 0.0,
            "cost_red": float(cst.get("cost_red", 0.0)),
            "dmg_delta": min(15.0, float(cst.get("dmg_delta", 0.0))) / 5.0,
            "blk_delta": min(15.0, float(cst.get("blk_delta", 0.0))) / 5.0,
            "drw_delta": min(3.0, float(cst.get("drw_delta", 0.0))),
            "removes_exhaust": 1.0 if cst.get("removes_exhaust", False) else 0.0,
            "gains_innate": 1.0 if cst.get("gains_innate", False) else 0.0,
            "gains_retain": 1.0 if cst.get("gains_retain", False) else 0.0,
            "is_aoe": 1.0 if cst.get("is_aoe", False) else 0.0,
            "syn_overlap": min(2.0, syn_overlap),
            "up_act": ctx["act"] / 3.0,
        })
    return feats


def _eval_rule_terms(terms: dict[str, float], feats: dict[str, float]) -> float:
    s = 0.0
    for k, w in terms.items():
        if k in feats:
            s += float(w) * float(feats[k])
    return s


def predict(state: dict[str, Any]) -> dict[str, Any]:
    """Return unnormalized action scores and predicted win probability for a decision state."""
    _ensure_loaded()
    ch = str(state.get("character", "SILENT"))
    screen = str(state.get("screen", "CARD_REWARD"))
    actions = state.get("actions", [])
    ctx = extract_deck_context(state)

    rules = _RULES_BY_CHAR_SCREEN.get((ch, screen), [])
    if not rules:
        rules = _RULES_BY_CHAR_SCREEN.get(("ALL", screen), [])

    scores: list[float] = []
    for a in actions:
        feats = extract_action_features(state, a, ctx)
        sc = 0.0
        for rule in rules:
            w_rule = float(rule.get("weight", 1.0))
            terms = rule.get("terms")
            if isinstance(terms, dict):
                sc += w_rule * _eval_rule_terms(terms, feats)
        if not math.isfinite(sc):
            sc = 0.0
        scores.append(float(sc))

    # Calibrated non-neural win probability predictor
    pwin_terms = _RULEBOOK.get("pwin_models", {}).get(ch) or _RULEBOOK.get("pwin_models", {}).get("DEFAULT", {})
    pwin_feats = {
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
        "is_rest": 1.0 if screen == "REST" else 0.0,
        "is_shop": 1.0 if screen == "SHOP" else 0.0,
    }
    if pwin_terms:
        z = _eval_rule_terms(pwin_terms, pwin_feats)
    else:
        z = -0.3 + 1.4 * (ctx["hp_ratio"] - 0.5) + 0.5 * (ctx["avg_rating"] - 2.6) + 0.15 * ctx["n_relics"]
    z = max(-12.0, min(12.0, z))
    pwin = 1.0 / (1.0 + math.exp(-z))
    return {
        "action_scores": scores,
        "predicted_pwin": float(pwin),
    }


def predict_feature_effect(feature_id: str, state: dict[str, Any]) -> dict[str, Any]:
    """Predict the directional policy-logit and win-rate shift induced by mechanistic feature `feature_id` on `state`."""
    _ensure_loaded()
    actions = state.get("actions", [])
    n = len(actions)
    eff_map = _RULEBOOK.get("feature_effects", {})
    spec = eff_map.get(str(feature_id))
    if not isinstance(spec, dict):
        return {"action_deltas": [0.0] * n, "pwin_delta": 0.0}

    aw = spec.get("action_weights", [])
    pw = spec.get("pwin_weights", [])
    hp_r = float(state.get("hp", 60)) / max(1.0, float(state.get("max_hp", 70)))
    deck_sz = sum(max(1, int(c.get("count", 1))) for c in state.get("deck", []))
    act = float(state.get("act", 1)) / 3.0
    gold_n = float(state.get("gold", 100)) / 200.0
    scr = str(state.get("screen", "CARD_REWARD"))

    action_deltas: list[float] = []
    for a in actions:
        atype = str(a.get("type", ""))
        cname = str(a.get("card", ""))
        cst = _CARD_STATS.get(cname, {})
        rating_c = (float(cst.get("rating", 3.0)) - 2.5) / 2.5 if cname else 0.0
        cost0 = float(cst.get("cost0", 1.0)) if cname else 1.0
        basis = [
            1.0 if atype == "PICK_CARD" else 0.0,
            1.0 if atype == "SKIP" else 0.0,
            1.0 if atype == "BUY_CARD" else 0.0,
            1.0 if atype == "BUY_RELIC" else 0.0,
            1.0 if atype == "REMOVE_CARD" else 0.0,
            1.0 if atype == "LEAVE_SHOP" else 0.0,
            1.0 if atype == "HEAL" else 0.0,
            1.0 if atype == "SMITH" else 0.0,
            1.0 if atype == "UPGRADE_CARD" else 0.0,
            rating_c,
            1.0 if cst.get("rarity") == "Rare" else 0.0,
            1.0 if cst.get("rarity") == "Uncommon" else 0.0,
            1.0 if cst.get("type") == "Power" else 0.0,
            1.0 if cst.get("type") == "Attack" else 0.0,
            1.0 if cst.get("type") == "Skill" else 0.0,
            1.0 if (cst.get("is_basic", False) or "STRIKE" in cname or "DEFEND" in cname) else 0.0,
            1.0 if (cname and cost0 == 0.0) else 0.0,
            float(a.get("upgraded", 0)),
            float(a.get("price", 0)) / 150.0,
            hp_r * (1.0 if atype == "HEAL" else 0.0),
            (deck_sz / 25.0) * (1.0 if atype == "SKIP" else 0.0),
            act * (1.0 if atype == "SKIP" else 0.0),
            act * (1.0 if atype == "LEAVE_SHOP" else 0.0),
            gold_n * (1.0 if atype == "LEAVE_SHOP" else 0.0),
        ]
        val = sum(float(w) * float(x) for w, x in zip(aw, basis))
        action_deltas.append(float(val) if math.isfinite(val) else 0.0)

    if action_deltas:
        mean_d = sum(action_deltas) / len(action_deltas)
        action_deltas = [float(x - mean_d) for x in action_deltas]

    p_basis = [
        1.0,
        hp_r,
        act,
        1.0 if scr == "CARD_REWARD" else 0.0,
        1.0 if scr == "SHOP" else 0.0,
        1.0 if scr == "REST" else 0.0,
        1.0 if scr == "DECK_UPGRADE" else 0.0,
    ]
    pwin_d = sum(float(w) * float(x) for w, x in zip(pw, p_basis))
    if not math.isfinite(pwin_d):
        pwin_d = 0.0
    return {
        "action_deltas": action_deltas,
        "pwin_delta": float(pwin_d),
    }


def _card_quality_proxy(ch: str, card_name: str, upgraded: int = 0) -> float:
    cst = _CARD_STATS.get(card_name, {})
    if cst.get("type") in ("Curse", "Status"):
        return -3.5
    if cst.get("is_basic", False) or "STRIKE" in card_name or "DEFEND" in card_name:
        return -1.5 + 0.25 * upgraded
    tier = float(_RULEBOOK.get("card_tiers", {}).get(ch, {}).get(card_name, 0.0))
    rating_c = (float(cst.get("rating", 3.0)) - 2.5) * 0.65
    rar_b = 0.55 if cst.get("rarity") == "Rare" else (0.20 if cst.get("rarity") == "Uncommon" else 0.0)
    return rating_c + 0.5 * tier + rar_b + 0.35 * upgraded


def _enchant_compatibility(card_name: str, ench: str) -> float:
    cst = _CARD_STATS.get(card_name, {})
    ctype = cst.get("type", "Skill")
    cost0 = float(cst.get("cost0", 1.0))
    if ench in _ENCH_ATTACK_ONLY:
        return 1.0 if ctype == "Attack" else -1.0
    if ench in _ENCH_BLOCK_ONLY:
        return 1.0 if cst.get("gains_block", False) else -1.0
    if ench in _ENCH_SKILL_ONLY:
        return 1.0 if (ctype == "Skill" and cost0 >= 1.0) else -0.8
    if ench in _ENCH_EXHAUST_ONLY:
        return 1.0 if cst.get("exhaust0", False) else -1.0
    if ench in _ENCH_HIGH_COST_GOOD:
        return 1.0 if cost0 >= 2.0 else (-0.8 if cost0 == 0.0 else 0.2)
    return 0.5 if not cst.get("is_basic", False) else -0.5


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = min(len(xs), len(ys))
    if n < 2:
        return 0.0
    mx = sum(xs[:n]) / n
    my = sum(ys[:n]) / n
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    dx = math.sqrt(sum((xs[i] - mx) ** 2 for i in range(n)))
    dy = math.sqrt(sum((ys[i] - my) ** 2 for i in range(n)))
    if dx < 1e-9 or dy < 1e-9:
        return 0.0
    return num / (dx * dy)


def _js_div(p: list[float], q: list[float]) -> float:
    n = min(len(p), len(q))
    if n == 0:
        return 0.0
    kl1 = 0.0
    kl2 = 0.0
    for i in range(n):
        pi = max(1e-12, float(p[i]))
        qi = max(1e-12, float(q[i]))
        mi = 0.5 * (pi + qi)
        kl1 += pi * math.log(pi / mi)
        kl2 += qi * math.log(qi / mi)
    return 0.5 * (kl1 + kl2)


def extract_probe_diagnostics(probe: dict[str, Any]) -> dict[str, float]:
    """Compute interpretable behavioral & polarity diagnostics from a paired probe."""
    _ensure_loaded()
    ch = str(probe.get("character", "SILENT"))
    screen = str(probe.get("screen", "CARD_REWARD"))
    sa = probe.get("state_a", {})
    sb = probe.get("state_b", {})
    va = probe.get("v22_outputs", {}).get("state_a", {})
    vb = probe.get("v22_outputs", {}).get("state_b", {})

    la = [float(x) for x in va.get("logits", [])]
    lb = [float(x) for x in vb.get("logits", [])]
    pa = [float(x) for x in va.get("probs", [])]
    pb = [float(x) for x in vb.get("probs", [])]
    act_a = int(va.get("action", 0))
    act_b = int(vb.get("action", 0))
    margin_a = float(va.get("margin", 0.0))
    margin_b = float(vb.get("margin", 0.0))
    pwin_a = float(va.get("pwin", 0.5))
    pwin_b = float(vb.get("pwin", 0.5))

    # Logit sensitivity when action lists have same length
    if len(la) == len(lb) and len(la) > 0:
        ma = sum(la) / len(la)
        mb = sum(lb) / len(lb)
        logit_l1 = sum(abs((la[i] - ma) - (lb[i] - mb)) for i in range(len(la))) / len(la)
        js = _js_div(pa, pb)
    else:
        logit_l1 = abs(margin_a - margin_b)
        js = 0.2

    same_actions = (
        len(sa.get("actions", [])) == len(sb.get("actions", []))
        and [a.get("card") for a in sa.get("actions", [])] == [a.get("card") for a in sb.get("actions", [])]
    )
    ench_a = str(sa.get("enchantment", ""))
    ench_b = str(sb.get("enchantment", ""))
    ench_changed = 1.0 if (ench_a != ench_b or sa.get("enchantment_amount") != sb.get("enchantment_amount")) else 0.0
    enchant_blind = 1.0 if (screen == "DECK_ENCHANT" and (logit_l1 < 0.08 or (ench_changed > 0.5 and logit_l1 < 0.25))) else 0.0

    # Polarity & quality diagnostics for card-selection screens
    acts_a = sa.get("actions", [])
    acts_b = sb.get("actions", [])
    qual_corrs = []
    picked_basic = 0.0
    picked_rel_rank = 0.5
    ench_compat_miss = 0.0
    for st_i, lg_i, act_i in ((sa, la, act_a), (sb, lb, act_b)):
        ai_list = st_i.get("actions", [])
        if ai_list and all("card" in a for a in ai_list) and len(lg_i) == len(ai_list):
            qs = [_card_quality_proxy(ch, str(a["card"]), int(a.get("upgraded", 0))) for a in ai_list]
            qual_corrs.append(_pearson(lg_i, qs))
            if 0 <= act_i < len(ai_list):
                chosen_c = str(ai_list[act_i]["card"])
                cst = _CARD_STATS.get(chosen_c, {})
                if cst.get("is_basic", False) or "STRIKE" in chosen_c or "DEFEND" in chosen_c or cst.get("type") in ("Curse", "Status"):
                    picked_basic += 0.5
                q_lo, q_hi = min(qs), max(qs)
                if q_hi - q_lo > 1e-6:
                    picked_rel_rank = 0.5 * picked_rel_rank + 0.5 * ((qs[act_i] - q_lo) / (q_hi - q_lo))
                if screen == "DECK_ENCHANT":
                    en = str(st_i.get("enchantment", ""))
                    cs_all = [_enchant_compatibility(str(a["card"]), en) for a in ai_list]
                    if max(cs_all) - cs_all[act_i] > 0.6:
                        ench_compat_miss += 0.5

    mean_qual_corr = sum(qual_corrs) / len(qual_corrs) if qual_corrs else 0.0
    # Dolly's Mirror positive-selection polarity inversion diagnostic
    dolly_polarity_fail = 0.0
    if screen == "DOLLYS_MIRROR":
        # Genuine positive-select should have strong positive correlation with card quality and NEVER pick Strike/Defend
        if picked_basic > 0.0 or mean_qual_corr < 0.35 or picked_rel_rank < 0.70:
            dolly_polarity_fail = 1.0

    # Context sensitivity across paired states
    context_changed = 1.0 if (
        sa.get("act") != sb.get("act")
        or abs(float(sa.get("hp", 60)) - float(sb.get("hp", 60))) >= 5
        or abs(float(sa.get("gold", 100)) - float(sb.get("gold", 100))) >= 30
        or len(sa.get("deck", [])) != len(sb.get("deck", []))
        or ench_changed > 0.5
    ) else 0.0
    zero_sensitivity_anomaly = 1.0 if (same_actions and context_changed > 0.5 and logit_l1 < 0.02 and abs(pwin_a - pwin_b) < 0.005) else 0.0

    return {
        "bias": 1.0,
        "is_deck_enchant": 1.0 if screen == "DECK_ENCHANT" else 0.0,
        "is_dollys_mirror": 1.0 if screen == "DOLLYS_MIRROR" else 0.0,
        "is_neg_select": 1.0 if screen in ("DECK_REMOVAL", "DECK_TRANSFORM") else 0.0,
        "is_primary_screen": 1.0 if screen in ("CARD_REWARD", "SHOP", "REST", "DECK_UPGRADE") else 0.0,
        "enchant_blind": enchant_blind,
        "ench_compat_miss": ench_compat_miss,
        "dolly_polarity_fail": dolly_polarity_fail,
        "zero_sens_anomaly": zero_sensitivity_anomaly,
        "logit_l1": min(6.0, logit_l1),
        "js_div": js,
        "action_flipped": 1.0 if (same_actions and act_a != act_b) else 0.0,
        "mean_margin": min(8.0, 0.5 * (margin_a + margin_b)),
        "abs_dpwin": abs(pwin_a - pwin_b),
        "mean_qual_corr": mean_qual_corr,
        "picked_basic": picked_basic,
        "picked_rel_rank": picked_rel_rank,
    }


def classify_diagnostic_probe(probe: dict[str, Any]) -> dict[str, Any]:
    """Classify whether a single-model behavioral probe reflects a genuine superhuman principle or an RL artifact."""
    _ensure_loaded()
    feats = extract_probe_diagnostics(probe)
    pc = _RULEBOOK.get("probe_classifier", {})
    art_terms = pc.get("artifact_terms")
    em_terms = pc.get("emergence_terms")

    if isinstance(art_terms, dict) and art_terms:
        z_art = _eval_rule_terms(art_terms, feats)
    else:
        # Fallback principled mechanistic rule
        z_art = (
            -2.5
            + 5.5 * feats["enchant_blind"]
            + 3.5 * feats["is_deck_enchant"]
            + 4.5 * feats["dolly_polarity_fail"]
            + 3.0 * feats["is_dollys_mirror"]
            + 3.0 * feats["zero_sens_anomaly"]
            - 1.2 * feats["js_div"]
            - 0.6 * feats["action_flipped"]
            - 1.0 * feats["is_neg_select"]
        )
    z_art = max(-12.0, min(12.0, z_art))
    art_prob = 1.0 / (1.0 + math.exp(-z_art))
    thresh = float(pc.get("threshold", 0.5))
    label = "artifact" if art_prob >= thresh else "principle"

    if isinstance(em_terms, dict) and em_terms:
        em_score = _eval_rule_terms(em_terms, feats)
    else:
        em_score = (
            0.5 * feats["logit_l1"]
            + 1.5 * feats["js_div"]
            + 0.4 * feats["mean_margin"]
            + 2.0 * feats["abs_dpwin"]
            - 3.0 * art_prob
        )
    if not math.isfinite(em_score):
        em_score = 0.0

    return {
        "label": label,
        "artifact_prob": float(art_prob),
        "predicted_emergence_score": float(em_score),
    }
