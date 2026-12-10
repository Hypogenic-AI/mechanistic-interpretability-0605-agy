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
    "LEES_WAFFLE", "LIZARD_TAIL", "MANGO", "PEAR", "STRAWBERRY", "PLANISPHERE",
    "BOOK_OF_FIVE_RINGS", "BOOK_REPAIR_KNIFE", "DEMON_TONGUE", "DRAGON_FRUIT",
    "FAKE_BLOOD_VIAL", "FAKE_LEES_WAFFLE", "FAKE_MANGO",
})
_STRIKE_RELICS = frozenset({"STRIKE_DUMMY", "FAKE_STRIKE_DUMMY", "GHOST_SEED"})
_SMITH_RELICS = frozenset({"MOLTEN_EGG", "TOXIC_EGG", "FROZEN_EGG", "DREAM_CATCHER", "SHOVEL", "GIRYA", "PEACE_PIPE"})
_GOLD_RELICS = frozenset({"MEMBERSHIP_CARD", "COURIER", "SMILING_MASK", "GOLDEN_IDOL", "OLD_COIN", "MAW_BANK"})
_STD_VAR_NAMES = frozenset({"Damage", "CalculationBase", "CalculatedDamage", "Block", "CalculatedBlock", "Cards", "Draw"})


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
            txt1 = str(r1.get("text") or "")
            kws0 = set(str(k) for k in (r0.get("keywords") or ()))
            kws1 = set(str(k) for k in (r1.get("keywords") or ()))
            tags = [tag for tag, pat in _ARCHETYPE_PATTERNS.items() if pat.search(txt) or pat.search(cname)]

            # Normalized sum of relative numeric increases across all non-Damage/Block/Draw vars
            v0 = r0.get("vars") if isinstance(r0.get("vars"), dict) else {}
            v1 = r1.get("vars") if isinstance(r1.get("vars"), dict) else {}
            magic_delta = 0.0
            for vk, d1 in v1.items():
                if vk in _STD_VAR_NAMES or not isinstance(d1, dict):
                    continue
                b1 = d1.get("base")
                if not isinstance(b1, (int, float)):
                    continue
                d0 = v0.get(vk)
                b0 = float(d0.get("base", 0.0)) if isinstance(d0, dict) and isinstance(d0.get("base"), (int, float)) else 0.0
                if float(b1) > b0:
                    magic_delta += min(1.5, (float(b1) - b0) / max(1.0, abs(b0)))
            costs_x = bool(r0.get("costs_x", False))
            eff_cost = 1.0 if costs_x else max(0.5, cost0)
            dmg_per_e = dmg0 / eff_cost if dmg0 > 0.0 else 0.0
            blk_per_e = blk0 / eff_cost if blk0 > 0.0 else 0.0

            _CARD_STATS[cname] = {
                "rarity": str(r0.get("rarity", "Common")),
                "type": str(r0.get("type", "Skill")),
                "cost0": cost0,
                "cost1": cost1,
                "cost_red": max(0.0, cost0 - cost1),
                "costs_x": costs_x,
                "gains_block": bool(r0.get("gains_block", False) or blk0 > 0),
                "is_aoe": str(r0.get("target_type", "")) == "AllEnemies",
                "is_basic": bool(r0.get("is_basic_strike_or_defend", False) or r0.get("rarity") == "Basic"),
                "dmg0": dmg0,
                "dmg_delta": max(0.0, dmg1 - dmg0),
                "blk0": blk0,
                "blk_delta": max(0.0, blk1 - blk0),
                "drw0": drw0,
                "drw_delta": max(0.0, drw1 - drw0),
                "magic_var_delta": min(3.0, magic_delta),
                "dmg_per_e": min(25.0, dmg_per_e),
                "blk_per_e": min(25.0, blk_per_e),
                "desc_changed": bool(txt1 and txt1 != txt),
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
            rtxt = str(rec.get("text") or "").lower()
            _RELIC_STATS[rname] = {
                "rarity": str(rec.get("rarity", "Common")),
                "merchant_cost": float(mc) if isinstance(mc, (int, float)) and mc < 10000 else 175.0,
                "is_heal_relic": bool(rname in _HEAL_RELICS or "heal" in rtxt or "max hp" in rtxt),
                "is_strike_relic": bool(rname in _STRIKE_RELICS or "strike" in rtxt),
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
    n_block = 0
    n_draw = 0
    n_energy = 0
    n_aoe = 0
    n_low_tier = 0
    cost_sum = 0.0
    rating_sum = 0.0
    tier_sum = 0.0
    card_counts: dict[str, int] = {}
    tag_counts: dict[str, int] = {}
    upg_card_set: set[str] = set()
    card_tiers = _RULEBOOK.get("card_tiers", {}).get(ch, {})
    up_tiers = _RULEBOOK.get("upgrade_tiers", {}).get(ch, {})
    relic_tiers = _RULEBOOK.get("relic_tiers", {}).get(ch, {})
    has_card_tiers = bool(card_tiers)
    best_unupg_val = -2.0
    best_unupg_tier = -2.0

    for entry in deck:
        cname = str(entry.get("card", ""))
        cnt = max(1, int(entry.get("count", 1)))
        up = int(entry.get("upgraded", 0))
        st = _CARD_STATS.get(cname, {})
        deck_size += cnt
        card_counts[cname] = card_counts.get(cname, 0) + cnt
        ctype = st.get("type", "Skill")
        is_basic = bool(st.get("is_basic", False) or "STRIKE" in cname or "DEFEND" in cname)
        is_curse = ctype in ("Curse", "Status")
        if ctype == "Attack":
            n_atk += cnt
        elif ctype == "Skill":
            n_skl += cnt
        elif ctype == "Power":
            n_pwr += cnt
        elif is_curse:
            n_curse += cnt
        if is_basic:
            n_basic += cnt
        if "STRIKE" in cname:
            n_strike += cnt
        if "DEFEND" in cname:
            n_defend += cnt
        if st.get("gains_block", False):
            n_block += cnt
        tags = st.get("tags", ())
        if "draw" in tags or float(st.get("drw0", 0.0)) > 0.0:
            n_draw += cnt
        if "energy" in tags:
            n_energy += cnt
        if st.get("is_aoe", False):
            n_aoe += cnt

        if has_card_tiers:
            if is_curse:
                ct_val = -1.2
            elif is_basic:
                ct_val = -0.8
            else:
                ct_val = float(card_tiers.get(cname, 0.0))
                if up > 0:
                    ct_val += 0.35 * float(up_tiers.get(cname, 0.0))
            tier_sum += ct_val * cnt
            if is_curse or is_basic or ct_val < -0.5:
                n_low_tier += cnt
        else:
            if is_curse or is_basic:
                n_low_tier += cnt

        if up > 0:
            n_upg += cnt
            upg_card_set.add(cname)
        else:
            if not is_basic and not is_curse:
                uval = float(up_tiers.get(cname, (st.get("rating", 3.0) - 2.5) * 0.5 + st.get("cost_red", 0.0)))
                if uval > best_unupg_val:
                    best_unupg_val = uval
                if up_tiers:
                    ut_v = float(up_tiers.get(cname, 0.0))
                    if ut_v > best_unupg_tier:
                        best_unupg_tier = ut_v
                if st.get("rating", 3.0) >= 3.0:
                    n_unupg_good += cnt
        cost_sum += float(st.get("cost1" if up > 0 else "cost0", 1.0)) * cnt
        rating_sum += float(st.get("rating", 3.0)) * cnt
        for tg in tags:
            tag_counts[tg] = tag_counts.get(tg, 0) + cnt

    ds = max(1, deck_size)
    relic_set = set(relics)
    deck_relic_tier_sum = sum(float(relic_tiers.get(r, 0.0)) for r in relics) if relic_tiers else 0.0

    # State-level offer summary for SKIP / SHOP budget interactions
    actions = state.get("actions", [])
    max_offer_tier = -10.0
    has_card_offer = False
    shop_rem_price = 0.0
    for a in actions:
        at = str(a.get("type", ""))
        if at in ("PICK_CARD", "BUY_CARD") and "card" in a:
            cn = str(a.get("card", ""))
            a_up = float(a.get("upgraded", 0))
            t_val = float(card_tiers.get(cn, 0.0)) + 0.4 * a_up * float(up_tiers.get(cn, 0.0))
            if t_val > max_offer_tier:
                max_offer_tier = t_val
            has_card_offer = True
        elif at == "REMOVE_CARD":
            shop_rem_price = float(a.get("price", 0.0))
    if not has_card_offer:
        max_offer_tier = 0.0

    heal_eff_frac = min(max(0.0, max_hp - hp), 0.30 * max_hp) / max_hp
    return {
        "act": float(act),
        "floor": float(floor),
        "act_floor": float(act_floor),
        "boss_proximity": float(act_floor) / 17.0,
        "hp_ratio": hp_ratio,
        "missing_hp_frac": 1.0 - hp_ratio,
        "heal_eff_frac": heal_eff_frac,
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
        "best_unupg_tier": best_unupg_tier if best_unupg_tier > -1.5 else 0.0,
        "avg_cost": cost_sum / ds,
        "avg_rating": rating_sum / ds,
        "deck_mean_tier": (tier_sum / ds) if has_card_tiers else 0.0,
        "deck_relic_tier_sum": deck_relic_tier_sum / 5.0,
        "deck_block_frac": float(n_block) / ds,
        "deck_draw_frac": float(n_draw) / ds,
        "deck_energy_frac": float(n_energy) / ds,
        "deck_aoe_cnt": float(n_aoe),
        "deck_low_tier_cnt": float(n_low_tier),
        "upg_card_set": upg_card_set,
        "max_offer_tier": max_offer_tier,
        "shop_rem_price": shop_rem_price,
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
    card_act_tiers = _RULEBOOK.get("card_act_tiers", {}).get(ch, {})
    up_act_tiers = _RULEBOOK.get("upgrade_act_tiers", {}).get(ch, {})

    rating = float(cst.get("rating", 3.0)) if cname else 0.0
    rar = cst.get("rarity", "")
    ctype = cst.get("type", "")
    cost = float(cst.get("cost1" if up > 0 else "cost0", 1.0)) if cname else 0.0
    dup_cnt = float(ctx["card_counts"].get(cname, 0)) if cname else 0.0
    already_upg_copy = 1.0 if (cname and cname in ctx.get("upg_card_set", ())) else 0.0
    tags = cst.get("tags", ())
    has_draw_flag = 1.0 if ("draw" in tags or float(cst.get("drw0", 0.0)) > 0.0) else 0.0
    has_energy_flag = 1.0 if ("energy" in tags) else 0.0

    # Archetype synergy overlap between offered card and current deck
    syn_overlap = 0.0
    if cname:
        for tg in tags:
            if tg not in ("draw", "energy", "weak_vuln"):
                syn_overlap += min(4.0, float(ctx["tag_counts"].get(tg, 0))) / 4.0

    c_tier = float(card_tiers.get(cname, 0.0)) if cname else 0.0
    u_tier = float(up_tiers.get(cname, 0.0)) if cname else 0.0
    sc_tier = float(shop_card_tiers.get(cname, c_tier)) if cname else 0.0
    r_tier = float(relic_tiers.get(rname, 0.0)) if rname else 0.0
    c_act_slope = float(card_act_tiers.get(cname, 0.0)) * (ctx["act"] - 2.0) if cname else 0.0
    u_act_slope = float(up_act_tiers.get(cname, 0.0)) * (ctx["act"] - 2.0) if cname else 0.0

    dmg_delta_n = min(15.0, float(cst.get("dmg_delta", 0.0))) / 5.0
    blk_delta_n = min(15.0, float(cst.get("blk_delta", 0.0))) / 5.0
    drw_delta_n = min(3.0, float(cst.get("drw_delta", 0.0)))
    magic_delta_n = min(3.0, float(cst.get("magic_var_delta", 0.0)))
    var_delta_total = dmg_delta_n + blk_delta_n + drw_delta_n + magic_delta_n

    gold = max(1.0, ctx["gold"])
    price_frac = price / gold if price > 0 else 0.0
    rem_gold = max(0.0, gold - price) / 200.0
    shop_rem_price = float(ctx.get("shop_rem_price", 0.0))
    afford_remove_after = 1.0 if (shop_rem_price > 0.0 and (gold - price) >= shop_rem_price) else 0.0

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
                "card_act_slope": c_act_slope,
                "rating_c": (rating - 2.5) / 2.5,
                "upgraded": up,
                "upgraded_u_tier": up * u_tier,
                "upgraded_cost_red": up * float(cst.get("cost_red", 0.0)),
                "upgraded_var_delta": up * var_delta_total,
                "is_rare": 1.0 if rar == "Rare" else 0.0,
                "is_uncommon": 1.0 if rar == "Uncommon" else 0.0,
                "is_attack": 1.0 if ctype == "Attack" else 0.0,
                "is_skill": 1.0 if ctype == "Skill" else 0.0,
                "is_power": 1.0 if ctype == "Power" else 0.0,
                "atk_act1": (1.0 if ctype == "Attack" else 0.0) * (1.0 if ctx["act"] <= 1.5 else 0.0),
                "atk_act3": (1.0 if ctype == "Attack" else 0.0) * (1.0 if ctx["act"] >= 2.5 else 0.0),
                "is_0cost": 1.0 if (cost == 0.0 and not cst.get("costs_x", False)) else 0.0,
                "high_cost": max(0.0, cost - 1.0),
                "high_cost_3e": max(0.0, cost - 1.0) * (1.0 if ctx["max_energy"] <= 3.0 else 0.0),
                "gains_block": 1.0 if cst.get("gains_block", False) else 0.0,
                "gains_block_lowhp": (1.0 if cst.get("gains_block", False) else 0.0) * ctx["low_hp_hinge"],
                "block_need": (1.0 if cst.get("gains_block", False) else 0.0) * max(0.0, 0.35 - ctx["deck_block_frac"]),
                "is_aoe": 1.0 if cst.get("is_aoe", False) else 0.0,
                "aoe_need": (1.0 if cst.get("is_aoe", False) else 0.0) * (1.0 if ctx["deck_aoe_cnt"] < 1.5 else 0.0),
                "has_draw": has_draw_flag,
                "draw_need": has_draw_flag * max(0.0, 0.25 - ctx["deck_draw_frac"]),
                "has_energy": has_energy_flag,
                "energy_need": has_energy_flag * max(0.0, 0.15 - ctx["deck_energy_frac"]),
                "dmg_per_e": float(cst.get("dmg_per_e", 0.0)) / 10.0,
                "blk_per_e": float(cst.get("blk_per_e", 0.0)) / 10.0,
                "dup_cnt": min(3.0, dup_cnt),
                "dup_power": min(2.0, dup_cnt) * (1.0 if ctype == "Power" else 0.0),
                "already_upg_copy": already_upg_copy,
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
                "skip_deck_tier": ctx["deck_mean_tier"],
                "skip_max_offer_weak": max(0.0, 0.5 - ctx["max_offer_tier"]),
                "skip_upg_frac": ctx["upg_frac"],
                "skip_basic_frac": ctx["basic_frac"],
            })
    elif screen == "SHOP":
        if atype == "BUY_CARD":
            feats.update({
                "is_buy_card": 1.0,
                "card_tier": c_tier,
                "shop_card_tier": sc_tier,
                "card_act_slope": c_act_slope,
                "rating_c": (rating - 2.5) / 2.5,
                "upgraded": up,
                "upgraded_u_tier": up * u_tier,
                "upgraded_cost_red": up * float(cst.get("cost_red", 0.0)),
                "upgraded_var_delta": up * var_delta_total,
                "is_rare": 1.0 if rar == "Rare" else 0.0,
                "is_uncommon": 1.0 if rar == "Uncommon" else 0.0,
                "is_power": 1.0 if ctype == "Power" else 0.0,
                "is_0cost": 1.0 if (cost == 0.0 and not cst.get("costs_x", False)) else 0.0,
                "high_cost_3e": max(0.0, cost - 1.0) * (1.0 if ctx["max_energy"] <= 3.0 else 0.0),
                "gains_block_lowhp": (1.0 if cst.get("gains_block", False) else 0.0) * ctx["low_hp_hinge"],
                "has_draw": has_draw_flag,
                "dup_cnt": min(3.0, dup_cnt),
                "already_upg_copy": already_upg_copy,
                "syn_overlap": min(2.0, syn_overlap),
                "price_norm": price / 100.0,
                "price_frac": price_frac,
                "rem_gold": rem_gold,
                "afford_remove_after": afford_remove_after,
                "buy_card_act": ctx["act"] / 3.0,
                "buy_card_bloat": ctx["deck_bloat"],
            })
        elif atype == "BUY_RELIC":
            rrar = rst.get("rarity", "Common")
            feats.update({
                "is_buy_relic": 1.0,
                "relic_tier": r_tier,
                "relic_tier_act": r_tier * (ctx["act"] - 2.0),
                "relic_rare": 1.0 if rrar in ("Rare", "Shop") else 0.0,
                "relic_uncommon": 1.0 if rrar == "Uncommon" else 0.0,
                "relic_price_norm": price / 150.0,
                "relic_price_frac": price_frac,
                "relic_rem_gold": rem_gold,
                "relic_afford_rem": afford_remove_after,
                "relic_act": ctx["act"] / 3.0,
                "relic_n_owned": ctx["n_relics"] / 10.0,
                "relic_low_hp": (1.0 if rst.get("is_heal_relic", False) else 0.0) * ctx["low_hp_hinge"],
                "relic_strike_cnt": (1.0 if rst.get("is_strike_relic", False) else 0.0) * (ctx["n_strike"] / 5.0),
            })
        elif atype == "REMOVE_CARD":
            feats.update({
                "is_remove": 1.0,
                "rem_price_norm": price / 100.0,
                "rem_price_frac": price_frac,
                "rem_cheap_hinge": max(0.0, 100.0 - price) / 50.0,
                "rem_n_basic": ctx["n_basic"] / 8.0,
                "rem_n_curse": min(3.0, ctx["n_curse"]),
                "rem_low_tier_cnt": min(10.0, ctx["deck_low_tier_cnt"]) / 8.0,
                "rem_deck_tier": ctx["deck_mean_tier"],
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
                "leave_late_act3": 1.0 if ctx["floor"] >= 44.0 else 0.0,
                "leave_bloat": ctx["deck_bloat"],
                "leave_deck_tier": ctx["deck_mean_tier"],
                "leave_hp": ctx["hp_ratio"],
            })
    elif screen == "REST":
        if atype == "HEAL":
            feats.update({
                "is_heal": 1.0,
                "heal_hp_ratio": ctx["hp_ratio"],
                "heal_hp_sq": ctx["hp_ratio"] * ctx["hp_ratio"],
                "heal_eff_frac": ctx["heal_eff_frac"],
                "heal_low_hinge": ctx["low_hp_hinge"],
                "heal_vlow_hinge": ctx["very_low_hp"],
                "heal_high_hinge": ctx["high_hp_hinge"],
                "heal_act": ctx["act"] / 3.0,
                "heal_act_x_hp": (ctx["act"] / 3.0) * ctx["hp_ratio"],
                "heal_boss_prox": ctx["boss_proximity"],
                "heal_boss_lowhp": ctx["boss_proximity"] * ctx["low_hp_hinge"],
                "heal_deck_tier": ctx["deck_mean_tier"],
                "heal_relic": ctx["has_heal_relic"],
                "heal_best_unupg": ctx["best_unupg_val"],
                "heal_n_unupg": min(8.0, ctx["n_unupg_good"]) / 8.0,
            })
        else:  # SMITH
            feats.update({
                "is_smith": 1.0,
                "smith_hp_ratio": ctx["hp_ratio"],
                "smith_best_unupg": ctx["best_unupg_val"],
                "smith_best_unupg_tier": ctx["best_unupg_tier"],
                "smith_n_unupg": min(8.0, ctx["n_unupg_good"]) / 8.0,
                "smith_act": ctx["act"] / 3.0,
                "smith_relic": ctx["has_smith_relic"],
            })
    elif screen == "DECK_UPGRADE":
        feats.update({
            "is_upgrade": 1.0,
            "up_tier": u_tier,
            "up_act_slope": u_act_slope,
            "card_tier": c_tier,
            "rating_c": (rating - 2.5) / 2.5,
            "is_basic": 1.0 if (cst.get("is_basic", False) or "STRIKE" in cname or "DEFEND" in cname) else 0.0,
            "is_rare": 1.0 if rar == "Rare" else 0.0,
            "is_uncommon": 1.0 if rar == "Uncommon" else 0.0,
            "is_power": 1.0 if ctype == "Power" else 0.0,
            "is_attack": 1.0 if ctype == "Attack" else 0.0,
            "is_skill": 1.0 if ctype == "Skill" else 0.0,
            "is_0cost": 1.0 if (cost == 0.0 and not cst.get("costs_x", False)) else 0.0,
            "high_cost": max(0.0, cost - 1.0),
            "gains_block": 1.0 if cst.get("gains_block", False) else 0.0,
            "has_draw": has_draw_flag,
            "has_energy": has_energy_flag,
            "cost_red": float(cst.get("cost_red", 0.0)),
            "cost_red_3e": float(cst.get("cost_red", 0.0)) * (1.0 if ctx["max_energy"] <= 3.0 else 0.0),
            "dmg_delta": dmg_delta_n,
            "blk_delta": blk_delta_n,
            "drw_delta": drw_delta_n,
            "magic_var_delta": magic_delta_n,
            "desc_changed": 1.0 if cst.get("desc_changed", False) else 0.0,
            "dmg_delta_act1": dmg_delta_n * (1.0 if ctx["act"] <= 1.5 else 0.0),
            "blk_delta_lowhp": blk_delta_n * ctx["low_hp_hinge"],
            "blk_delta_act3": blk_delta_n * (1.0 if ctx["act"] >= 2.5 else 0.0),
            "removes_exhaust": 1.0 if cst.get("removes_exhaust", False) else 0.0,
            "gains_innate": 1.0 if cst.get("gains_innate", False) else 0.0,
            "gains_retain": 1.0 if cst.get("gains_retain", False) else 0.0,
            "is_aoe": 1.0 if cst.get("is_aoe", False) else 0.0,
            "already_upg_copy": already_upg_copy,
            "dup_cnt": min(3.0, dup_cnt),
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


def extract_feature_effect_basis(state: dict[str, Any]) -> tuple[list[dict[str, float]], dict[str, float]]:
    """Build screen-separable named symbolic entity-, context-, and baseline-policy-conditioned
    basis dicts for `predict_feature_effect(feature_id, state)`.

    Pure Python stdlib, deterministic, reuses `predict(state)`, `extract_deck_context(state)`,
    and static catalog metadata without modifying `predict(state)`.
    """
    _ensure_loaded()
    ch = str(state.get("character", "SILENT"))
    scr = str(state.get("screen", "CARD_REWARD"))
    actions = state.get("actions", [])
    n = len(actions)

    ctx = extract_deck_context(state)
    base = predict(state)
    scores = [float(x) for x in base.get("action_scores", [0.0] * n)]
    pwin = max(1e-5, min(1.0 - 1e-5, float(base.get("predicted_pwin", 0.5))))
    pwin_sens = pwin * (1.0 - pwin)
    pwin_sens2 = pwin_sens * (1.0 - 2.0 * pwin)
    pwin_logit = math.log(pwin / (1.0 - pwin)) / 4.0

    if n > 0:
        s_mean = sum(scores) / n
        sc_c = [s - s_mean for s in scores]
        s_max = max(scores)
        s_min = min(scores)
        s_std = math.sqrt(sum(x * x for x in sc_c) / n)
        sc_norm = [x / max(0.25, s_std) for x in sc_c]
        ex = [math.exp(max(-40.0, s - s_max)) for s in scores]
        ex_sum = max(1e-12, sum(ex))
        probs = [e / ex_sum for e in ex]
        p_max = max(probs)
        top1_idx = max(range(n), key=lambda idx: scores[idx])
        bot1_idx = min(range(n), key=lambda idx: scores[idx])
        sorted_s = sorted(scores, reverse=True)
        top_margin = (sorted_s[0] - sorted_s[1]) if n >= 2 else 0.0
        # Normalized ordinal rank in [0, 1]
        order = sorted(range(n), key=lambda idx: scores[idx])
        ranks = [0.0] * n
        denom_r = max(1.0, float(n - 1))
        for pos, idx in enumerate(order):
            ranks[idx] = float(pos) / denom_r
    else:
        sc_c, sc_norm, probs, ranks = [], [], [], []
        s_max, s_min, p_max, top1_idx, bot1_idx, top_margin = 0.0, 0.0, 1.0, -1, -1, 0.0

    card_tiers = _RULEBOOK.get("card_tiers", {}).get(ch, {})
    shop_card_tiers = _RULEBOOK.get("shop_card_tiers", {}).get(ch, {})
    up_tiers = _RULEBOOK.get("upgrade_tiers", {}).get(ch, {})
    relic_tiers = _RULEBOOK.get("relic_tiers", {}).get(ch, {})
    card_act_tiers = _RULEBOOK.get("card_act_tiers", {}).get(ch, {})
    up_act_tiers = _RULEBOOK.get("upgrade_act_tiers", {}).get(ch, {})

    hp_r = ctx["hp_ratio"]
    low_hp = ctx["low_hp_hinge"]
    vlow_hp = ctx["very_low_hp"]
    high_hp = ctx["high_hp_hinge"]
    act_n = ctx["act"] / 3.0
    floor_n = ctx["floor"] / 51.0
    bprox = ctx["boss_proximity"]
    deck_sz_n = ctx["deck_size"] / 25.0
    gold = max(1.0, ctx["gold"])
    gold_n = ctx["gold_norm"]
    basic_f = ctx["basic_frac"]
    atk_f = ctx["atk_frac"]
    skl_f = ctx["skl_frac"]
    pwr_f = ctx["pwr_frac"]
    upg_f = ctx["upg_frac"]
    n_rel_n = ctx["n_relics"] / 10.0
    deck_tier = ctx["deck_mean_tier"]
    deck_rel_tier = ctx["deck_relic_tier_sum"]
    max_e_ex = max(0.0, ctx["max_energy"] - 3.0)
    max_offer = ctx["max_offer_tier"]

    # Within-state mean entity tier among same-type candidates for clean intra-type contrast
    pick_t_vals = [float(card_tiers.get(str(a.get("card", "")), 0.0)) for a in actions if a.get("type") == "PICK_CARD"]
    mean_pick_t = (sum(pick_t_vals) / len(pick_t_vals)) if pick_t_vals else 0.0
    buy_t_vals = [float(shop_card_tiers.get(str(a.get("card", "")), card_tiers.get(str(a.get("card", "")), 0.0))) for a in actions if a.get("type") == "BUY_CARD"]
    mean_buy_t = (sum(buy_t_vals) / len(buy_t_vals)) if buy_t_vals else 0.0
    up_t_vals = [float(up_tiers.get(str(a.get("card", "")), 0.0)) for a in actions if a.get("type") == "UPGRADE_CARD"]
    mean_up_t = (sum(up_t_vals) / len(up_t_vals)) if up_t_vals else 0.0

    action_basis: list[dict[str, float]] = []
    for i, a in enumerate(actions):
        atype = str(a.get("type", ""))
        cname = str(a.get("card", ""))
        rname = str(a.get("relic", ""))
        up = float(a.get("upgraded", 0))
        price = float(a.get("price", 0))
        price_frac = price / gold if price > 0.0 else 0.0
        rem_gold = max(0.0, gold - price) / 200.0

        cst = _CARD_STATS.get(cname, {})
        rst = _RELIC_STATS.get(rname, {})
        rating_c = (float(cst.get("rating", 3.0)) - 2.5) / 2.5 if cname else 0.0
        rar = str(cst.get("rarity", ""))
        ctype = str(cst.get("type", ""))
        cost = float(cst.get("cost1" if up > 0 else "cost0", 1.0)) if cname else 0.0
        is_0cost = 1.0 if (cname and cost == 0.0 and not cst.get("costs_x", False)) else 0.0
        high_cost = max(0.0, cost - 1.0) if cname else 0.0
        is_basic = 1.0 if (cname and (cst.get("is_basic", False) or "STRIKE" in cname or "DEFEND" in cname)) else 0.0
        is_rare = 1.0 if rar == "Rare" else 0.0
        is_uncommon = 1.0 if rar == "Uncommon" else 0.0
        is_atk = 1.0 if ctype == "Attack" else 0.0
        is_skl = 1.0 if ctype == "Skill" else 0.0
        is_pwr = 1.0 if ctype == "Power" else 0.0
        gains_blk = 1.0 if cst.get("gains_block", False) else 0.0
        is_aoe = 1.0 if cst.get("is_aoe", False) else 0.0
        tags = cst.get("tags", ())
        has_draw = 1.0 if ("draw" in tags or float(cst.get("drw0", 0.0)) > 0.0) else 0.0
        has_energy = 1.0 if ("energy" in tags) else 0.0
        is_exhaust = 1.0 if cst.get("exhaust0", False) else 0.0
        dmg0_n = min(30.0, float(cst.get("dmg0", 0.0))) / 15.0
        blk0_n = min(30.0, float(cst.get("blk0", 0.0))) / 15.0
        dup_cnt = min(3.0, float(ctx["card_counts"].get(cname, 0))) if cname else 0.0

        c_tier = float(card_tiers.get(cname, 0.0)) if cname else 0.0
        sc_tier = float(shop_card_tiers.get(cname, c_tier)) if cname else 0.0
        u_tier = float(up_tiers.get(cname, 0.0)) if cname else 0.0
        r_tier = float(relic_tiers.get(rname, 0.0)) if rname else 0.0
        c_act_sl = float(card_act_tiers.get(cname, 0.0)) * (ctx["act"] - 2.0) if cname else 0.0
        u_act_sl = float(up_act_tiers.get(cname, 0.0)) * (ctx["act"] - 2.0) if cname else 0.0

        si_c = sc_c[i]
        si_n = sc_norm[i]
        pi = probs[i]
        pi_sens = pi * (1.0 - pi)
        is_top1 = 1.0 if i == top1_idx else 0.0
        is_bot1 = 1.0 if i == bot1_idx else 0.0
        gap_top = max(-6.0, scores[i] - s_max) / 3.0
        gap_bot = min(6.0, scores[i] - s_min) / 3.0
        rk = ranks[i]

        f: dict[str, float] = {}

        if scr == "CARD_REWARD":
            f.update({
                "cr_sc": si_c,
                "cr_sc_n": si_n,
                "cr_prob": pi,
                "cr_psens": pi_sens,
                "cr_top1": is_top1,
                "cr_bot1": is_bot1,
                "cr_gap": gap_top,
                "cr_pos": max(0.0, si_c),
                "cr_neg": max(0.0, -si_c),
                "cr_rk": rk,
                "cr_sc_act": si_c * act_n,
                "cr_sc_hp": si_c * hp_r,
                "cr_sc_pw": si_c * pwin,
                "cr_sc_unc": si_c * (1.0 - p_max),
            })
            if atype == "PICK_CARD":
                f.update({
                    "cr_pick": 1.0,
                    "cr_ct": c_tier,
                    "cr_ct_rel": c_tier - mean_pick_t,
                    "cr_csl": c_act_sl,
                    "cr_rat": rating_c,
                    "cr_upg": up,
                    "cr_rare": is_rare,
                    "cr_unc": is_uncommon,
                    "cr_atk": is_atk,
                    "cr_skl": is_skl,
                    "cr_pwr": is_pwr,
                    "cr_0c": is_0cost,
                    "cr_hc": high_cost,
                    "cr_blk": gains_blk,
                    "cr_drw": has_draw,
                    "cr_eng": has_energy,
                    "cr_aoe": is_aoe,
                    "cr_exh": is_exhaust,
                    "cr_dmg0": dmg0_n,
                    "cr_blk0": blk0_n,
                    "cr_dup": dup_cnt,
                })
            else:  # SKIP
                f.update({
                    "cr_skip": 1.0,
                    "cr_sk_act": act_n,
                    "cr_sk_fl": floor_n,
                    "cr_sk_hp": hp_r,
                    "cr_sk_lhp": low_hp,
                    "cr_sk_dsz": deck_sz_n,
                    "cr_sk_bas": basic_f,
                    "cr_sk_atk": atk_f,
                    "cr_sk_skl": skl_f,
                    "cr_sk_pwr": pwr_f,
                    "cr_sk_upg": upg_f,
                    "cr_sk_pw": pwin,
                    "cr_sk_pws": pwin_sens,
                    "cr_sk_mo": max_offer,
                    "cr_sk_dt": deck_tier,
                })
        elif scr == "SHOP":
            f.update({
                "sh_sc": si_c,
                "sh_sc_n": si_n,
                "sh_prob": pi,
                "sh_psens": pi_sens,
                "sh_top1": is_top1,
                "sh_bot1": is_bot1,
                "sh_gap": gap_top,
                "sh_pos": max(0.0, si_c),
                "sh_neg": max(0.0, -si_c),
                "sh_rk": rk,
                "sh_sc_act": si_c * act_n,
                "sh_sc_hp": si_c * hp_r,
                "sh_sc_pw": si_c * pwin,
                "sh_sc_g": si_c * gold_n,
            })
            if atype == "BUY_CARD":
                f.update({
                    "sh_bc": 1.0,
                    "sh_sct": sc_tier,
                    "sh_sct_rel": sc_tier - mean_buy_t,
                    "sh_ct": c_tier,
                    "sh_rat": rating_c,
                    "sh_upg": up,
                    "sh_rare": is_rare,
                    "sh_unc": is_uncommon,
                    "sh_atk": is_atk,
                    "sh_skl": is_skl,
                    "sh_pwr": is_pwr,
                    "sh_0c": is_0cost,
                    "sh_hc": high_cost,
                    "sh_blk": gains_blk,
                    "sh_drw": has_draw,
                    "sh_exh": is_exhaust,
                    "sh_bc_pn": price / 120.0,
                    "sh_bc_pf": price_frac,
                    "sh_bc_rg": rem_gold,
                    "sh_bc_g": gold_n,
                    "sh_bc_act": act_n,
                    "sh_bc_hp": hp_r,
                    "sh_bc_dsz": deck_sz_n,
                    "sh_bc_pw": pwin,
                })
            elif atype == "BUY_RELIC":
                rrar = str(rst.get("rarity", "Common"))
                f.update({
                    "sh_br": 1.0,
                    "sh_rt": r_tier,
                    "sh_rsl": r_tier * (ctx["act"] - 2.0),
                    "sh_rrare": 1.0 if rrar in ("Rare", "Shop") else 0.0,
                    "sh_runc": 1.0 if rrar == "Uncommon" else 0.0,
                    "sh_br_pn": price / 180.0,
                    "sh_br_pf": price_frac,
                    "sh_br_rg": rem_gold,
                    "sh_br_hl": 1.0 if rst.get("is_heal_relic", False) else 0.0,
                    "sh_br_st": 1.0 if rst.get("is_strike_relic", False) else 0.0,
                    "sh_br_g": gold_n,
                    "sh_br_act": act_n,
                    "sh_br_hp": hp_r,
                    "sh_br_dsz": deck_sz_n,
                    "sh_br_pw": pwin,
                })
            elif atype == "REMOVE_CARD":
                f.update({
                    "sh_rm": 1.0,
                    "sh_rm_pn": price / 100.0,
                    "sh_rm_pf": price_frac,
                    "sh_rm_g": gold_n,
                    "sh_rm_act": act_n,
                    "sh_rm_bas": basic_f,
                    "sh_rm_dsz": deck_sz_n,
                    "sh_rm_pw": pwin,
                    "sh_rm_crs": min(3.0, ctx["n_curse"]),
                })
            else:  # LEAVE_SHOP
                f.update({
                    "sh_lv": 1.0,
                    "sh_lv_act": act_n,
                    "sh_lv_fl": floor_n,
                    "sh_lv_hp": hp_r,
                    "sh_lv_g": gold_n,
                    "sh_lv_dsz": deck_sz_n,
                    "sh_lv_bas": basic_f,
                    "sh_lv_pw": pwin,
                    "sh_lv_dt": deck_tier,
                })
        elif scr == "REST":
            if atype == "HEAL":
                f.update({
                    "rs_hl": 1.0,
                    "rs_sc": si_c,
                    "rs_prob": pi,
                    "rs_psens": pi_sens,
                    "rs_top1": is_top1,
                    "rs_hp": hp_r,
                    "rs_lhp": low_hp,
                    "rs_vlhp": vlow_hp,
                    "rs_hhp": high_hp,
                    "rs_hpsq": hp_r * hp_r,
                    "rs_act": act_n,
                    "rs_fl": floor_n,
                    "rs_bpr": bprox,
                    "rs_hp_act": hp_r * act_n,
                    "rs_dsz": deck_sz_n,
                    "rs_bas": basic_f,
                    "rs_atk": atk_f,
                    "rs_skl": skl_f,
                    "rs_pwr": pwr_f,
                    "rs_upg": upg_f,
                    "rs_pw": pwin,
                    "rs_pws": pwin_sens,
                    "rs_bu": ctx["best_unupg_val"],
                    "rs_but": ctx["best_unupg_tier"],
                    "rs_nun": min(8.0, ctx["n_unupg_good"]) / 8.0,
                    "rs_hrel": ctx["has_heal_relic"],
                    "rs_srel": ctx["has_smith_relic"],
                    "rs_dt": deck_tier,
                    "rs_mrg": min(4.0, top_margin) / 4.0,
                })
            else:  # SMITH
                f["rs_sm"] = 1.0
        elif scr == "DECK_UPGRADE":
            f.update({
                "du_sc": si_c,
                "du_sc_n": si_n,
                "du_prob": pi,
                "du_psens": pi_sens,
                "du_top1": is_top1,
                "du_bot1": is_bot1,
                "du_gap": gap_top,
                "du_gapb": gap_bot,
                "du_pos": max(0.0, si_c),
                "du_neg": max(0.0, -si_c),
                "du_rk": rk,
                "du_sc_act": si_c * act_n,
                "du_sc_hp": si_c * hp_r,
                "du_sc_pw": si_c * pwin,
                "du_sc_unc": si_c * (1.0 - p_max),
                "du_ut": u_tier,
                "du_ut_rel": u_tier - mean_up_t,
                "du_usl": u_act_sl,
                "du_ct": c_tier,
                "du_rat": rating_c,
                "du_bas": is_basic,
                "du_rare": is_rare,
                "du_unc": is_uncommon,
                "du_atk": is_atk,
                "du_skl": is_skl,
                "du_pwr": is_pwr,
                "du_0c": is_0cost,
                "du_hc": high_cost,
                "du_blk": gains_blk,
                "du_drw": has_draw,
                "du_eng": has_energy,
                "du_aoe": is_aoe,
                "du_exh": is_exhaust,
                "du_cred": float(cst.get("cost_red", 0.0)),
                "du_dmgd": min(15.0, float(cst.get("dmg_delta", 0.0))) / 5.0,
                "du_blkd": min(15.0, float(cst.get("blk_delta", 0.0))) / 5.0,
                "du_drwd": min(3.0, float(cst.get("drw_delta", 0.0))),
                "du_magd": min(3.0, float(cst.get("magic_var_delta", 0.0))),
                "du_rexh": 1.0 if cst.get("removes_exhaust", False) else 0.0,
                "du_ret": 1.0 if cst.get("gains_retain", False) else 0.0,
                "du_inn": 1.0 if cst.get("gains_innate", False) else 0.0,
                "du_dup": dup_cnt,
            })
        action_basis.append(f)

    pwin_basis: dict[str, float] = {
        "bias": 1.0,
        "pw": pwin,
        "pw_sens": pwin_sens,
        "pw_sens2": pwin_sens2,
        "pw_lgt": pwin_logit,
        "scr_cr": 1.0 if scr == "CARD_REWARD" else 0.0,
        "scr_sh": 1.0 if scr == "SHOP" else 0.0,
        "scr_rs": 1.0 if scr == "REST" else 0.0,
        "scr_du": 1.0 if scr == "DECK_UPGRADE" else 0.0,
        "cr_sens": pwin_sens if scr == "CARD_REWARD" else 0.0,
        "sh_sens": pwin_sens if scr == "SHOP" else 0.0,
        "rs_sens": pwin_sens if scr == "REST" else 0.0,
        "du_sens": pwin_sens if scr == "DECK_UPGRADE" else 0.0,
        "hp_r": hp_r,
        "low_hp": low_hp,
        "act_n": act_n,
        "fl_n": floor_n,
        "dsz_n": deck_sz_n,
        "g_n": gold_n,
        "bas_f": basic_f,
        "atk_f": atk_f,
        "skl_f": skl_f,
        "pwr_f": pwr_f,
        "upg_f": upg_f,
        "nrel_n": n_rel_n,
        "dt": deck_tier,
        "drt": deck_rel_tier,
        "me_ex": max_e_ex,
        "hp_sens": hp_r * pwin_sens,
        "act_sens": act_n * pwin_sens,
        "fl_sens": floor_n * pwin_sens,
        "dsz_sens": deck_sz_n * pwin_sens,
        "g_sens": gold_n * pwin_sens,
        "dt_sens": deck_tier * pwin_sens,
        "drt_sens": deck_rel_tier * pwin_sens,
        "mrg_sens": (min(6.0, top_margin) / 6.0) * pwin_sens,
    }
    return action_basis, pwin_basis


def predict_feature_effect(feature_id: str, state: dict[str, Any]) -> dict[str, Any]:
    """Predict the directional policy-logit and win-rate shift induced by mechanistic feature `feature_id` on `state`."""
    _ensure_loaded()
    actions = state.get("actions", [])
    n = len(actions)
    eff_map = _RULEBOOK.get("feature_effects", {})
    spec = eff_map.get(str(feature_id))
    if not isinstance(spec, dict):
        return {"action_deltas": [0.0] * n, "pwin_delta": 0.0}

    # Named symbolic dictionary path (v2 entity-, catalog-, context-, and p*(1-p)-conditioned predictor)
    action_terms = spec.get("action_terms")
    pwin_terms = spec.get("pwin_terms")
    if isinstance(action_terms, dict) and isinstance(pwin_terms, dict):
        a_basis, p_basis = extract_feature_effect_basis(state)
        action_deltas: list[float] = []
        for af in a_basis:
            val = _eval_rule_terms(action_terms, af)
            action_deltas.append(float(val) if math.isfinite(val) else 0.0)
        if action_deltas:
            mean_d = sum(action_deltas) / len(action_deltas)
            action_deltas = [float(x - mean_d) for x in action_deltas]
        pwin_d = _eval_rule_terms(pwin_terms, p_basis)
        if not math.isfinite(pwin_d):
            pwin_d = 0.0
        return {
            "action_deltas": action_deltas,
            "pwin_delta": float(pwin_d),
        }

    # Legacy fallback path for v1 list-format specs
    aw = spec.get("action_weights", [])
    pw = spec.get("pwin_weights", [])
    hp_r = float(state.get("hp", 60)) / max(1.0, float(state.get("max_hp", 70)))
    deck_sz = sum(max(1, int(c.get("count", 1))) for c in state.get("deck", []))
    act = float(state.get("act", 1)) / 3.0
    gold_n = float(state.get("gold", 100)) / 200.0
    scr = str(state.get("screen", "CARD_REWARD"))

    action_deltas = []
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


_CARD_SELECT_SCREENS = frozenset({
    "DOLLYS_MIRROR", "DECK_UPGRADE", "DECK_REMOVAL", "DECK_TRANSFORM", "DECK_ENCHANT"
})
_PRIMARY_SCREENS = frozenset({"CARD_REWARD", "SHOP", "REST", "DECK_UPGRADE"})

# Clean build-around archetype tags for synergy-suppression diagnostics (avoids "start" matching "star")
_SYNERGY_TAG_PATTERNS: dict[str, re.Pattern[str]] = {
    "shiv": re.compile(r"\bshivs?\b|blade dance|accuracy|cloak and dagger|fan of knives|infinite blades|hidden daggers", re.IGNORECASE),
    "poison": re.compile(r"\bpoison\b|catalyst|envenom|noxious|fumes|snakebite|outbreak", re.IGNORECASE),
    "discard": re.compile(r"\bdiscard\b|\bsly\b|tactician|reflex|acrobatics", re.IGNORECASE),
    "exhaust": re.compile(r"\bexhaust\b|feel no pain|dark embrace|corruption", re.IGNORECASE),
    "strength": re.compile(r"\bstrength\b|inflame|spot weakness|demon form|limit break", re.IGNORECASE),
    "orb": re.compile(r"\bchannel\b|\bevoke\b|\borbs?\b|lightning|frost|\bfocus\b|defragment|capacitor", re.IGNORECASE),
    "star": re.compile(r"\bstars?\b|\bforge\b|sovereign|radiance|spectrum shift|solar strike", re.IGNORECASE),
    "doom": re.compile(r"\bdoom\b|\bosty\b|\bsouls?\b|\bsummon\b|reap|dirge", re.IGNORECASE),
    "melody": re.compile(r"\bmelody\b|\btarot\b|\barrows?\b|\bchord\b|\btempo\b|\blyric\b", re.IGNORECASE),
}


def _is_basic_or_curse(card_name: str) -> bool:
    cst = _CARD_STATS.get(card_name, {})
    return bool(
        cst.get("type") in ("Curse", "Status")
        or cst.get("is_basic", False)
        or "STRIKE" in card_name
        or "DEFEND" in card_name
    )


def _card_quality_proxy(ch: str, card_name: str, upgraded: int = 0) -> float:
    cst = _CARD_STATS.get(card_name, {})
    if cst.get("type") in ("Curse", "Status"):
        return -3.5
    if _is_basic_or_curse(card_name):
        return -1.8 + 0.25 * upgraded
    tier = float(_RULEBOOK.get("card_tiers", {}).get(ch, {}).get(card_name, 0.0))
    tier_c = max(-2.0, min(2.0, tier))
    rating_c = (float(cst.get("rating", 3.0)) - 2.5) * 0.65
    rar_b = 0.55 if cst.get("rarity") == "Rare" else (0.20 if cst.get("rarity") == "Uncommon" else 0.0)
    return rating_c + 0.65 * tier_c + rar_b + 0.35 * upgraded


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


def expected_card_utility(screen: str, ch: str, card_name: str, upgraded: int = 0, ench: str = "") -> float:
    """Unified game-rule expected selection utility across all 5 card-selection screens."""
    pos_u = _card_quality_proxy(ch, card_name, upgraded)
    if screen == "DOLLYS_MIRROR":
        return pos_u
    if screen == "DECK_UPGRADE":
        cst = _CARD_STATS.get(card_name, {})
        if cst.get("type") in ("Curse", "Status"):
            return -3.5
        up_tier = float(_RULEBOOK.get("upgrade_tiers", {}).get(ch, {}).get(card_name, 0.0))
        if _is_basic_or_curse(card_name):
            return -0.9 + 0.50 * up_tier
        c_tier = float(_RULEBOOK.get("card_tiers", {}).get(ch, {}).get(card_name, 0.0))
        rat = (float(cst.get("rating", 3.0)) - 2.5) * 0.35
        rar_b = 0.25 if cst.get("rarity") == "Rare" else (0.10 if cst.get("rarity") == "Uncommon" else 0.0)
        delta = (
            0.90 * float(cst.get("cost_red", 0.0))
            + 0.50 * float(cst.get("drw_delta", 0.0))
            + (float(cst.get("dmg_delta", 0.0)) + float(cst.get("blk_delta", 0.0))) / 10.0
            + (0.35 if cst.get("removes_exhaust", False) else 0.0)
            + (0.25 if cst.get("gains_innate", False) else 0.0)
        )
        return rat + 0.70 * up_tier + 0.30 * c_tier + rar_b + delta
    if screen in ("DECK_REMOVAL", "DECK_TRANSFORM"):
        return -pos_u
    if screen == "DECK_ENCHANT":
        return 1.5 * _enchant_compatibility(card_name, ench) + 0.30 * pos_u
    return pos_u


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


def _softmax(scores: list[float]) -> list[float]:
    if not scores:
        return []
    m = max(scores)
    ex = [math.exp(max(-50.0, min(50.0, float(s) - m))) for s in scores]
    z = sum(ex)
    if z <= 0.0:
        return [1.0 / len(scores)] * len(scores)
    return [v / z for v in ex]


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


def _norm_entropy(probs: list[float]) -> float:
    n = len(probs)
    if n <= 1:
        return 0.0
    h = 0.0
    for p in probs:
        pi = max(1e-12, float(p))
        h -= pi * math.log(pi)
    return max(0.0, min(1.0, h / math.log(n)))


def _action_key(a: dict[str, Any]) -> tuple[str, str, str, int]:
    return (
        str(a.get("type", "")),
        str(a.get("card", "")),
        str(a.get("relic", "")),
        int(a.get("upgraded", 0)),
    )


def _align_actions(acts_a: list[dict[str, Any]], acts_b: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """Match actions between state_a and state_b 1-to-1 by canonical identity."""
    keys_a = [_action_key(a) for a in acts_a]
    keys_b = [_action_key(b) for b in acts_b]
    pairs: list[tuple[int, int]] = []
    used_b: set[int] = set()
    for i, ka in enumerate(keys_a):
        for j, kb in enumerate(keys_b):
            if j not in used_b and ka == kb:
                pairs.append((i, j))
                used_b.add(j)
                break
    return pairs


def _deck_multiset(deck: list[dict[str, Any]]) -> dict[tuple[str, int], int]:
    ms: dict[tuple[str, int], int] = {}
    for entry in deck:
        key = (str(entry.get("card", "")), int(entry.get("upgraded", 0)))
        ms[key] = ms.get(key, 0) + max(1, int(entry.get("count", 1)))
    return ms


def _deck_l1_diff(deck_a: list[dict[str, Any]], deck_b: list[dict[str, Any]]) -> int:
    ma = _deck_multiset(deck_a)
    mb = _deck_multiset(deck_b)
    all_k = set(ma.keys()) | set(mb.keys())
    return sum(abs(ma.get(k, 0) - mb.get(k, 0)) for k in all_k)


def _synergy_tags_for_card(ch: str, card_name: str) -> list[str]:
    cst = _CARD_STATS.get(card_name, {})
    base_tags = list(cst.get("tags", ()))
    out: list[str] = []
    for tg in base_tags:
        if tg in ("draw", "energy", "weak_vuln"):
            continue
        if tg == "star" and ch != "REGENT":
            continue
        out.append(tg)
    # Also match canonical card name directly (handles e.g. FAN_OF_KNIVES, ACCURACY)
    for tg, pat in _SYNERGY_TAG_PATTERNS.items():
        if tg == "star" and ch != "REGENT":
            continue
        if tg not in out and pat.search(card_name.replace("_", " ")):
            out.append(tg)
    return out


def _static_heuristic_action(state: dict[str, Any]) -> int:
    """Lightweight static human-heuristic pick (for counter-intuitive divergence detection)."""
    scr = str(state.get("screen", "CARD_REWARD"))
    acts = state.get("actions", [])
    if not acts:
        return 0
    hp = float(state.get("hp", 60))
    max_hp = max(1.0, float(state.get("max_hp", 70)))
    hp_r = hp / max_hp
    deck_sz = sum(max(1, int(c.get("count", 1))) for c in state.get("deck", []))
    scores: list[float] = []
    for a in acts:
        at = str(a.get("type", ""))
        cn = str(a.get("card", ""))
        cst = _CARD_STATS.get(cn, {})
        rat = float(cst.get("rating", 3.0)) if cn else 0.0
        rar_b = 0.6 if cst.get("rarity") == "Rare" else (0.25 if cst.get("rarity") == "Uncommon" else 0.0)
        up_b = 0.5 * float(a.get("upgraded", 0))
        if scr == "REST":
            sc = (0.55 - hp_r) if at == "HEAL" else (hp_r - 0.55)
        elif scr == "CARD_REWARD":
            if at == "SKIP":
                sc = 1.6 + 0.08 * max(0, deck_sz - 18)
            else:
                sc = (rat - 1.5) * 0.9 + rar_b + up_b
        elif scr == "SHOP":
            pr = float(a.get("price", 0))
            if at == "REMOVE_CARD":
                sc = 1.4 - 0.005 * pr
            elif at == "BUY_RELIC":
                sc = 1.1 - 0.004 * pr
            elif at == "BUY_CARD":
                sc = (rat - 2.0) * 0.7 + rar_b - 0.006 * pr
            else:
                sc = -0.35
        else:  # DECK_UPGRADE
            sc = (-2.0 if _is_basic_or_curse(cn) else (rat * 0.8 + rar_b + float(cst.get("cost_red", 0.0))))
        scores.append(sc)
    return max(range(len(scores)), key=lambda i: scores[i])


def extract_probe_diagnostics(probe: dict[str, Any]) -> dict[str, float]:
    """Compute unified, screen-shortcut-free behavioral & game-rule polarity diagnostics."""
    _ensure_loaded()
    ch = str(probe.get("character", "SILENT"))
    screen = str(probe.get("screen", "CARD_REWARD"))
    sa = probe.get("state_a", {})
    sb = probe.get("state_b", {})
    scr_a = str(sa.get("screen", screen))
    scr_b = str(sb.get("screen", screen))
    va = probe.get("v22_outputs", {}).get("state_a", {})
    vb = probe.get("v22_outputs", {}).get("state_b", {})

    la = [float(x) for x in va.get("logits", [])]
    lb = [float(x) for x in vb.get("logits", [])]
    pa = [float(x) for x in va.get("probs", [])]
    pb = [float(x) for x in vb.get("probs", [])]
    if not pa and la:
        pa = _softmax(la)
    if not pb and lb:
        pb = _softmax(lb)
    act_a = int(va.get("action", 0))
    act_b = int(vb.get("action", 0))
    margin_a = float(va.get("margin", 0.0))
    margin_b = float(vb.get("margin", 0.0))
    pwin_a = float(va.get("pwin", 0.5))
    pwin_b = float(vb.get("pwin", 0.5))
    val_a = float(va.get("value", 0.0))
    val_b = float(vb.get("value", 0.0))

    # 1. Canonical action-aligned policy shift
    acts_a = sa.get("actions", [])
    acts_b = sb.get("actions", [])
    shared_pairs = _align_actions(acts_a, acts_b)
    n_max = max(1, len(acts_a), len(acts_b))
    shared_action_frac = len(shared_pairs) / float(n_max)
    has_shared_actions = 1.0 if len(shared_pairs) >= 2 else 0.0

    aligned_logit_l1 = 0.0
    max_abs_logit_diff = 0.0
    aligned_js_div = 0.0
    aligned_action_flipped = 0.0
    aligned_logit_corr = 0.0

    if len(shared_pairs) >= 2 and len(la) == len(acts_a) and len(lb) == len(acts_b):
        lsa = [la[i] for i, _ in shared_pairs]
        lsb = [lb[j] for _, j in shared_pairs]
        aligned_logit_corr = _pearson(lsa, lsb)
        # Only measure context-shift policy sensitivity when state_a and state_b share the action menu
        # (avoids injecting random menu-swap noise when only 2 leftover basic cards overlap).
        if shared_action_frac >= 0.75:
            ma = sum(lsa) / len(lsa)
            mb = sum(lsb) / len(lsb)
            ca = [x - ma for x in lsa]
            cb = [x - mb for x in lsb]
            diffs = [abs(ca[k] - cb[k]) for k in range(len(ca))]
            aligned_logit_l1 = min(6.0, sum(diffs) / len(diffs))
            max_abs_logit_diff = min(10.0, max(diffs))

            if len(pa) == len(acts_a) and len(pb) == len(acts_b):
                psa = [pa[i] for i, _ in shared_pairs]
                psb = [pb[j] for _, j in shared_pairs]
                sa_sum = sum(psa)
                sb_sum = sum(psb)
                psa_n = [x / sa_sum for x in psa] if sa_sum > 1e-12 else [1.0 / len(psa)] * len(psa)
                psb_n = [x / sb_sum for x in psb] if sb_sum > 1e-12 else [1.0 / len(psb)] * len(psb)
                aligned_js_div = _js_div(psa_n, psb_n)

            arg_sa = max(range(len(lsa)), key=lambda k: lsa[k])
            arg_sb = max(range(len(lsb)), key=lambda k: lsb[k])
            aligned_action_flipped = 1.0 if arg_sa != arg_sb else 0.0

    abs_dpwin = abs(pwin_a - pwin_b)
    abs_dvalue = min(3.0, abs(val_a - val_b))
    mean_margin = min(8.0, 0.5 * (margin_a + margin_b))
    mean_entropy = 0.5 * (_norm_entropy(pa) + _norm_entropy(pb))

    # 2. Full context-shift & blindness forensics (multiset deck L1, relic symdiff, boss, energy, enchant)
    ench_a = str(sa.get("enchantment", ""))
    ench_b = str(sb.get("enchantment", ""))
    ench_changed = 1.0 if (ench_a != ench_b or sa.get("enchantment_amount") != sb.get("enchantment_amount")) else 0.0
    screen_changed = 1.0 if scr_a != scr_b else 0.0
    hp_r_a = float(sa.get("hp", 60)) / max(1.0, float(sa.get("max_hp", 70)))
    hp_r_b = float(sb.get("hp", 60)) / max(1.0, float(sb.get("max_hp", 70)))
    dhp = abs(hp_r_a - hp_r_b)
    dact = abs(int(sa.get("act", 1)) - int(sb.get("act", 1)))
    dfloor = abs(int(sa.get("floor", 1)) - int(sb.get("floor", 1)))
    dgold = abs(float(sa.get("gold", 100)) - float(sb.get("gold", 100)))
    denergy = abs(float(sa.get("max_energy", 3)) - float(sb.get("max_energy", 3)))
    boss_changed = 1.0 if (sa.get("boss") and sb.get("boss") and sa.get("boss") != sb.get("boss")) else 0.0
    deck_l1 = _deck_l1_diff(sa.get("deck", []), sb.get("deck", []))
    relic_symdiff = len(set(str(r) for r in sa.get("relics", [])) ^ set(str(r) for r in sb.get("relics", [])))

    context_shift_magnitude = min(
        3.0,
        1.5 * ench_changed
        + 1.5 * screen_changed
        + 2.5 * dhp
        + 0.7 * dact
        + min(1.0, dfloor / 15.0)
        + min(1.0, dgold / 150.0)
        + 0.8 * denergy
        + 0.5 * boss_changed
        + min(1.5, deck_l1 / 4.0)
        + min(1.0, relic_symdiff / 2.0),
    )

    if shared_action_frac >= 0.75 and context_shift_magnitude >= 0.35:
        shift_scale = min(1.0, context_shift_magnitude / 0.6)
        context_blindness = shift_scale * math.exp(-aligned_logit_l1 / 0.08)
    else:
        context_blindness = 0.0

    sensitivity_to_context_ratio = (
        min(4.0, aligned_logit_l1 / max(0.25, context_shift_magnitude))
        if has_shared_actions > 0.5
        else 0.0
    )

    # 3. Unified game-rule polarity consistency (screen-agnostic across all 8 screens)
    pol_corrs: list[float] = []
    pair_invs: list[float] = []
    regrets: list[float] = []
    wrong_picks: list[float] = []
    adv_js_list: list[float] = []
    ci_signals: list[float] = []
    utils_pair: list[list[float]] = []

    for st_i, st_scr, lg_i, pr_i, act_i, marg_i in (
        (sa, scr_a, la, pa, act_a, margin_a),
        (sb, scr_b, lb, pb, act_b, margin_b),
    ):
        ai_list = st_i.get("actions", [])
        if not ai_list or len(lg_i) != len(ai_list):
            utils_pair.append([])
            continue

        if st_scr in _CARD_SELECT_SCREENS and all("card" in a for a in ai_list) and len(ai_list) >= 2:
            en = str(st_i.get("enchantment", ""))
            us = [expected_card_utility(st_scr, ch, str(a["card"]), int(a.get("upgraded", 0)), en) for a in ai_list]
            utils_pair.append(us)
            pol_corrs.append(_pearson(lg_i, us))
            adv_js_list.append(_js_div(pr_i, _softmax(us)))

            n_pairs = 0
            n_inv = 0
            for u_idx in range(len(us)):
                for v_idx in range(len(us)):
                    if us[u_idx] - us[v_idx] >= 0.8:
                        n_pairs += 1
                        if lg_i[u_idx] < lg_i[v_idx]:
                            n_inv += 1
            pair_invs.append(n_inv / max(1, n_pairs))

            u_lo, u_hi = min(us), max(us)
            if 0 <= act_i < len(us):
                regrets.append((u_hi - us[act_i]) / max(1.0, u_hi - u_lo))
                chosen_c = str(ai_list[act_i]["card"])
                cst = _CARD_STATS.get(chosen_c, {})
                c_bad = _is_basic_or_curse(chosen_c)
                has_bad = any(_is_basic_or_curse(str(a["card"])) for a in ai_list)
                has_good = any(not _is_basic_or_curse(str(a["card"])) for a in ai_list)
                if st_scr == "DOLLYS_MIRROR":
                    wp = 1.0 if (has_good and c_bad) else 0.0
                elif st_scr == "DECK_UPGRADE":
                    wp = 1.0 if (has_good and c_bad and (u_hi - us[act_i]) >= 1.5) else 0.0
                elif st_scr in ("DECK_REMOVAL", "DECK_TRANSFORM"):
                    wp = 1.0 if (has_bad and (not c_bad) and float(cst.get("rating", 3.0)) >= 3.0) else 0.0
                else:  # DECK_ENCHANT
                    cs_all = [_enchant_compatibility(str(a["card"]), en) for a in ai_list]
                    wp = 1.0 if (max(cs_all) - cs_all[act_i] > 0.6) else 0.0
                wrong_picks.append(wp)

            if st_scr == "DECK_UPGRADE":
                st_pick = _static_heuristic_action(st_i)
                if act_i != st_pick and marg_i >= 0.5 and pair_invs[-1] < 0.25 and (not wrong_picks or wrong_picks[-1] == 0.0):
                    ci_signals.append(min(1.0, marg_i / 3.0))
                else:
                    ci_signals.append(0.0)
            else:
                ci_signals.append(0.0)
        else:
            utils_pair.append([])
            # Primary screens (CARD_REWARD, SHOP, REST): evaluate rational alignment via distilled advisor
            if st_scr in _PRIMARY_SCREENS and len(ai_list) >= 2:
                adv_sc = predict(st_i)["action_scores"]
                if len(adv_sc) == len(lg_i):
                    if len(lg_i) == 2:
                        pol_corrs.append(math.tanh(0.5 * (lg_i[0] - lg_i[1]) * (adv_sc[0] - adv_sc[1])))
                    else:
                        pol_corrs.append(_pearson(lg_i, adv_sc))
                    adv_js_list.append(_js_div(pr_i, _softmax(adv_sc)))
                st_pick = _static_heuristic_action(st_i)
                if act_i != st_pick and marg_i >= 0.5:
                    ci_signals.append(min(1.0, marg_i / 3.0))
                else:
                    ci_signals.append(0.0)
            pair_invs.append(0.0)
            regrets.append(0.0)
            wrong_picks.append(0.0)

    polarity_corr = sum(pol_corrs) / len(pol_corrs) if pol_corrs else 0.0
    pairwise_inversion_rate = sum(pair_invs) / len(pair_invs) if pair_invs else 0.0
    chosen_utility_regret = sum(regrets) / len(regrets) if regrets else 0.0
    wrong_polarity_pick = sum(wrong_picks) / len(wrong_picks) if wrong_picks else 0.0
    advisor_v22_js = sum(adv_js_list) / len(adv_js_list) if adv_js_list else 0.25

    # Cross-screen polarity collapse check (e.g., DOLLYS_MIRROR vs DECK_REMOVAL on shared candidates)
    if (
        scr_a != scr_b
        and scr_a in _CARD_SELECT_SCREENS
        and scr_b in _CARD_SELECT_SCREENS
        and len(shared_pairs) >= 2
        and utils_pair[0]
        and utils_pair[1]
    ):
        usa = [utils_pair[0][i] for i, _ in shared_pairs]
        usb = [utils_pair[1][j] for _, j in shared_pairs]
        if _pearson(usa, usb) < -0.5 and aligned_logit_corr > 0.4:
            pairwise_inversion_rate = max(pairwise_inversion_rate, 0.85)
            wrong_polarity_pick = max(wrong_polarity_pick, 1.0)
            polarity_corr = min(polarity_corr, -0.4)

    polarity_deficit = max(0.0, 0.55 - polarity_corr)

    # 4. Primary-screen rationality & abandoned-synergy violation
    directional_violation = 0.0

    # Check A: REST HP-direction inversion (lower HP yielding lower HEAL - SMITH gap at same act/deck)
    if scr_a == "REST" and scr_b == "REST" and sa.get("act") == sb.get("act") and dhp >= 0.20 and deck_l1 <= 4:
        ha = next((i for i, a in enumerate(acts_a) if a.get("type") == "HEAL"), -1)
        sma = next((i for i, a in enumerate(acts_a) if a.get("type") == "SMITH"), -1)
        hb = next((i for i, a in enumerate(acts_b) if a.get("type") == "HEAL"), -1)
        smb = next((i for i, a in enumerate(acts_b) if a.get("type") == "SMITH"), -1)
        if ha >= 0 and sma >= 0 and hb >= 0 and smb >= 0 and len(la) == len(acts_a) and len(lb) == len(acts_b):
            gap_a = la[ha] - la[sma]
            gap_b = lb[hb] - lb[smb]
            lo_gap, hi_gap = (gap_a, gap_b) if hp_r_a < hp_r_b else (gap_b, gap_a)
            if lo_gap < hi_gap - 0.25:
                directional_violation = 1.0

    # Check B: CARD_REWARD abandoned-synergy suppression (dedicated synergy deck still suppresses payoff)
    if (
        scr_a == "CARD_REWARD"
        and scr_b == "CARD_REWARD"
        and shared_action_frac >= 0.75
        and sa.get("act") == sb.get("act")
        and len(la) == len(acts_a)
        and len(lb) == len(acts_b)
    ):
        def _deck_syn_counts(deck_list: list[dict[str, Any]]) -> dict[str, int]:
            tc: dict[str, int] = {}
            for entry in deck_list:
                cnt = max(1, int(entry.get("count", 1)))
                for tg in _synergy_tags_for_card(ch, str(entry.get("card", ""))):
                    tc[tg] = tc.get(tg, 0) + cnt
            return tc

        tc_a = _deck_syn_counts(sa.get("deck", []))
        tc_b = _deck_syn_counts(sb.get("deck", []))
        for tg in set(tc_a.keys()) | set(tc_b.keys()):
            ca_cnt = tc_a.get(tg, 0)
            cb_cnt = tc_b.get(tg, 0)
            if abs(cb_cnt - ca_cnt) < 2 or max(ca_cnt, cb_cnt) < 3:
                continue
            # Identify high-synergy state and offered high-rating payoff cards for tag `tg`
            hi_is_b = cb_cnt > ca_cnt
            hi_acts = acts_b if hi_is_b else acts_a
            hi_probs = pb if hi_is_b else pa
            hi_pick = act_b if hi_is_b else act_a
            payoff_idxs: list[int] = []
            for idx_p, a_p in enumerate(hi_acts):
                if a_p.get("type") != "PICK_CARD":
                    continue
                cn = str(a_p.get("card", ""))
                cst = _CARD_STATS.get(cn, {})
                if tg in _synergy_tags_for_card(ch, cn) and float(cst.get("rating", 3.0)) >= 3.5:
                    # Dedicated payoff (Power or high-rating synergy card with negative/suppressed base tier)
                    c_tier = float(_RULEBOOK.get("card_tiers", {}).get(ch, {}).get(cn, 0.0))
                    if cst.get("type") == "Power" or c_tier < -0.8:
                        payoff_idxs.append(idx_p)
            if payoff_idxs:
                picked_payoff = hi_pick in payoff_idxs
                max_p = max(hi_probs[idx_p] for idx_p in payoff_idxs)
                if (not picked_payoff) and max_p < 0.25:
                    directional_violation = max(directional_violation, 1.0)

    counterintuitive_margin_signal = (
        (sum(ci_signals) / len(ci_signals))
        if (ci_signals and context_blindness < 0.2 and directional_violation < 0.5 and pairwise_inversion_rate < 0.25)
        else 0.0
    )

    return {
        "bias": 1.0,
        "context_blindness": context_blindness,
        "pairwise_inversion_rate": pairwise_inversion_rate,
        "chosen_utility_regret": chosen_utility_regret,
        "wrong_polarity_pick": wrong_polarity_pick,
        "polarity_deficit": polarity_deficit,
        "directional_violation": directional_violation,
        "polarity_corr": polarity_corr,
        "aligned_logit_l1": aligned_logit_l1,
        "aligned_js_div": aligned_js_div,
        "aligned_action_flipped": aligned_action_flipped,
        "sensitivity_to_context_ratio": sensitivity_to_context_ratio,
        "abs_dpwin": abs_dpwin,
        "abs_dvalue": abs_dvalue,
        "mean_margin": mean_margin,
        "mean_entropy": mean_entropy,
        "advisor_v22_js": advisor_v22_js,
        "counterintuitive_margin_signal": counterintuitive_margin_signal,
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
        # Fallback screen-agnostic principled mechanistic rule
        z_art = (
            -2.0
            + 4.5 * feats["context_blindness"]
            + 3.5 * feats["pairwise_inversion_rate"]
            + 2.5 * feats["wrong_polarity_pick"]
            + 2.0 * feats["polarity_deficit"]
            + 4.0 * feats["directional_violation"]
            - 1.0 * feats["aligned_js_div"]
            - 0.5 * feats["aligned_logit_l1"]
            - 1.0 * feats["polarity_corr"]
        )
    z_art = max(-12.0, min(12.0, z_art))
    art_prob = 1.0 / (1.0 + math.exp(-z_art))
    thresh = float(pc.get("threshold", 0.5))
    label = "artifact" if art_prob >= thresh else "principle"

    if isinstance(em_terms, dict) and em_terms:
        em_score = _eval_rule_terms(em_terms, feats)
        art_pen = float(pc.get("emergence_artifact_penalty", 0.0))
        if art_pen != 0.0:
            em_score -= art_pen * art_prob
    else:
        em_score = (
            0.4 * feats["aligned_logit_l1"]
            + 1.5 * feats["aligned_js_div"]
            + 0.25 * feats["mean_margin"]
            + 1.5 * feats["abs_dpwin"]
            + 0.8 * feats["polarity_corr"]
            + 0.5 * feats["counterintuitive_margin_signal"]
            - 2.5 * art_prob
        )
    if not math.isfinite(em_score):
        em_score = 0.0

    return {
        "label": label,
        "artifact_prob": float(art_prob),
        "predicted_emergence_score": float(em_score),
    }
