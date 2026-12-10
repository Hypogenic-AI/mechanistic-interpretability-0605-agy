"""Static Human-Heuristic Baseline Advisor for Slay the Spire 2 (Zero-PyTorch).

Uses only static human card ratings (`code/spire-advisor/vocab/removal-ratings.json`),
static catalog card attributes (`code/spire-advisor/vocab/catalog.json`: rarity, type,
energy cost), and standard human Slay the Spire heuristics (deck-size skip threshold,
HP-ratio campfire heal threshold, static shop value-per-gold heuristic).

Exposes the standard non-neural advisor interface:
  - predict(state: dict) -> dict
  - predict_feature_effect(feature_id: str, state: dict) -> dict
  - classify_diagnostic_probe(probe: dict) -> dict
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

_WS = Path(__file__).resolve().parent.parent
_VOCAB_DIR = _WS / "code" / "spire-advisor" / "vocab"

_RATINGS: dict[str, int] = {}
_CARD_META: dict[str, dict[str, Any]] = {}
_LOADED = False

_RARITY_BONUS = {
    "Basic": -1.5,
    "Common": 0.0,
    "Uncommon": 0.45,
    "Rare": 0.95,
    "Curse": -4.0,
    "Status": -3.0,
}


def _ensure_loaded() -> None:
    global _LOADED
    if _LOADED:
        return
    ratings_path = _VOCAB_DIR / "removal-ratings.json"
    if ratings_path.exists():
        data = json.loads(ratings_path.read_text(encoding="utf-8"))
        _RATINGS.update({k: int(v) for k, v in data.get("ratings", {}).items()})

    vocab_path = _VOCAB_DIR / "vocab.json"
    cat_path = _VOCAB_DIR / "catalog.json"
    if vocab_path.exists() and cat_path.exists():
        vdata = json.loads(vocab_path.read_text(encoding="utf-8"))
        cdata = json.loads(cat_path.read_text(encoding="utf-8"))
        card_entries = vdata.get("categories", {}).get("card", [])
        if isinstance(card_entries, dict):
            card_entries = card_entries.get("entries", [])
        raw_cards = cdata.get("card", {})
        if isinstance(raw_cards, dict):
            for cid_str, levels in raw_cards.items():
                cid = int(cid_str) if cid_str.isdigit() else -1
                if 0 <= cid < len(card_entries):
                    rec = levels[0] if isinstance(levels, list) and levels else (
                        levels.get("0", {}) if isinstance(levels, dict) else {}
                    )
                    if isinstance(rec, dict):
                        _CARD_META[card_entries[cid]] = rec
    _LOADED = True


def _card_static_score(card_name: str, upgraded: int = 0) -> float:
    _ensure_loaded()
    rating = float(_RATINGS.get(card_name, 3))
    meta = _CARD_META.get(card_name, {})
    rarity = str(meta.get("rarity", "Common"))
    ctype = str(meta.get("type", "Skill"))
    cost = meta.get("cost", 1)
    cost_val = float(cost) if isinstance(cost, (int, float)) and cost >= 0 else 1.0
    score = (rating - 2.5) * 1.25 + _RARITY_BONUS.get(rarity, 0.0)
    if upgraded > 0:
        score += 0.65
    if ctype == "Power":
        score += 0.25
    score -= 0.15 * max(0.0, cost_val - 1.5)
    return score


def predict(state: dict[str, Any]) -> dict[str, Any]:
    """Score each legal action using static human-heuristic rules."""
    _ensure_loaded()
    screen = str(state.get("screen", "CARD_REWARD"))
    act = int(state.get("act", 1))
    hp = float(state.get("hp", 60))
    max_hp = max(1.0, float(state.get("max_hp", 70)))
    hp_ratio = hp / max_hp
    gold = float(state.get("gold", 100))
    deck = state.get("deck", [])
    deck_size = sum(int(c.get("count", 1)) for c in deck)
    actions = state.get("actions", [])

    scores: list[float] = []
    for a in actions:
        atype = str(a.get("type", ""))
        if screen == "CARD_REWARD":
            if atype == "PICK_CARD":
                cname = str(a.get("card", ""))
                up = int(a.get("upgraded", 0))
                s = _card_static_score(cname, up)
                # Mild penalty for duplicates
                dup_cnt = sum(int(c.get("count", 1)) for c in deck if c.get("card") == cname)
                s -= 0.35 * dup_cnt
                scores.append(s)
            else:  # SKIP
                # Standard human heuristic: skip more as deck grows
                skip_score = 0.20 + 0.06 * max(0, deck_size - 16) + 0.25 * (act - 1)
                scores.append(skip_score)
        elif screen == "REST":
            if atype == "HEAL":
                # Standard human heuristic: heal below 55% HP, smith above
                scores.append(2.5 * (0.55 - hp_ratio))
            elif atype == "SMITH":
                scores.append(2.5 * (hp_ratio - 0.55))
            else:
                scores.append(-1.0)
        elif screen == "DECK_UPGRADE":
            cname = str(a.get("card", ""))
            scores.append(_card_static_score(cname, upgraded=0))
        elif screen == "SHOP":
            price = float(a.get("price", 75))
            if atype == "BUY_CARD":
                cname = str(a.get("card", ""))
                s = _card_static_score(cname, int(a.get("upgraded", 0))) - 0.008 * price
                scores.append(s)
            elif atype == "BUY_RELIC":
                scores.append(1.15 - 0.005 * price)
            elif atype == "REMOVE_CARD":
                has_basic = any(
                    "STRIKE" in str(c.get("card", "")) or "DEFEND" in str(c.get("card", ""))
                    for c in deck
                )
                scores.append((1.35 if has_basic else -0.5) - 0.006 * price)
            else:  # LEAVE_SHOP
                scores.append(0.15 if gold < 100 else -0.35)
        else:
            scores.append(0.0)

    # Simple static win-probability heuristic
    avg_rating = 3.0
    if deck_size > 0:
        avg_rating = sum(
            float(_RATINGS.get(str(c.get("card", "")), 3)) * int(c.get("count", 1))
            for c in deck
        ) / deck_size
    z_win = -0.2 + 1.2 * (hp_ratio - 0.5) + 0.45 * (avg_rating - 2.6) + 0.15 * len(state.get("relics", []))
    pwin = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, z_win))))
    return {
        "action_scores": [float(x) for x in scores],
        "predicted_pwin": float(pwin),
    }


def predict_feature_effect(feature_id: str, state: dict[str, Any]) -> dict[str, Any]:
    """Static baseline has no mechanistic causal features."""
    n = len(state.get("actions", []))
    return {"action_deltas": [0.0] * n, "pwin_delta": 0.0}


def classify_diagnostic_probe(probe: dict[str, Any]) -> dict[str, Any]:
    """Naive baseline classifier: always predicts genuine principle with neutral emergence."""
    return {
        "label": "principle",
        "artifact_prob": 0.5,
        "predicted_emergence_score": 0.0,
    }
