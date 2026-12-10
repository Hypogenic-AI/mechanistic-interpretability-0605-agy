"""Expanded diverse training-only state generator and forward-only SpireNet v2.2 harvest.

Generates 10,000 diverse training states per character (60,000 total) with disjoint
seeds and cluster IDs (`cluster_id >= 10000`, `split == "train"`) so that
`datasets/generated/primary_states.json` `val` (4,041) and `test` (4,298) splits
remain 100% untouched for strict zero-leakage benchmarking.

Saves:
  - `datasets/generated/expanded_train_states.json`
  - `datasets/generated/expanded_train_v22_outputs.json`
"""
from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

_WS = Path(__file__).resolve().parent.parent
_SERVER_DIR = _WS / "code" / "spire-advisor" / "server"
if str(_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVER_DIR))
if str(_WS / "src") not in sys.path:
    sys.path.insert(0, str(_WS / "src"))

from frame_builder import state_to_frame
from harvest_and_baselines import DEV_CKPTS
from infer import load_model
from spire.tokenize import batch_to
from state_generator import (
    BOSSES_BY_ACT,
    CHARACTERS,
    STS2Ontology,
    _deck_list_to_entries,
)

# Per-character archetype keyword pools for coherent deck diversity across all 6 roles
_ARCHETYPE_KEYWORDS: dict[str, list[tuple[str, tuple[str, ...]]]] = {
    "SILENT": [
        ("shiv", ("BLADE_DANCE", "CLOAK_AND_DAGGER", "INFINITE_BLADES", "ACCURACY", "FAN_OF_KNIVES", "FINISHER", "HIDDEN_DAGGERS")),
        ("poison", ("POISON", "CATALYST", "FUMES", "FLASK", "ENVENOM", "SNAKEBITE", "OUTBREAK")),
        ("discard", ("ACROBATICS", "TACTICIAN", "REFLEX", "DAGGER_THROW", "PREPARED", "CALCULATED_GAMBLE", "EVISCERATE")),
    ],
    "IRONCLAD": [
        ("exhaust", ("FEEL_NO_PAIN", "DARK_EMBRACE", "TRUE_GRIT", "BURNING_PACT", "CORRUPTION", "FIEND_FIRE", "ASHEN_STRIKE")),
        ("strength", ("INFLAME", "SPOT_WEAKNESS", "DEMON_FORM", "LIMIT_BREAK", "FLEX", "HEAVY_BLADE", "SWORD_BOOMERANG")),
        ("block", ("BARRICADE", "BODY_SLAM", "ENTRENCH", "IMPERVIOUS", "SHRUG_IT_OFF", "FLAME_BARRIER", "JUGGERNAUT")),
    ],
    "DEFECT": [
        ("frost_focus", ("COLD_SNAP", "GLACIER", "CHILL", "DEFRAGMENT", "CAPACITOR", "LOOP", "BLIZZARD")),
        ("lightning", ("BALL_LIGHTNING", "ZAP", "ELECTRODYNAMICS", "TEMPEST", "STATIC_DISCHARGE", "THUNDER_STRIKE")),
        ("zero_cost", ("CLAW", "FTL", "GO_FOR_THE_EYES", "ALL_FOR_ONE", "SCRAPE", "HOLOGRAM", "TURBO")),
    ],
    "REGENT": [
        ("stars", ("GATHER_LIGHT", "SOLAR_STRIKE", "SHINING_STRIKE", "CHILD_OF_THE_STARS", "SPECTRUM_SHIFT", "SEVEN_STARS", "DYING_STAR")),
        ("forge", ("FORGE", "SOVEREIGN", "RADIANCE", "CROWN", "ROYAL", "DECREE")),
    ],
    "NECROBINDER": [
        ("doom", ("DOOM", "REAP", "SOUL", "OSTY", "BONE_SHARDS", "SEVERANCE", "DIRGE")),
        ("summon", ("SUMMON", "INVOKE", "REANIMATE", "DEMESNE", "SOUL_STORM", "GRAVE")),
    ],
    "FOOL": [
        ("arrows", ("ARROW", "SHOT", "SERRATED", "HOBBLING", "WHISTLING", "VOLLEY")),
        ("tempo", ("MELODY", "CHORD", "TEMPO", "LYRIC", "TAROT", "BOUNCE", "MYTHIC")),
    ],
}


def _sample_diverse_context(
    ont: STS2Ontology,
    character: str,
    rng: random.Random,
) -> dict[str, Any]:
    """Sample a wide-coverage, realistic STS2 mid-run context."""
    act = rng.choices([1, 2, 3], weights=[0.36, 0.34, 0.30])[0]
    if act == 1:
        floor = rng.randint(1, 16)
    elif act == 2:
        floor = rng.randint(18, 33)
    else:
        floor = rng.randint(35, 51)

    cinfo = ont.char_info[character]
    base_hp = int(cinfo["starting_hp"])
    max_hp = max(30, base_hp + rng.randint(-12, 24 + 8 * (act - 1)))

    # Broad HP regime covering 5%..100% including critical low-HP and near-full HP
    u_hp = rng.random()
    if u_hp < 0.14:
        hp_frac = rng.uniform(0.05, 0.28)
    elif u_hp < 0.42:
        hp_frac = rng.uniform(0.28, 0.58)
    elif u_hp < 0.78:
        hp_frac = rng.uniform(0.58, 0.88)
    else:
        hp_frac = rng.uniform(0.88, 1.00)
    hp = max(1, min(max_hp, int(round(max_hp * hp_frac))))

    if act == 1:
        max_energy = 3 if rng.random() < 0.90 else 4
    elif act == 2:
        max_energy = rng.choices([3, 4, 5], weights=[0.32, 0.60, 0.08])[0]
    else:
        max_energy = rng.choices([3, 4, 5], weights=[0.20, 0.55, 0.25])[0]

    # Wide gold regime covering 0..600
    u_g = rng.random()
    if u_g < 0.15:
        gold = rng.randint(0, 75)
    elif u_g < 0.55:
        gold = rng.randint(75, 250)
    elif u_g < 0.88:
        gold = rng.randint(250, 450)
    else:
        gold = rng.randint(450, 600)

    boss = rng.choice(BOSSES_BY_ACT[act])

    # Deck: size 6..38 combining starter deck, removals, archetype focus, naturalistic drafts, colorless, curses
    deck_cards: list[tuple[str, int]] = [(c, 0) for c in cinfo["starting_deck"]]
    max_rem = 2 if act == 1 else (5 if act == 2 else 7)
    n_remove = rng.randint(0, max_rem)
    for _ in range(n_remove):
        basics = [i for i, (c, _) in enumerate(deck_cards) if "STRIKE" in c or "DEFEND" in c]
        if basics and len(deck_cards) > 5:
            deck_cards.pop(rng.choice(basics))

    # Occasional upgraded starter cards
    for i in range(len(deck_cards)):
        if rng.random() < (0.05 if act == 1 else 0.15):
            deck_cards[i] = (deck_cards[i][0], 1)

    pool = ont.char_cards[character]
    target_deck_size = (
        rng.randint(6, 20)
        if act == 1
        else (rng.randint(10, 30) if act == 2 else rng.randint(12, 38))
    )
    n_add = max(0, target_deck_size - len(deck_cards))

    # 35% archetype-coherent decks, 65% naturalistic mixed decks
    up_prob = 0.10 if act == 1 else (0.28 if act == 2 else 0.45)
    if rng.random() < 0.35 and n_add >= 3:
        arch_list = _ARCHETYPE_KEYWORDS.get(character, [])
        if arch_list:
            _, kw_tuple = rng.choice(arch_list)
            arch_cards = [
                c for c in pool["All"] if any(kw in c for kw in kw_tuple)
            ]
            if arch_cards:
                n_arch = min(n_add, rng.randint(2, max(2, min(7, n_add // 2 + 1))))
                for _ in range(n_arch):
                    deck_cards.append((rng.choice(arch_cards), 1 if rng.random() < up_prob else 0))
                n_add -= n_arch

    rar_w = [0.60, 0.30, 0.10] if act == 1 else ([0.45, 0.36, 0.19] if act == 2 else [0.36, 0.38, 0.26])
    for _ in range(n_add):
        if ont.colorless_cards and rng.random() < 0.08:
            cname = rng.choice(ont.colorless_cards)
        else:
            rar = rng.choices(["Common", "Uncommon", "Rare"], weights=rar_w)[0]
            cand_list = pool[rar] or pool["All"]
            cname = rng.choice(cand_list)
        up = 1 if rng.random() < up_prob else 0
        deck_cards.append((cname, up))

    # Occasional Ascender's Bane / curses
    if rng.random() < 0.65 and "ASCENDERS_BANE" in ont.card_meta:
        deck_cards.append(("ASCENDERS_BANE", 0))
    if rng.random() < 0.16 and ont.curses:
        for _ in range(rng.choices([1, 2], weights=[0.8, 0.2])[0]):
            deck_cards.append((rng.choice(ont.curses), 0))

    # Relics: 1..16 total
    relics: list[str] = list(cinfo["starting_relics"])
    if act == 1:
        n_extra_rel = rng.randint(0, 5)
    elif act == 2:
        n_extra_rel = rng.randint(2, 10)
    else:
        n_extra_rel = rng.randint(4, 15)
    rpool = [r for r in ont.pool_relics[character] if r not in relics]
    if rpool and n_extra_rel > 0:
        relics.extend(rng.sample(rpool, min(n_extra_rel, len(rpool))))

    return {
        "character": character,
        "act": act,
        "floor": floor,
        "hp": hp,
        "max_hp": max_hp,
        "gold": gold,
        "max_energy": max_energy,
        "boss": boss,
        "deck": _deck_list_to_entries(deck_cards),
        "relics": relics,
    }


def _make_diverse_card_reward(
    ont: STS2Ontology, ctx: dict[str, Any], rng: random.Random, sid: str
) -> dict[str, Any]:
    ch = ctx["character"]
    act = ctx["act"]
    pool = ont.char_cards[ch]
    rar_w = [0.58, 0.30, 0.12] if act == 1 else ([0.44, 0.36, 0.20] if act == 2 else [0.34, 0.38, 0.28])
    n_offers = 4 if rng.random() < 0.12 else 3
    # Occasional all-colorless or mixed colorless reward (e.g., Sensory Stone / event reward)
    all_colorless = bool(ont.colorless_cards) and (rng.random() < 0.06)
    offers: list[str] = []
    while len(offers) < n_offers:
        if all_colorless or (ont.colorless_cards and rng.random() < 0.06):
            c = rng.choice(ont.colorless_cards)
        else:
            rar = rng.choices(["Common", "Uncommon", "Rare"], weights=rar_w)[0]
            c = rng.choice(pool[rar] or pool["All"])
        if c not in offers:
            offers.append(c)

    up_prob = 0.06 if act == 1 else (0.22 if act == 2 else 0.40)
    actions = [
        {"index": i, "type": "PICK_CARD", "card": c, "upgraded": 1 if rng.random() < up_prob else 0}
        for i, c in enumerate(offers)
    ]
    actions.append({"index": len(offers), "type": "SKIP"})
    return {**ctx, "state_id": sid, "screen": "CARD_REWARD", "actions": actions}


def _make_diverse_shop(
    ont: STS2Ontology, ctx: dict[str, Any], rng: random.Random, sid: str
) -> dict[str, Any]:
    ch = ctx["character"]
    act = ctx["act"]
    pool = ont.char_cards[ch]
    # Keep wide gold range including low-gold, medium-gold, and high-gold shops (55..600)
    gold = ctx["gold"]
    if gold < 60 and rng.random() < 0.85:
        gold = rng.randint(85, 480)
    ctx = {**ctx, "gold": gold}

    actions: list[dict[str, Any]] = []
    idx = 0

    # 2-5 shop cards (including occasional colorless cards and occasional upgraded shop offers)
    n_cards = rng.randint(2, 5)
    n_cl = 1 if (ont.colorless_cards and rng.random() < 0.38) else 0
    if ont.colorless_cards and rng.random() < 0.10:
        n_cl = min(2, n_cards)
    chosen_cards: list[str] = []
    if n_cl > 0:
        chosen_cards.extend(rng.sample(ont.colorless_cards, min(n_cl, len(ont.colorless_cards))))
    need_ch = max(0, n_cards - len(chosen_cards))
    if need_ch > 0:
        chosen_cards.extend(rng.sample(pool["All"], min(need_ch, len(pool["All"]))))
    rng.shuffle(chosen_cards)

    up_shop_prob = 0.08 if act == 1 else (0.18 if act == 2 else 0.26)
    for c in chosen_cards:
        rar = ont.card_meta.get(c, {}).get("rarity", "Common")
        is_cl = ont.card_meta.get(c, {}).get("character") is None
        base_p = (90 if rar == "Uncommon" else 175) if is_cl else (50 if rar == "Common" else (75 if rar == "Uncommon" else 150))
        # Occasional on-sale 50% discount or Membership Card discount
        if rng.random() < 0.18:
            base_p = int(base_p * 0.5)
        price = max(25, int(base_p + rng.randint(-12, 22)))
        if gold >= price:
            up = 1 if rng.random() < up_shop_prob else 0
            actions.append({"index": idx, "type": "BUY_CARD", "card": c, "upgraded": up, "price": price})
            idx += 1

    # 1-3 shop relics (filtered by affordability)
    owned = set(ctx["relics"])
    cand_relics = [r for r in ont.shop_relics[ch] if r not in owned]
    if cand_relics:
        n_rel = rng.choices([1, 2, 3], weights=[0.30, 0.50, 0.20])[0]
        for r in rng.sample(cand_relics, min(n_rel, len(cand_relics))):
            mc = int(ont.relic_meta[r].get("merchant_cost", 175))
            if rng.random() < 0.12:
                mc = int(mc * 0.65)
            price = max(65, min(380, mc + rng.randint(-20, 20)))
            if gold >= price:
                actions.append({"index": idx, "type": "BUY_RELIC", "relic": r, "price": price})
                idx += 1

    # Varied card removal prices (including Smiling Mask 50 up to repeated removals 200)
    rem_price = rng.choice([50, 75, 100, 125, 150, 175, 200])
    if gold >= rem_price:
        actions.append({"index": idx, "type": "REMOVE_CARD", "price": rem_price})
        idx += 1

    actions.append({"index": idx, "type": "LEAVE_SHOP"})
    return {**ctx, "state_id": sid, "screen": "SHOP", "actions": actions}


def _make_diverse_rest(
    ont: STS2Ontology, ctx: dict[str, Any], rng: random.Random, sid: str
) -> dict[str, Any]:
    max_hp = ctx["max_hp"]
    # Cover full 5%..99% HP frontier densely, especially 20%..85% where the frontier lies
    if ctx["hp"] >= max_hp:
        ctx = {**ctx, "hp": max(1, int(round(max_hp * rng.uniform(0.15, 0.96))))}
    actions = [
        {"index": 0, "type": "HEAL"},
        {"index": 1, "type": "SMITH"},
    ]
    return {**ctx, "state_id": sid, "screen": "REST", "actions": actions}


def _make_diverse_deck_upgrade(
    ont: STS2Ontology, ctx: dict[str, Any], rng: random.Random, sid: str
) -> dict[str, Any]:
    unup = [
        c["card"]
        for c in ctx["deck"]
        if int(c.get("upgraded", 0)) == 0
        and ont.card_meta.get(c["card"], {}).get("type") not in ("Curse", "Status")
        and int(ont.card_meta.get(c["card"], {}).get("max_upgrade_level", 1)) > 0
    ]
    uniq = list(dict.fromkeys(unup))
    # Occasionally inject a colorless or rarer unupgraded card into deck+candidates for full coverage
    if len(uniq) < 4:
        extra = [c for c in ont.char_cards[ctx["character"]]["All"] if c not in uniq]
        rng.shuffle(extra)
        uniq.extend(extra[: 5 - len(uniq)])
    rng.shuffle(uniq)
    hi = max(3, min(10, len(uniq)))
    lo = min(3, hi)
    cands = uniq[: rng.randint(lo, hi)]
    actions = [{"index": i, "type": "UPGRADE_CARD", "card": c, "upgraded": 0} for i, c in enumerate(cands)]
    return {**ctx, "state_id": sid, "screen": "DECK_UPGRADE", "actions": actions}


def generate_expanded_train_states(
    ont: STS2Ontology,
    *,
    per_char: int = 10000,
    seed: int = 202605,
) -> list[dict[str, Any]]:
    """Generate 60,000 diverse training-only states with disjoint cluster IDs (`>= 10000`)."""
    rng = random.Random(seed)
    screen_counts = {
        "CARD_REWARD": int(per_char * 0.36),
        "SHOP": int(per_char * 0.28),
        "DECK_UPGRADE": int(per_char * 0.24),
        "REST": per_char - int(per_char * 0.36) - int(per_char * 0.28) - int(per_char * 0.24),
    }

    all_states: list[dict[str, Any]] = []
    for ch_idx, ch in enumerate(CHARACTERS):
        idx_counter = 0
        for screen, count in screen_counts.items():
            for k in range(count):
                ctx = _sample_diverse_context(ont, ch, rng)
                sid = f"exp_{ch.lower()}_{screen.lower()}_{idx_counter:05d}"
                idx_counter += 1
                if screen == "CARD_REWARD":
                    st = _make_diverse_card_reward(ont, ctx, rng, sid)
                elif screen == "SHOP":
                    st = _make_diverse_shop(ont, ctx, rng, sid)
                elif screen == "REST":
                    st = _make_diverse_rest(ont, ctx, rng, sid)
                else:
                    st = _make_diverse_deck_upgrade(ont, ctx, rng, sid)
                st["split"] = "train"
                st["cluster_id"] = 10000 + ch_idx * 100000 + idx_counter
                all_states.append(st)
    return all_states


def forward_only_v22(
    loaded: Any,
    states: list[dict[str, Any]],
    device: torch.device,
    *,
    batch_size: int = 256,
) -> dict[str, dict[str, Any]]:
    """Batched forward-only SpireNet v2.2 inference recording compact policy & value outputs."""
    n = len(states)
    out_map: dict[str, dict[str, Any]] = {}
    for start in range(0, n, batch_size):
        chunk = states[start : start + batch_size]
        samples = []
        n_acts = []
        for idx, st in enumerate(chunk):
            fr = state_to_frame(
                st, loaded.vocab, loaded.catalog, tok_cfg=loaded.tok.config, episode_id=start + idx + 1
            )
            samples.append(loaded.tok.encode(fr))
            n_acts.append(len(st["actions"]))
        batch = batch_to(loaded.tok.collate(samples), device)
        with torch.inference_mode():
            out = loaded.net(batch)
        logits = out["logits"].float().cpu().numpy()
        pwin = torch.sigmoid(out["pwin_logit"].float()).cpu().numpy()
        val = out["value"].float().cpu().numpy()

        for i, (st, na) in enumerate(zip(chunk, n_acts)):
            lg = logits[i, :na]
            ex = np.exp(lg - np.max(lg))
            pr = ex / np.sum(ex)
            s_lg = np.sort(lg)
            margin = float(s_lg[-1] - s_lg[-2]) if na >= 2 else 0.0
            out_map[st["state_id"]] = {
                "logits": [round(float(x), 5) for x in lg],
                "probs": [round(float(x), 6) for x in pr],
                "action": int(np.argmax(lg)),
                "margin": round(margin, 5),
                "pwin": round(float(pwin[i]), 6),
                "value": round(float(val[i]), 5),
            }
    return out_map


def main() -> None:
    t0 = time.time()
    per_char = 10000
    for arg in sys.argv[1:]:
        if arg.startswith("--per-char="):
            per_char = int(arg.split("=", 1)[1])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[harvest_expanded_train] device={device}, per_char={per_char}")

    ont = STS2Ontology()
    t_gen = time.time()
    exp_states = generate_expanded_train_states(ont, per_char=per_char, seed=202605)
    print(
        f"Generated {len(exp_states)} expanded train states in {time.time() - t_gen:.1f}s | "
        f"screens={dict(Counter(s['screen'] for s in exp_states))}"
    )

    # Verify disjointness from primary_states.json
    gen_dir = _WS / "datasets" / "generated"
    primary = json.loads((gen_dir / "primary_states.json").read_text(encoding="utf-8"))
    prim_ids = {s["state_id"] for s in primary}
    exp_ids = {s["state_id"] for s in exp_states}
    assert prim_ids.isdisjoint(exp_ids), "State ID collision with primary_states.json!"
    assert all(s["split"] == "train" and s["cluster_id"] >= 10000 for s in exp_states)

    all_outputs: dict[str, dict[str, Any]] = {}
    for ch in CHARACTERS:
        tc = time.time()
        ch_states = [s for s in exp_states if s["character"] == ch]
        v22_tag, v22_path, _ = DEV_CKPTS[ch][-1]
        loaded = load_model(str(v22_path), device=device)
        ch_out = forward_only_v22(loaded, ch_states, device, batch_size=256)
        all_outputs.update(ch_out)
        del loaded
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"  [{ch} / {v22_tag}] harvested {len(ch_out)} states in {time.time() - tc:.1f}s")

    states_path = gen_dir / "expanded_train_states.json"
    outputs_path = gen_dir / "expanded_train_v22_outputs.json"
    states_path.write_text(json.dumps(exp_states), encoding="utf-8")
    outputs_path.write_text(json.dumps(all_outputs), encoding="utf-8")
    print(
        f"Saved {states_path.name} ({states_path.stat().st_size / 1e6:.1f} MB) and "
        f"{outputs_path.name} ({outputs_path.stat().st_size / 1e6:.1f} MB) "
        f"in {time.time() - t0:.1f}s total."
    )


if __name__ == "__main__":
    main()
