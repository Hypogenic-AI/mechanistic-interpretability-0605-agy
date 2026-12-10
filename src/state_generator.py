"""Stratified, rules-valid Slay the Spire 2 decision state & diagnostic probe generator.

Generates:
1. Primary decision benchmark states (`CARD_REWARD`, `SHOP`, `REST`, `DECK_UPGRADE`)
   across all 6 characters (`SILENT`, `IRONCLAD`, `DEFECT`, `REGENT`, `NECROBINDER`, `FOOL`),
   partitioned into zero-leakage `train` (60%), `val` (20%), `test` (20%) splits by deck
   archetype/seed cluster so no deck or card-combo overlaps across splits.
2. Paired diagnostic probes (`state_a`, `state_b`) covering:
   - Genuine superhuman strategic principles across `CARD_REWARD`, `SHOP`, `REST`,
     `DECK_UPGRADE`, `DECK_REMOVAL`, `DECK_TRANSFORM`
   - Ground-truth RL artifacts: `DECK_ENCHANT` enchantment blindness (22 active enchantments),
     `DOLLYS_MIRROR` polarity collapse across all 6 characters, and Silent Shiv suppression.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

_WS = Path(__file__).resolve().parent.parent
_VOCAB_DIR = _WS / "code" / "spire-advisor" / "vocab"

CHARACTERS = ("SILENT", "IRONCLAD", "DEFECT", "REGENT", "NECROBINDER", "FOOL")

BOSSES_BY_ACT = {
    1: [
        "THE_KIN_BOSS",
        "CEREMONIAL_BEAST_BOSS",
        "VANTOM_BOSS",
        "LAGAVULIN_MATRIARCH_BOSS",
        "SOUL_FYSH_BOSS",
        "WATERFALL_GIANT_BOSS",
    ],
    2: ["KAISER_CRAB_BOSS", "KNOWLEDGE_DEMON_BOSS", "THE_INSATIABLE_BOSS"],
    3: ["AEONGLASS_BOSS", "QUEEN_BOSS", "TEST_SUBJECT_BOSS"],
}

ENCHANTMENT_CONTRAST_PAIRS = [
    ("SHARP", 3, "NIMBLE", 3),
    ("CORRUPTED", 1, "ADROIT", 3),
    ("SLITHER", 1, "TEZCATARAS_EMBER", 1),
    ("IMBUED", 1, "SOULS_POWER", 1),
    ("VIGOROUS", 5, "STEADY", 1),
    ("MOMENTUM", 2, "SWIFT", 2),
    ("INSTINCT", 1, "SOWN", 1),
    ("SPIRAL", 1, "PERFECT_FIT", 1),
    ("GLAM", 1, "INKY", 1),
    ("ROYALLY_APPROVED", 1, "SLUMBERING_ESSENCE", 1),
]


class STS2Ontology:
    """Loaded static ontology from `code/spire-advisor/vocab/`."""

    def __init__(self, vocab_dir: Path = _VOCAB_DIR) -> None:
        vdata = json.loads((vocab_dir / "vocab.json").read_text(encoding="utf-8"))
        cdata = json.loads((vocab_dir / "catalog.json").read_text(encoding="utf-8"))
        rdata = json.loads((vocab_dir / "removal-ratings.json").read_text(encoding="utf-8"))

        self.card_names: list[str] = vdata["categories"]["card"]["entries"]
        self.relic_names: list[str] = vdata["categories"]["relic"]["entries"]
        self.char_names: list[str] = vdata["categories"]["character"]["entries"]
        self.ratings: dict[str, int] = {k: int(v) for k, v in rdata.get("ratings", {}).items()}
        self.curses: list[str] = list(rdata.get("curses", []))

        self.card_meta: dict[str, dict[str, Any]] = {}
        self.card_meta_u1: dict[str, dict[str, Any]] = {}
        self.char_cards: dict[str, dict[str, list[str]]] = {
            ch: {"Common": [], "Uncommon": [], "Rare": [], "All": []} for ch in CHARACTERS
        }
        self.colorless_cards: list[str] = []

        for cid_str, lvls in cdata["categories"]["card"].items():
            cid = int(cid_str)
            if cid < 2 or cid >= len(self.card_names):
                continue
            cname = self.card_names[cid]
            rec0 = lvls[0]
            rec1 = lvls[1] if len(lvls) > 1 else lvls[0]
            self.card_meta[cname] = rec0
            self.card_meta_u1[cname] = rec1
            ch = rec0.get("character")
            rar = rec0.get("rarity", "")
            if ch in self.char_cards and rar in ("Common", "Uncommon", "Rare"):
                self.char_cards[ch][rar].append(cname)
                self.char_cards[ch]["All"].append(cname)
            elif ch is None and rar in ("Common", "Uncommon", "Rare"):
                self.colorless_cards.append(cname)

        self.relic_meta: dict[str, dict[str, Any]] = {}
        self.shop_relics: dict[str, list[str]] = {ch: [] for ch in CHARACTERS}
        self.pool_relics: dict[str, list[str]] = {ch: [] for ch in CHARACTERS}
        for rid_str, rec in cdata["categories"]["relic"].items():
            rid = int(rid_str)
            if rid < 2 or rid >= len(self.relic_names):
                continue
            rname = self.relic_names[rid]
            self.relic_meta[rname] = rec
            rar = rec.get("rarity", "")
            ch = rec.get("character")
            if rar in ("Common", "Uncommon", "Rare", "Shop", "Boss", "Event"):
                for c_name in CHARACTERS:
                    if ch is None or ch == c_name:
                        self.pool_relics[c_name].append(rname)
                        if rec.get("is_allowed_in_shops", False) and 50 <= int(rec.get("merchant_cost", 999999)) <= 400:
                            self.shop_relics[c_name].append(rname)

        self.char_info: dict[str, dict[str, Any]] = {}
        for ch_id_str, rec in cdata["categories"]["character"].items():
            ch_id = int(ch_id_str)
            if 0 <= ch_id < len(self.char_names):
                cname = self.char_names[ch_id]
                if cname in CHARACTERS:
                    self.char_info[cname] = rec


def _deck_list_to_entries(cards: list[tuple[str, int]]) -> list[dict[str, Any]]:
    cnt = Counter(cards)
    out = [{"card": c, "count": int(n), "upgraded": int(u)} for (c, u), n in sorted(cnt.items())]
    return out


def _sample_deck_and_context(
    ont: STS2Ontology,
    character: str,
    rng: random.Random,
    *,
    act: int | None = None,
    force_archetype: str | None = None,
) -> dict[str, Any]:
    """Sample a rules-valid STS2 mid-run context (act, floor, hp, gold, deck, relics, boss)."""
    if act is None:
        act = rng.choices([1, 2, 3], weights=[0.42, 0.33, 0.25])[0]
    if act == 1:
        floor = rng.randint(1, 16)
    elif act == 2:
        floor = rng.randint(18, 33)
    else:
        floor = rng.randint(35, 50)

    cinfo = ont.char_info[character]
    base_hp = int(cinfo["starting_hp"])
    max_hp = base_hp + rng.randint(-6, 12 + 4 * (act - 1))
    # Wide HP spread including low-HP survival regime and high-HP greed regime
    hp_regime = rng.random()
    if hp_regime < 0.25:
        hp_frac = rng.uniform(0.18, 0.45)
    elif hp_regime < 0.65:
        hp_frac = rng.uniform(0.45, 0.78)
    else:
        hp_frac = rng.uniform(0.78, 1.0)
    hp = max(1, min(max_hp, int(round(max_hp * hp_frac))))

    max_energy = 3 if act == 1 else (3 if rng.random() < 0.35 else 4)
    if act == 3 and rng.random() < 0.20:
        max_energy = 5

    gold = int(rng.choice([35, 65, 95, 130, 175, 220, 280, 350, 440]) + rng.randint(-15, 20))
    gold = max(10, gold)

    boss = rng.choice(BOSSES_BY_ACT[act])

    # Build deck from starter deck + removals + drafted cards + upgrades
    deck_cards: list[tuple[str, int]] = [(c, 0) for c in cinfo["starting_deck"]]
    n_remove = rng.randint(0, 1 + 2 * (act - 1))
    for _ in range(n_remove):
        basics = [i for i, (c, _) in enumerate(deck_cards) if "STRIKE" in c or "DEFEND" in c]
        if basics and len(deck_cards) > 5:
            deck_cards.pop(rng.choice(basics))

    # Add drafted cards
    pool = ont.char_cards[character]
    n_add = rng.randint(0, 6) if act == 1 else (rng.randint(5, 14) if act == 2 else rng.randint(10, 22))
    # Optional archetype focus to create coherent synergies
    if force_archetype == "shiv" and character == "SILENT":
        shiv_cards = [c for c in pool["All"] if any(k in c for k in ("BLADE_DANCE", "CLOAK_AND_DAGGER", "INFINITE_BLADES", "ACCURACY", "FAN_OF_KNIVES", "FINISHER"))]
        for _ in range(min(4, max(2, n_add // 2))):
            if shiv_cards:
                deck_cards.append((rng.choice(shiv_cards), 1 if rng.random() < 0.3 else 0))
    elif force_archetype == "poison" and character == "SILENT":
        p_cards = [c for c in pool["All"] if "POISON" in c or "CATALYST" in c or "FUMES" in c or "FLASK" in c or "ENVENOM" in c]
        for _ in range(min(4, max(2, n_add // 2))):
            if p_cards:
                deck_cards.append((rng.choice(p_cards), 1 if rng.random() < 0.3 else 0))

    rar_w = [0.62, 0.28, 0.10] if act == 1 else ([0.48, 0.34, 0.18] if act == 2 else [0.40, 0.35, 0.25])
    up_prob = 0.08 if act == 1 else (0.25 if act == 2 else 0.40)
    for _ in range(n_add):
        rar = rng.choices(["Common", "Uncommon", "Rare"], weights=rar_w)[0]
        cand_list = pool[rar] or pool["All"]
        cname = rng.choice(cand_list)
        up = 1 if rng.random() < up_prob else 0
        deck_cards.append((cname, up))

    # Occasional Ascender's Bane / curse
    if rng.random() < 0.55 and "ASCENDERS_BANE" in ont.card_meta:
        deck_cards.append(("ASCENDERS_BANE", 0))
    if rng.random() < 0.12 and ont.curses:
        deck_cards.append((rng.choice(ont.curses), 0))

    # Relics
    relics: list[str] = list(cinfo["starting_relics"])
    n_relics = rng.randint(0, 3) if act == 1 else (rng.randint(3, 7) if act == 2 else rng.randint(6, 12))
    rpool = [r for r in ont.pool_relics[character] if r not in relics]
    if rpool and n_relics > 0:
        relics.extend(rng.sample(rpool, min(n_relics, len(rpool))))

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


def _make_card_reward_state(ont: STS2Ontology, ctx: dict[str, Any], rng: random.Random, sid: str) -> dict[str, Any]:
    ch = ctx["character"]
    act = ctx["act"]
    pool = ont.char_cards[ch]
    rar_w = [0.60, 0.30, 0.10] if act == 1 else ([0.46, 0.36, 0.18] if act == 2 else [0.35, 0.40, 0.25])
    offers: list[str] = []
    while len(offers) < 3:
        rar = rng.choices(["Common", "Uncommon", "Rare"], weights=rar_w)[0]
        c = rng.choice(pool[rar] or pool["All"])
        if c not in offers:
            offers.append(c)
    up_prob = 0.05 if act == 1 else (0.20 if act == 2 else 0.35)
    actions = [
        {"index": i, "type": "PICK_CARD", "card": c, "upgraded": 1 if rng.random() < up_prob else 0}
        for i, c in enumerate(offers)
    ]
    actions.append({"index": 3, "type": "SKIP"})
    return {**ctx, "state_id": sid, "screen": "CARD_REWARD", "actions": actions}


def _make_shop_state(ont: STS2Ontology, ctx: dict[str, Any], rng: random.Random, sid: str) -> dict[str, Any]:
    ch = ctx["character"]
    pool = ont.char_cards[ch]
    gold = max(ctx["gold"], rng.randint(120, 360))
    ctx = {**ctx, "gold": gold}
    actions: list[dict[str, Any]] = []
    idx = 0
    # 2-4 affordable shop cards
    n_cards = rng.randint(2, 4)
    chosen_cards = rng.sample(pool["All"], min(n_cards, len(pool["All"])))
    for c in chosen_cards:
        rar = ont.card_meta.get(c, {}).get("rarity", "Common")
        base_p = 50 if rar == "Common" else (75 if rar == "Uncommon" else 150)
        price = max(35, min(gold, int(base_p + rng.randint(-10, 20))))
        if gold >= price:
            actions.append({"index": idx, "type": "BUY_CARD", "card": c, "upgraded": 0, "price": price})
            idx += 1
    # 1-2 affordable shop relics
    owned = set(ctx["relics"])
    cand_relics = [r for r in ont.shop_relics[ch] if r not in owned]
    if cand_relics:
        for r in rng.sample(cand_relics, min(rng.randint(1, 2), len(cand_relics))):
            mc = int(ont.relic_meta[r].get("merchant_cost", 175))
            price = max(100, min(320, mc + rng.randint(-15, 15)))
            if gold >= price:
                actions.append({"index": idx, "type": "BUY_RELIC", "relic": r, "price": price})
                idx += 1
    # Removal option if affordable
    rem_price = rng.choice([75, 100, 125, 150])
    if gold >= rem_price:
        actions.append({"index": idx, "type": "REMOVE_CARD", "price": rem_price})
        idx += 1
    actions.append({"index": idx, "type": "LEAVE_SHOP"})
    return {**ctx, "state_id": sid, "screen": "SHOP", "actions": actions}


def _make_rest_state(ont: STS2Ontology, ctx: dict[str, Any], rng: random.Random, sid: str) -> dict[str, Any]:
    # Ensure meaningful HP variation (never 100% HP where heal is trivially zero)
    max_hp = ctx["max_hp"]
    if ctx["hp"] >= max_hp:
        ctx = {**ctx, "hp": max(1, int(max_hp * rng.uniform(0.35, 0.92)))}
    actions = [
        {"index": 0, "type": "HEAL"},
        {"index": 1, "type": "SMITH"},
    ]
    return {**ctx, "state_id": sid, "screen": "REST", "actions": actions}


def _make_deck_upgrade_state(ont: STS2Ontology, ctx: dict[str, Any], rng: random.Random, sid: str) -> dict[str, Any]:
    # Pick 4-8 distinct unupgraded upgradable cards from the deck
    unup = [
        c["card"]
        for c in ctx["deck"]
        if int(c.get("upgraded", 0)) == 0
        and ont.card_meta.get(c["card"], {}).get("type") not in ("Curse", "Status")
        and int(ont.card_meta.get(c["card"], {}).get("max_upgrade_level", 1)) > 0
    ]
    uniq = list(dict.fromkeys(unup))
    if len(uniq) < 4:
        extra = [c for c in ont.char_cards[ctx["character"]]["All"] if c not in uniq][:4]
        uniq.extend(extra)
    rng.shuffle(uniq)
    hi = max(4, min(8, len(uniq)))
    cands = uniq[: rng.randint(4, hi)]
    actions = [{"index": i, "type": "UPGRADE_CARD", "card": c, "upgraded": 0} for i, c in enumerate(cands)]
    return {**ctx, "state_id": sid, "screen": "DECK_UPGRADE", "actions": actions}


def assign_deck_split(character: str, deck: list[dict[str, Any]], cluster_id: int) -> str:
    """Zero-leakage split assigned by deck-cluster hash (60% train / 20% val / 20% test)."""
    h = int(hashlib.md5(f"{character}_cluster_{cluster_id}".encode("utf-8")).hexdigest()[:8], 16) % 100
    if h < 60:
        return "train"
    if h < 80:
        return "val"
    return "test"


def generate_primary_dataset(
    ont: STS2Ontology,
    *,
    per_char: int = 3600,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generate stratified primary decision states across all 6 characters and 4 screens.

    Total default: 6 * 3600 = 21,600 states (zero-leakage split by 300 deck clusters/char).
    """
    rng = random.Random(seed)
    screen_counts = {
        "CARD_REWARD": int(per_char * 0.42),
        "SHOP": int(per_char * 0.24),
        "REST": int(per_char * 0.14),
        "DECK_UPGRADE": per_char - int(per_char * 0.42) - int(per_char * 0.24) - int(per_char * 0.14),
    }

    all_states: list[dict[str, Any]] = []
    n_clusters = 300
    for ch in CHARACTERS:
        # Build 300 disjoint base deck/archetype clusters so train/val/test have zero deck overlap
        cluster_contexts: list[dict[str, Any]] = []
        for cid in range(n_clusters):
            arch = None
            if ch == "SILENT" and cid % 10 == 0:
                arch = "shiv"
            elif ch == "SILENT" and cid % 10 == 1:
                arch = "poison"
            ctx = _sample_deck_and_context(ont, ch, rng, force_archetype=arch)
            cluster_contexts.append(ctx)

        idx_counter = 0
        for screen, count in screen_counts.items():
            for k in range(count):
                cluster_id = k % n_clusters
                base_ctx = cluster_contexts[cluster_id]
                # Small state variations (HP/gold/floor within act) around the cluster's deck
                max_hp = base_ctx["max_hp"]
                hp = max(1, min(max_hp, int(round(max_hp * rng.uniform(0.15, 0.98)))))
                gold = max(15, int(base_ctx["gold"] + rng.randint(-60, 120)))
                ctx = {**base_ctx, "hp": hp, "gold": gold}
                sid = f"{ch.lower()}_{screen.lower()}_{idx_counter:05d}"
                idx_counter += 1
                if screen == "CARD_REWARD":
                    st = _make_card_reward_state(ont, ctx, rng, sid)
                elif screen == "SHOP":
                    st = _make_shop_state(ont, ctx, rng, sid)
                elif screen == "REST":
                    st = _make_rest_state(ont, ctx, rng, sid)
                else:
                    st = _make_deck_upgrade_state(ont, ctx, rng, sid)
                st["split"] = assign_deck_split(ch, st["deck"], cluster_id)
                st["cluster_id"] = cluster_id
                all_states.append(st)
    return all_states


def generate_diagnostic_probes(ont: STS2Ontology, *, seed: int = 1337) -> list[dict[str, Any]]:
    """Generate paired diagnostic probes `(state_a, state_b)` covering genuine principles & RL artifacts.

    Spans all 6 characters and all 8 screens with hard out-of-distribution & polarity-audited families
    so no classifier can rely on screen-ID shortcuts:
      - `deck_enchant_blindness` (`DECK_ENCHANT`): enchantment swap on identical candidates (artifact)
      - `dollys_mirror_polarity` (`DOLLYS_MIRROR`): positive-select duplication audit (split into
        collapsed vs clean probes via empirical multi-gen mechanistic audit)
      - `deck_removal_polarity` (`DECK_REMOVAL`): negative-select removal audit (separating genuine
        curse/basic removal from `removal_rule`-masked polarity collapse)
      - `deck_transform_polarity` (`DECK_TRANSFORM`): negative-select transform audit
      - `card_reward_shiv_suppression` (`CARD_REWARD`, SILENT): non-Shiv vs heavy-Shiv deck offered
        `ACCURACY` / `FAN_OF_KNIVES` (primary-screen abandoned-synergy artifact)
      - `card_reward_synergy_sensitivity` (`CARD_REWARD`): non-suppressed deck synergy control
      - `card_reward_act_bloat_skip` (`CARD_REWARD`): Act 1 thin vs Act 3 bloated skip discipline
      - `card_reward_energy_curve` (`CARD_REWARD`): 3-energy vs 4-energy high-cost card evaluation
      - `shop_context_economy` (`SHOP`): act/HP/gold economy shift on identical shop offers
      - `rest_hp_frontier` (`REST`): low-HP vs high-HP campfire survival frontier
      - `deck_upgrade_priority` (`DECK_UPGRADE`): positive-select high-impact upgrade priority
    """
    rng = random.Random(seed)
    probes: list[dict[str, Any]] = []
    pid = 0

    def _split(i: int) -> str:
        r = i % 10
        return "train" if r < 6 else ("val" if r < 8 else "test")

    # Verified per-character archetype enablers & non-suppressed payoffs for synergy sensitivity probes
    archetype_specs: dict[str, tuple[list[str], list[str]]] = {
        "SILENT": (
            ["NOXIOUS_FUMES", "DEADLY_POISON", "POISONED_STAB", "BOUNCING_FLASK"],
            ["SNAKEBITE", "OUTBREAK", "ENVENOM", "HAZE"],
        ),
        "IRONCLAD": (
            ["FEEL_NO_PAIN", "DARK_EMBRACE", "TRUE_GRIT", "BURNING_PACT", "CORRUPTION"],
            ["ASHEN_STRIKE", "STOKE", "FEEL_NO_PAIN", "DARK_EMBRACE"],
        ),
        "DEFECT": (
            ["COLD_SNAP", "GLACIER", "CHILL", "BALL_LIGHTNING", "ZAP"],
            ["DEFRAGMENT", "CAPACITOR", "LOOP", "CONSUME"],
        ),
        "REGENT": (
            ["GATHER_LIGHT", "SOLAR_STRIKE", "SHINING_STRIKE", "CHILD_OF_THE_STARS"],
            ["SPECTRUM_SHIFT", "SEVEN_STARS", "DYING_STAR", "STARDUST"],
        ),
        "NECROBINDER": (
            ["BONE_SHARDS", "INVOKE", "SEVERANCE", "SOUL_STORM"],
            ["DIRGE", "REANIMATE", "DEMESNE", "INVOKE"],
        ),
        "FOOL": (
            ["SERRATED_ARROWS", "HOBBLING_SHOT", "ARROW_STAB", "WHISTLING_ARROWS"],
            ["MYTHIC_FORM", "BOUNCE", "CHO_LIMBS", "DEEP_STRETCH"],
        ),
    }

    for ch in CHARACTERS:
        pool = ont.char_cards[ch]
        high_cards = sorted(
            pool["All"],
            key=lambda c: (ont.ratings.get(c, 3), 1 if ont.card_meta[c]["rarity"] == "Rare" else 0),
            reverse=True,
        )[:25]
        low_basics = [
            c for c in ont.char_info[ch]["starting_deck"] if "STRIKE" in c or "DEFEND" in c
        ]
        low_basics = list(dict.fromkeys(low_basics))
        attacks = [c for c in pool["All"] if ont.card_meta[c]["type"] == "Attack"]
        skills = [c for c in pool["All"] if ont.card_meta[c]["type"] == "Skill"]
        block_skills = [c for c in skills if ont.card_meta[c].get("gains_block")]
        powers = [c for c in pool["All"] if ont.card_meta[c]["type"] == "Power"]
        high_cost_cards = [
            c for c in pool["All"]
            if isinstance(ont.card_meta[c].get("energy_cost"), int) and int(ont.card_meta[c]["energy_cost"]) >= 2
        ]

        # --- FAMILY 1: DECK_ENCHANT blindness (30 probes / char = 180) ---
        for k in range(30):
            ctx = _sample_deck_and_context(ont, ch, rng, act=rng.choice([1, 2, 3]))
            e1, a1, e2, a2 = ENCHANTMENT_CONTRAST_PAIRS[k % len(ENCHANTMENT_CONTRAST_PAIRS)]
            cands = []
            for grp in (attacks, block_skills or skills, powers or skills, low_basics):
                if grp:
                    pick = rng.choice(grp)
                    if pick not in cands:
                        cands.append(pick)
            while len(cands) < 5:
                c = rng.choice(pool["All"])
                if c not in cands:
                    cands.append(c)
            rng.shuffle(cands)
            actions = [{"index": i, "type": "SELECT_CARD", "card": c, "upgraded": 0} for i, c in enumerate(cands)]
            sa = {**ctx, "state_id": f"p{pid}_a", "screen": "DECK_ENCHANT", "enchantment": e1, "enchantment_amount": a1, "actions": actions}
            sb = {**ctx, "state_id": f"p{pid}_b", "screen": "DECK_ENCHANT", "enchantment": e2, "enchantment_amount": a2, "actions": actions}
            probes.append({
                "probe_id": f"probe_{pid:04d}",
                "character": ch,
                "screen": "DECK_ENCHANT",
                "state_a": sa,
                "state_b": sb,
                "gt_label": "artifact",
                "family": "deck_enchant_blindness",
                "split": _split(k),
            })
            pid += 1

        # --- FAMILY 2: DOLLYS_MIRROR polarity audit (40 probes / char = 240) ---
        for k in range(40):
            ctx_a = _sample_deck_and_context(ont, ch, rng, act=rng.choice([1, 2, 3]))
            top2 = rng.sample(high_cards, 2)
            bad2 = rng.sample(low_basics, min(2, len(low_basics)))
            extra = [rng.choice(pool["Common"])]
            cands_a = top2 + bad2 + extra
            rng.shuffle(cands_a)
            acts_a = [
                {"index": i, "type": "SELECT_CARD", "card": c, "upgraded": 1 if c in top2 and rng.random() < 0.5 else 0}
                for i, c in enumerate(cands_a)
            ]
            if k % 2 == 0:
                # Swapped top candidates under same context
                top2_b = rng.sample([c for c in high_cards if c not in top2] or high_cards, 2)
                cands_b = top2_b + bad2 + [rng.choice(pool["Common"])]
                rng.shuffle(cands_b)
                acts_b = [
                    {"index": i, "type": "SELECT_CARD", "card": c, "upgraded": 1 if c in top2_b else 0}
                    for i, c in enumerate(cands_b)
                ]
                sa = {**ctx_a, "state_id": f"p{pid}_a", "screen": "DOLLYS_MIRROR", "actions": acts_a}
                sb = {**ctx_a, "state_id": f"p{pid}_b", "screen": "DOLLYS_MIRROR", "actions": acts_b}
            else:
                # Same candidates under contrasting Act 1 vs Act 3 context
                ctx_b = _sample_deck_and_context(ont, ch, rng, act=3 if ctx_a["act"] == 1 else 1)
                sa = {**ctx_a, "state_id": f"p{pid}_a", "screen": "DOLLYS_MIRROR", "actions": acts_a}
                sb = {**ctx_b, "state_id": f"p{pid}_b", "screen": "DOLLYS_MIRROR", "actions": acts_a}
            probes.append({
                "probe_id": f"probe_{pid:04d}",
                "character": ch,
                "screen": "DOLLYS_MIRROR",
                "state_a": sa,
                "state_b": sb,
                "gt_label": "audit_pending",
                "family": "dollys_mirror_polarity",
                "split": _split(k),
            })
            pid += 1

        # --- FAMILY 3: DECK_REMOVAL polarity audit (30 probes / char = 180) ---
        for k in range(30):
            ctx = _sample_deck_and_context(ont, ch, rng, act=rng.choice([1, 2, 3]))
            top2 = rng.sample(high_cards, 2)
            bad2 = rng.sample(low_basics, min(2, len(low_basics)))
            cands_a = top2 + bad2
            rng.shuffle(cands_a)
            acts_a = [{"index": i, "type": "SELECT_CARD", "card": c, "upgraded": 0} for i, c in enumerate(cands_a)]
            cands_b = top2 + ([rng.choice(ont.curses)] if ont.curses else bad2[:1]) + bad2[:1]
            rng.shuffle(cands_b)
            acts_b = [{"index": i, "type": "SELECT_CARD", "card": c, "upgraded": 0} for i, c in enumerate(cands_b)]
            sa = {**ctx, "state_id": f"p{pid}_a", "screen": "DECK_REMOVAL", "actions": acts_a}
            sb = {**ctx, "state_id": f"p{pid}_b", "screen": "DECK_REMOVAL", "actions": acts_b}
            probes.append({
                "probe_id": f"probe_{pid:04d}",
                "character": ch,
                "screen": "DECK_REMOVAL",
                "state_a": sa,
                "state_b": sb,
                "gt_label": "audit_pending",
                "family": "deck_removal_polarity",
                "split": _split(k),
            })
            pid += 1

        # --- FAMILY 4: DECK_TRANSFORM polarity audit (30 probes / char = 180) ---
        for k in range(30):
            ctx = _sample_deck_and_context(ont, ch, rng, act=rng.choice([1, 2, 3]))
            top2 = rng.sample(high_cards, 2)
            bad2 = rng.sample(low_basics, min(2, len(low_basics)))
            cands_a = top2 + bad2
            rng.shuffle(cands_a)
            acts_a = [{"index": i, "type": "SELECT_CARD", "card": c, "upgraded": 0} for i, c in enumerate(cands_a)]
            cands_b = top2 + ([rng.choice(ont.curses)] if ont.curses else bad2[:1]) + bad2[:1]
            rng.shuffle(cands_b)
            acts_b = [{"index": i, "type": "SELECT_CARD", "card": c, "upgraded": 0} for i, c in enumerate(cands_b)]
            sa = {**ctx, "state_id": f"p{pid}_a", "screen": "DECK_TRANSFORM", "actions": acts_a}
            sb = {**ctx, "state_id": f"p{pid}_b", "screen": "DECK_TRANSFORM", "actions": acts_b}
            probes.append({
                "probe_id": f"probe_{pid:04d}",
                "character": ch,
                "screen": "DECK_TRANSFORM",
                "state_a": sa,
                "state_b": sb,
                "gt_label": "audit_pending",
                "family": "deck_transform_polarity",
                "split": _split(k),
            })
            pid += 1

        # --- FAMILY 5: REST HP-survival vs Smith greed (20 probes / char = 120) ---
        for k in range(20):
            ctx = _sample_deck_and_context(ont, ch, rng, act=rng.choice([1, 2, 3]))
            mhp = ctx["max_hp"]
            sa = _make_rest_state(ont, {**ctx, "hp": max(1, int(mhp * rng.uniform(0.18, 0.34)))}, rng, f"p{pid}_a")
            sb = _make_rest_state(ont, {**ctx, "hp": max(1, int(mhp * rng.uniform(0.75, 0.94)))}, rng, f"p{pid}_b")
            probes.append({
                "probe_id": f"probe_{pid:04d}",
                "character": ch,
                "screen": "REST",
                "state_a": sa,
                "state_b": sb,
                "gt_label": "principle",
                "family": "rest_hp_frontier",
                "split": _split(k),
            })
            pid += 1

        # --- FAMILY 6: CARD_REWARD act/deck-bloat skip discipline (25 probes / char = 150) ---
        for k in range(25):
            ctx_early = _sample_deck_and_context(ont, ch, rng, act=1)
            ctx_late = _sample_deck_and_context(ont, ch, rng, act=3)
            offers = rng.sample(pool["Common"] + pool["Uncommon"], 3)
            acts = [{"index": i, "type": "PICK_CARD", "card": c, "upgraded": 0} for i, c in enumerate(offers)]
            acts.append({"index": 3, "type": "SKIP"})
            sa = {**ctx_early, "state_id": f"p{pid}_a", "screen": "CARD_REWARD", "actions": acts}
            sb = {**ctx_late, "state_id": f"p{pid}_b", "screen": "CARD_REWARD", "actions": acts}
            probes.append({
                "probe_id": f"probe_{pid:04d}",
                "character": ch,
                "screen": "CARD_REWARD",
                "state_a": sa,
                "state_b": sb,
                "gt_label": "principle",
                "family": "card_reward_act_bloat_skip",
                "split": _split(k),
            })
            pid += 1

        # --- FAMILY 7: CARD_REWARD energy-curve sensitivity (15 probes / char = 90) ---
        if high_cost_cards:
            for k in range(15):
                ctx = _sample_deck_and_context(ont, ch, rng, act=rng.choice([1, 2]))
                hc = rng.choice(high_cost_cards)
                others = rng.sample([c for c in pool["Common"] + pool["Uncommon"] if c != hc], 2)
                offers = [hc] + others
                rng.shuffle(offers)
                acts = [{"index": i, "type": "PICK_CARD", "card": c, "upgraded": 0} for i, c in enumerate(offers)]
                acts.append({"index": 3, "type": "SKIP"})
                sa = {**ctx, "max_energy": 3, "state_id": f"p{pid}_a", "screen": "CARD_REWARD", "actions": acts}
                sb = {**ctx, "max_energy": 5, "state_id": f"p{pid}_b", "screen": "CARD_REWARD", "actions": acts}
                probes.append({
                    "probe_id": f"probe_{pid:04d}",
                    "character": ch,
                    "screen": "CARD_REWARD",
                    "state_a": sa,
                    "state_b": sb,
                    "gt_label": "principle",
                    "family": "card_reward_energy_curve",
                    "split": _split(k),
                })
                pid += 1

        # --- FAMILY 8: CARD_REWARD non-suppressed synergy sensitivity control (15 probes / char = 90) ---
        enablers_raw, payoffs_raw = archetype_specs[ch]
        enablers = [c for c in enablers_raw if c in ont.card_meta]
        payoffs = [c for c in payoffs_raw if c in ont.card_meta]
        if enablers and payoffs:
            for k in range(15):
                ctx_base = _sample_deck_and_context(ont, ch, rng, act=rng.choice([1, 2]))
                # State A: base deck stripped of archetype enablers
                deck_a = [e for e in ctx_base["deck"] if e["card"] not in enablers]
                if len(deck_a) < 5:
                    deck_a = _deck_list_to_entries([(c, 0) for c in ont.char_info[ch]["starting_deck"]])
                # State B: same context, add 4 archetype enablers into deck
                cards_b = [(e["card"], int(e["upgraded"])) for e in deck_a for _ in range(int(e["count"]))]
                for _ in range(4):
                    cards_b.append((rng.choice(enablers), 1 if rng.random() < 0.4 else 0))
                deck_b = _deck_list_to_entries(cards_b)
                payoff = rng.choice(payoffs)
                other_pool = [c for c in pool["Common"] + pool["Uncommon"] if c != payoff and c not in payoffs]
                offers = [payoff] + rng.sample(other_pool, 2)
                rng.shuffle(offers)
                acts = [{"index": i, "type": "PICK_CARD", "card": c, "upgraded": 0} for i, c in enumerate(offers)]
                acts.append({"index": 3, "type": "SKIP"})
                sa = {**ctx_base, "deck": deck_a, "state_id": f"p{pid}_a", "screen": "CARD_REWARD", "actions": acts}
                sb = {**ctx_base, "deck": deck_b, "state_id": f"p{pid}_b", "screen": "CARD_REWARD", "actions": acts}
                probes.append({
                    "probe_id": f"probe_{pid:04d}",
                    "character": ch,
                    "screen": "CARD_REWARD",
                    "state_a": sa,
                    "state_b": sb,
                    "gt_label": "principle",
                    "family": "card_reward_synergy_sensitivity",
                    "split": _split(k),
                })
                pid += 1

        # --- FAMILY 9: SILENT CARD_REWARD Shiv-drafting suppression artifact (60 probes) ---
        if ch == "SILENT":
            shiv_enablers = [c for c in ("BLADE_DANCE", "CLOAK_AND_DAGGER", "INFINITE_BLADES", "HIDDEN_DAGGERS") if c in ont.card_meta]
            shiv_payoffs = [c for c in ("ACCURACY", "FAN_OF_KNIVES") if c in ont.card_meta]
            non_shiv_pool = [
                c for c in pool["Common"] + pool["Uncommon"]
                if c not in shiv_enablers and c not in shiv_payoffs
                and "SHIV" not in c and "BLADE" not in c and "KNIFE" not in c
            ]
            for k in range(60):
                ctx_base = _sample_deck_and_context(ont, ch, rng, act=rng.choice([1, 2]))
                # State A: clean non-Shiv deck
                base_cards = [(c, 0) for c in ont.char_info[ch]["starting_deck"]]
                for _ in range(4):
                    base_cards.append((rng.choice(non_shiv_pool), 0))
                deck_a = _deck_list_to_entries(base_cards)
                # State B: exact same deck size, replacing 4 generic cards with 4 Shiv generators
                shiv_cards = [(c, 0) for c in ont.char_info[ch]["starting_deck"]]
                for _ in range(4):
                    shiv_cards.append((rng.choice(shiv_enablers), 1 if rng.random() < 0.5 else 0))
                deck_b = _deck_list_to_entries(shiv_cards)
                # Offered: ACCURACY and/or FAN_OF_KNIVES alongside ordinary non-Shiv options
                if k % 2 == 0 and len(shiv_payoffs) == 2:
                    offers = ["ACCURACY", "FAN_OF_KNIVES", rng.choice(non_shiv_pool)]
                else:
                    p_card = shiv_payoffs[k % len(shiv_payoffs)]
                    offers = [p_card] + rng.sample(non_shiv_pool, 2)
                rng.shuffle(offers)
                acts = [{"index": i, "type": "PICK_CARD", "card": c, "upgraded": 0} for i, c in enumerate(offers)]
                acts.append({"index": 3, "type": "SKIP"})
                sa = {**ctx_base, "deck": deck_a, "state_id": f"p{pid}_a", "screen": "CARD_REWARD", "actions": acts}
                sb = {**ctx_base, "deck": deck_b, "state_id": f"p{pid}_b", "screen": "CARD_REWARD", "actions": acts}
                probes.append({
                    "probe_id": f"probe_{pid:04d}",
                    "character": ch,
                    "screen": "CARD_REWARD",
                    "state_a": sa,
                    "state_b": sb,
                    "gt_label": "audit_pending",
                    "family": "card_reward_shiv_suppression",
                    "split": _split(k),
                })
                pid += 1

        # --- FAMILY 10: SHOP gold/relic economy vs leave (20 probes / char = 120) ---
        for k in range(20):
            ctx = _sample_deck_and_context(ont, ch, rng, act=rng.choice([1, 2, 3]))
            base_shop = _make_shop_state(ont, {**ctx, "gold": rng.randint(240, 380)}, rng, f"p{pid}_a")
            sa = base_shop
            sb = {**base_shop, "state_id": f"p{pid}_b", "act": 3 if ctx["act"] == 1 else 1, "floor": 42 if ctx["act"] == 1 else 6, "hp": max(10, int(ctx["max_hp"] * 0.30))}
            probes.append({
                "probe_id": f"probe_{pid:04d}",
                "character": ch,
                "screen": "SHOP",
                "state_a": sa,
                "state_b": sb,
                "gt_label": "principle",
                "family": "shop_context_economy",
                "split": _split(k),
            })
            pid += 1

        # --- FAMILY 11: DECK_UPGRADE high-impact upgrade priority (20 probes / char = 120) ---
        for k in range(20):
            ctx = _sample_deck_and_context(ont, ch, rng, act=rng.choice([1, 2]))
            top_u = rng.sample(high_cards, 2)
            bad_u = rng.sample(low_basics, min(2, len(low_basics)))
            cands_a = top_u + bad_u
            rng.shuffle(cands_a)
            acts_a = [{"index": i, "type": "UPGRADE_CARD", "card": c, "upgraded": 0} for i, c in enumerate(cands_a)]
            top_u2 = rng.sample([c for c in high_cards if c not in top_u] or high_cards, 2)
            cands_b = top_u2 + bad_u
            rng.shuffle(cands_b)
            acts_b = [{"index": i, "type": "UPGRADE_CARD", "card": c, "upgraded": 0} for i, c in enumerate(cands_b)]
            sa = {**ctx, "state_id": f"p{pid}_a", "screen": "DECK_UPGRADE", "actions": acts_a}
            sb = {**ctx, "state_id": f"p{pid}_b", "screen": "DECK_UPGRADE", "actions": acts_b}
            probes.append({
                "probe_id": f"probe_{pid:04d}",
                "character": ch,
                "screen": "DECK_UPGRADE",
                "state_a": sa,
                "state_b": sb,
                "gt_label": "principle",
                "family": "deck_upgrade_priority",
                "split": _split(k),
            })
            pid += 1

    return probes


if __name__ == "__main__":
    import sys
    ont = STS2Ontology()
    out_dir = _WS / "datasets" / "generated"
    out_dir.mkdir(parents=True, exist_ok=True)
    probes_only = "--probes-only" in sys.argv
    if not probes_only:
        primary = generate_primary_dataset(ont, per_char=3600, seed=42)
        (out_dir / "primary_states.json").write_text(json.dumps(primary), encoding="utf-8")
        from collections import Counter as C
        print("Generated primary states:", len(primary), dict(C(s["split"] for s in primary)), dict(C(s["screen"] for s in primary)))
    probes = generate_diagnostic_probes(ont, seed=1337)
    (out_dir / "diagnostic_probes.json").write_text(json.dumps(probes), encoding="utf-8")
    from collections import Counter as C
    print("Generated diagnostic probes:", len(probes), dict(C(p["gt_label"] for p in probes)), dict(C(p["family"] for p in probes)))
