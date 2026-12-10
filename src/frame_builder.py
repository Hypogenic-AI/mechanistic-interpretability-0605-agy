"""Exact pure-Python state_dict -> SpireHost binary OBS Frame encoder.

Converts canonical decision state dicts (matching ``scoring/interface.md``) into
schema-valid SpireHost v1 binary OBS frames compatible with ALL SpireNet
checkpoints (`v1.1`, `v2.0`, `v2.1`, `v2.2`, and `calc6r6`), including all
optional trailer tables (`FORECAST`, `CALC`, `STRUCT_REF`, `PUBLIC_V2`,
`CALC5`, `CALC6`, `CALC6R6`).
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_WS = Path(__file__).resolve().parent.parent
_SERVER_DIR = _WS / "code" / "spire-advisor" / "server"
if str(_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVER_DIR))

from spire import schema as S
from spire.proto import Frame, fnv1a32, parse_frame
from spire.vocab import Catalog, Vocab


def _i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


ACT_ID_BY_INDEX = {
    1: "OVERGROWTH",
    2: "HIVE",
    3: "GLORY",
}

BOSS_TO_ACT_ID = {
    "CEREMONIAL_BEAST_BOSS": "OVERGROWTH",
    "THE_KIN_BOSS": "OVERGROWTH",
    "VANTOM_BOSS": "OVERGROWTH",
    "LAGAVULIN_MATRIARCH_BOSS": "UNDERDOCKS",
    "SOUL_FYSH_BOSS": "UNDERDOCKS",
    "WATERFALL_GIANT_BOSS": "UNDERDOCKS",
    "KAISER_CRAB_BOSS": "HIVE",
    "KNOWLEDGE_DEMON_BOSS": "HIVE",
    "THE_INSATIABLE_BOSS": "HIVE",
    "AEONGLASS_BOSS": "GLORY",
    "QUEEN_BOSS": "GLORY",
    "TEST_SUBJECT_BOSS": "GLORY",
}

DEFAULT_BOSS_BY_ACT = {
    1: "THE_KIN_BOSS",
    2: "KAISER_CRAB_BOSS",
    3: "QUEEN_BOSS",
}

KEYWORD_TO_BIT = {
    "Exhaust": 1 << 0,
    "Ethereal": 1 << 1,
    "Innate": 1 << 2,
    "Unplayable": 1 << 3,
    "Retain": 1 << 4,
    "Sly": 1 << 5,
    "Eternal": 1 << 6,
}


def _vid(vocab: Vocab, cat: str, name: str | None) -> int:
    if not name or cat not in vocab.categories:
        return 0
    return int(vocab[cat].index.get(str(name), 0))


def _card_static_fields(
    vocab: Vocab, catalog: Catalog | None, card_name: str, upgraded: int
) -> tuple[int, int, int, int, int]:
    """Return (card_id, energy_cost, cost_flags, star_cost, keyword_bits)."""
    cid = _vid(vocab, "card", card_name)
    if catalog is None or cid <= 1 or "card" not in catalog.entries or cid not in catalog.entries["card"]:
        return cid, 1, 0, 0, 0
    lvls = catalog.entries["card"][cid]
    lvl_idx = min(max(0, int(upgraded)), len(lvls) - 1)
    rec = lvls[lvl_idx]
    ecost = rec.get("energy_cost", 1)
    if not isinstance(ecost, int):
        ecost = 1
    cflags = 0
    if rec.get("costs_x"):
        cflags |= int(S.CostFlag.COSTS_X)
        ecost = 0
    scost = rec.get("star_cost", 0)
    if not isinstance(scost, int) or scost < 0:
        scost = 0
    if scost > 0:
        cflags |= int(S.CostFlag.STAR_VISIBLE)
    if rec.get("star_x"):
        cflags |= int(S.CostFlag.STAR_X) | int(S.CostFlag.STAR_VISIBLE)
    kw_bits = 0
    for kw in rec.get("keywords") or ():
        kw_bits |= KEYWORD_TO_BIT.get(str(kw), 0)
    return cid, max(0, ecost), cflags, scost, kw_bits


def build_obs_frame_bytes(
    state: Mapping[str, Any],
    vocab: Vocab,
    catalog: Catalog | None = None,
    *,
    tok_cfg: Any = None,
    episode_id: int = 1,
    step_id: int = 0,
    ascension: int = 10,
) -> bytes:
    """Encode a canonical decision ``state`` dict into a binary SpireHost OBS frame."""
    screen = str(state.get("screen", "CARD_REWARD"))
    character = str(state.get("character", "SILENT"))
    act = int(state.get("act", 1))
    floor = int(state.get("floor", max(1, (act - 1) * 17 + 4)))
    hp = int(state.get("hp", 60))
    max_hp = max(1, int(state.get("max_hp", max(hp, 70))))
    gold = int(state.get("gold", 100))
    max_energy = int(state.get("max_energy", 3))
    boss_name = str(state.get("boss", DEFAULT_BOSS_BY_ACT.get(act, "THE_KIN_BOSS")))
    deck = state.get("deck", [])
    relics = state.get("relics", [])
    actions = state.get("actions", [])

    char_id = _vid(vocab, "character", character)
    act_name = BOSS_TO_ACT_ID.get(boss_name, ACT_ID_BY_INDEX.get(act, "OVERGROWTH"))
    act_id = _vid(vocab, "act", act_name)
    boss_id = _vid(vocab, "encounter", boss_name)
    deck_pile_id = _vid(vocab, "enum:PileType", "Deck")

    gvals = np.zeros(S.GLOBAL_LEN, dtype=np.int32)
    gvals[int(S.G.N_SEATS)] = 1
    gvals[int(S.G.VIEW_MODE)] = int(S.ViewMode.SEAT)
    gvals[int(S.G.VIEW_SEAT)] = 0
    gvals[int(S.G.ACTING_SEAT)] = 0
    gvals[int(S.G.ASCENSION)] = ascension
    gvals[int(S.G.GAME_MODE)] = _vid(vocab, "enum:GameMode", "Standard")
    gvals[int(S.G.ACT_INDEX)] = max(0, act - 1)
    gvals[int(S.G.ACT_ID)] = act_id
    gvals[int(S.G.ACT_FLOOR)] = max(1, floor - 17 * max(0, act - 1))
    gvals[int(S.G.TOTAL_FLOOR)] = floor
    gvals[int(S.G.MAP_ROWS)] = 16
    gvals[int(S.G.CUR_ROW)] = min(15, max(0, floor - 17 * max(0, act - 1) - 1))
    gvals[int(S.G.BOSS_ENCOUNTER)] = boss_id
    gvals[int(S.G.IN_COMBAT)] = 0
    gvals[int(S.G.PLAYERS_ALIVE)] = 1
    gvals[int(S.G.COMBATS_WON)] = max(0, floor - 1)
    gvals[int(S.G.ELITES_WON)] = max(0, (floor - 5) // 8)
    gvals[int(S.G.BOSSES_WON)] = max(0, act - 1)
    gvals[int(S.G.LAST_WON_TOTAL_FLOOR)] = max(-1, floor - 1)

    if screen == "CARD_REWARD":
        gvals[int(S.G.KIND)] = int(S.Kind.CARD_REWARD)
        gvals[int(S.G.ROOM_TYPE)] = _vid(vocab, "enum:RoomType", "Monster")
        gvals[int(S.G.CARD_REWARD_FLAGS)] = int(S.CardRewardFlag.CAN_SKIP)
    elif screen == "SHOP":
        gvals[int(S.G.KIND)] = int(S.Kind.SHOP)
        gvals[int(S.G.ROOM_TYPE)] = _vid(vocab, "enum:RoomType", "Shop")
    elif screen == "REST":
        gvals[int(S.G.KIND)] = int(S.Kind.REST)
        gvals[int(S.G.ROOM_TYPE)] = _vid(vocab, "enum:RoomType", "RestSite")
        gvals[int(S.G.REST_FLAGS)] = int(S.RestFlag.HAS_OPTIONS)
    elif screen in ("DECK_UPGRADE", "DECK_ENCHANT", "DECK_REMOVAL", "DECK_TRANSFORM", "DOLLYS_MIRROR"):
        gvals[int(S.G.KIND)] = int(S.Kind.CARD_SELECT)
        gvals[int(S.G.SEL_MIN)] = 1
        gvals[int(S.G.SEL_MAX)] = 1
        gvals[int(S.G.SEL_COUNT)] = 0
        if screen == "DECK_UPGRADE":
            gvals[int(S.G.KIND_SUB)] = int(S.CardSelectSub.DECK_UPGRADE)
            gvals[int(S.G.PROMPT_KEY)] = _vid(vocab, "prompt_key", "card_selection/TO_UPGRADE")
            gvals[int(S.G.ROOM_TYPE)] = _vid(vocab, "enum:RoomType", "RestSite")
        elif screen == "DECK_ENCHANT":
            gvals[int(S.G.KIND_SUB)] = int(S.CardSelectSub.DECK_ENCHANT)
            gvals[int(S.G.PROMPT_KEY)] = _vid(vocab, "prompt_key", "card_selection/TO_ENCHANT")
            gvals[int(S.G.ROOM_TYPE)] = _vid(vocab, "enum:RoomType", "Event")
            ench_name = str(state.get("enchantment", "SHARP"))
            ench_amt = int(state.get("enchantment_amount", 3))
            gvals[int(S.G.SEL_ENCHANT_ID)] = _vid(vocab, "enchantment", ench_name)
            gvals[int(S.G.SEL_ENCHANT_AMOUNT)] = ench_amt
        elif screen == "DECK_REMOVAL":
            gvals[int(S.G.KIND_SUB)] = int(S.CardSelectSub.DECK_REMOVAL)
            gvals[int(S.G.PROMPT_KEY)] = _vid(vocab, "prompt_key", "card_selection/TO_REMOVE")
            gvals[int(S.G.ROOM_TYPE)] = _vid(vocab, "enum:RoomType", "Shop")
        elif screen == "DECK_TRANSFORM":
            gvals[int(S.G.KIND_SUB)] = int(S.CardSelectSub.DECK_TRANSFORM)
            gvals[int(S.G.PROMPT_KEY)] = _vid(vocab, "prompt_key", "card_selection/TO_TRANSFORM")
            gvals[int(S.G.ROOM_TYPE)] = _vid(vocab, "enum:RoomType", "Event")
        elif screen == "DOLLYS_MIRROR":
            gvals[int(S.G.KIND_SUB)] = int(S.CardSelectSub.DECK_GENERIC)
            gvals[int(S.G.PROMPT_KEY)] = _vid(vocab, "prompt_key", "relics/DOLLYS_MIRROR.selectionScreenPrompt")
            gvals[int(S.G.PROMPT_SOURCE_CAT)] = int(S.RefCategory.RELIC)
            gvals[int(S.G.PROMPT_SOURCE_ID)] = _vid(vocab, "relic", "DOLLYS_MIRROR")
            gvals[int(S.G.ROOM_TYPE)] = _vid(vocab, "enum:RoomType", "Shop")
    else:
        gvals[int(S.G.KIND)] = int(S.Kind.CARD_REWARD)

    tables: list[np.ndarray] = [np.zeros((0, S.N_COLS[t]), dtype=np.int32) for t in range(S.N_TABLES)]

    # Table.CREATURES (player row 0)
    cre_arr = np.zeros((1, S.N_COLS[int(S.Table.CREATURES)]), dtype=np.int32)
    cre_arr[0, int(S.CreatureCol.KIND)] = int(S.CreatureKind.PLAYER)
    cre_arr[0, int(S.CreatureCol.SEAT)] = 0
    cre_arr[0, int(S.CreatureCol.MODEL_ID)] = char_id
    cre_arr[0, int(S.CreatureCol.HP)] = hp
    cre_arr[0, int(S.CreatureCol.MAX_HP)] = max_hp
    cre_arr[0, int(S.CreatureCol.ALIVE)] = 1
    cre_arr[0, int(S.CreatureCol.HITTABLE)] = 1
    tables[int(S.Table.CREATURES)] = cre_arr

    # Table.SEATS
    deck_count = sum(max(1, int(c.get("count", 1))) for c in deck)
    seat_arr = np.zeros((1, S.N_COLS[int(S.Table.SEATS)]), dtype=np.int32)
    seat_arr[0, int(S.SeatCol.SEAT)] = 0
    seat_arr[0, int(S.SeatCol.CHARACTER_ID)] = char_id
    seat_arr[0, int(S.SeatCol.CREATURE_ROW)] = 0
    seat_arr[0, int(S.SeatCol.PRIVATE_VISIBLE)] = 1
    seat_arr[0, int(S.SeatCol.ALIVE)] = 1
    seat_arr[0, int(S.SeatCol.HP)] = hp
    seat_arr[0, int(S.SeatCol.MAX_HP)] = max_hp
    seat_arr[0, int(S.SeatCol.GOLD)] = gold
    seat_arr[0, int(S.SeatCol.POTION_SLOTS)] = 3
    seat_arr[0, int(S.SeatCol.ENERGY)] = max_energy
    seat_arr[0, int(S.SeatCol.MAX_ENERGY)] = max_energy
    seat_arr[0, int(S.SeatCol.ORB_CAPACITY)] = 3 if character == "DEFECT" else 0
    seat_arr[0, int(S.SeatCol.DECK_COUNT)] = deck_count
    tables[int(S.Table.SEATS)] = seat_arr

    # Table.CARDS: start with DECK multiset rows, then OFFER / CHOICE rows from actions
    card_rows: list[np.ndarray] = []

    def _make_card_row(zone: int, pos: int, cnt: int, cname: str, up: int, aux: int = 0) -> np.ndarray:
        row = np.zeros(S.N_COLS[int(S.Table.CARDS)], dtype=np.int32)
        cid, ecost, cflags, scost, kw_bits = _card_static_fields(vocab, catalog, cname, up)
        row[int(S.CardCol.ZONE)] = zone
        row[int(S.CardCol.SEAT)] = 0
        row[int(S.CardCol.POS)] = pos
        row[int(S.CardCol.COUNT)] = cnt
        row[int(S.CardCol.CARD_ID)] = cid
        row[int(S.CardCol.UPGRADE_LEVEL)] = int(up)
        row[int(S.CardCol.ENERGY_COST)] = ecost
        row[int(S.CardCol.COST_FLAGS)] = cflags
        row[int(S.CardCol.STAR_COST)] = scost
        row[int(S.CardCol.KEYWORD_BITS)] = kw_bits
        row[int(S.CardCol.VAR_OFF)] = -1
        row[int(S.CardCol.LINK_ROW)] = -1
        row[int(S.CardCol.AUX)] = aux
        return row

    for c in deck:
        cname = str(c.get("card", ""))
        cnt = max(1, int(c.get("count", 1)))
        up = int(c.get("upgraded", 0))
        card_rows.append(_make_card_row(int(S.Zone.DECK), -1, cnt, cname, up))

    # Table.RELICS: start with owned relics
    relic_rows: list[np.ndarray] = []

    def _make_relic_row(zone: int, pos: int, rname: str) -> np.ndarray:
        row = np.zeros(S.N_COLS[int(S.Table.RELICS)], dtype=np.int32)
        row[int(S.RelicCol.SEAT)] = 0
        row[int(S.RelicCol.ZONE)] = zone
        row[int(S.RelicCol.POS)] = pos
        row[int(S.RelicCol.RELIC_ID)] = _vid(vocab, "relic", rname)
        row[int(S.RelicCol.COUNTER)] = -1
        row[int(S.RelicCol.VAR_OFF)] = -1
        return row

    for idx_r, rname in enumerate(relics):
        relic_rows.append(_make_relic_row(int(S.ItemZone.OWNED), idx_r, str(rname)))

    # Table.OPTIONS & Table.ACTIONS
    opt_rows: list[np.ndarray] = []
    act_rows: list[np.ndarray] = []

    def _make_opt_row(
        kind: int, pos: int, key_id: int, flags: int = 0, price: int = -1, ref_table: int = -1, ref_row: int = -1
    ) -> np.ndarray:
        row = np.zeros(S.N_COLS[int(S.Table.OPTIONS)], dtype=np.int32)
        row[int(S.OptionCol.KIND)] = kind
        row[int(S.OptionCol.SEAT)] = 0
        row[int(S.OptionCol.POS)] = pos
        row[int(S.OptionCol.KEY_ID)] = key_id
        row[int(S.OptionCol.FLAGS)] = flags
        row[int(S.OptionCol.PRICE)] = price
        row[int(S.OptionCol.REF_TABLE)] = ref_table
        row[int(S.OptionCol.REF_ROW)] = ref_row
        row[int(S.OptionCol.VAR_OFF)] = -1
        row[int(S.OptionCol.REF_OFF)] = -1
        return row

    def _make_act_row(verb: int, src_row: int, src_table: int = -1, tgt_row: int = -1, aux: int = 0) -> np.ndarray:
        row = np.zeros(S.N_COLS[int(S.Table.ACTIONS)], dtype=np.int32)
        row[int(S.ActionCol.VERB)] = verb
        row[int(S.ActionCol.SRC_TABLE)] = src_table
        row[int(S.ActionCol.SRC_ROW)] = src_row
        row[int(S.ActionCol.TGT_ROW)] = tgt_row
        row[int(S.ActionCol.AUX)] = aux
        return row

    offer_pos = 0
    opt_pos = 0
    for a in actions:
        atype = str(a.get("type", ""))
        if screen == "CARD_REWARD":
            if atype == "PICK_CARD":
                crow_idx = len(card_rows)
                card_rows.append(
                    _make_card_row(int(S.Zone.OFFER), offer_pos, 1, str(a.get("card", "")), int(a.get("upgraded", 0)))
                )
                offer_pos += 1
                act_rows.append(_make_act_row(int(S.Verb.PICK_OFFER_CARD), crow_idx, int(S.Table.CARDS)))
            else:  # SKIP
                orow_idx = len(opt_rows)
                opt_rows.append(
                    _make_opt_row(
                        int(S.OptionKind.CARD_REWARD_ALT),
                        opt_pos,
                        _vid(vocab, "card_reward_alt", "SKIP"),
                    )
                )
                opt_pos += 1
                act_rows.append(_make_act_row(int(S.Verb.CHOOSE_OPTION), orow_idx, int(S.Table.OPTIONS)))
        elif screen == "SHOP":
            price = int(a.get("price", 75))
            sflags = int(S.OptionFlag.STOCKED) | (int(S.OptionFlag.AFFORDABLE) if gold >= price else 0)
            if atype == "BUY_CARD":
                cname = str(a.get("card", ""))
                crow_idx = len(card_rows)
                card_rows.append(
                    _make_card_row(int(S.Zone.OFFER), offer_pos, 1, cname, int(a.get("upgraded", 0)))
                )
                offer_pos += 1
                # Determine character vs colorless section
                sec = "CHARACTER_CARD"
                cid = _vid(vocab, "card", cname)
                if catalog is not None and cid in catalog.entries.get("card", {}):
                    if catalog.entries["card"][cid][0].get("character") is None:
                        sec = "COLORLESS_CARD"
                orow_idx = len(opt_rows)
                opt_rows.append(
                    _make_opt_row(
                        int(S.OptionKind.SHOP_ENTRY),
                        opt_pos,
                        _vid(vocab, "shop_section", sec),
                        flags=sflags,
                        price=price,
                        ref_table=int(S.Table.CARDS),
                        ref_row=crow_idx,
                    )
                )
                opt_pos += 1
                act_rows.append(_make_act_row(int(S.Verb.CHOOSE_OPTION), orow_idx, int(S.Table.OPTIONS)))
            elif atype == "BUY_RELIC":
                rname = str(a.get("relic", ""))
                rrow_idx = len(relic_rows)
                relic_rows.append(_make_relic_row(int(S.ItemZone.OFFER), offer_pos, rname))
                offer_pos += 1
                orow_idx = len(opt_rows)
                opt_rows.append(
                    _make_opt_row(
                        int(S.OptionKind.SHOP_ENTRY),
                        opt_pos,
                        _vid(vocab, "shop_section", "RELIC"),
                        flags=sflags,
                        price=price,
                        ref_table=int(S.Table.RELICS),
                        ref_row=rrow_idx,
                    )
                )
                opt_pos += 1
                act_rows.append(_make_act_row(int(S.Verb.CHOOSE_OPTION), orow_idx, int(S.Table.OPTIONS)))
            elif atype == "REMOVE_CARD":
                orow_idx = len(opt_rows)
                opt_rows.append(
                    _make_opt_row(
                        int(S.OptionKind.SHOP_ENTRY),
                        opt_pos,
                        _vid(vocab, "shop_section", "CARD_REMOVAL"),
                        flags=sflags,
                        price=price,
                    )
                )
                opt_pos += 1
                act_rows.append(_make_act_row(int(S.Verb.CHOOSE_OPTION), orow_idx, int(S.Table.OPTIONS)))
            else:  # LEAVE_SHOP
                act_rows.append(_make_act_row(int(S.Verb.PROCEED), 0, -1))
        elif screen == "REST":
            key_name = "HEAL" if atype == "HEAL" else ("SMITH" if atype == "SMITH" else atype)
            orow_idx = len(opt_rows)
            opt_rows.append(
                _make_opt_row(
                    int(S.OptionKind.REST_OPTION),
                    opt_pos,
                    _vid(vocab, "rest_option", key_name),
                )
            )
            opt_pos += 1
            act_rows.append(_make_act_row(int(S.Verb.CHOOSE_OPTION), orow_idx, int(S.Table.OPTIONS)))
        elif screen in ("DECK_UPGRADE", "DECK_ENCHANT", "DECK_REMOVAL", "DECK_TRANSFORM", "DOLLYS_MIRROR"):
            crow_idx = len(card_rows)
            card_rows.append(
                _make_card_row(
                    int(S.Zone.CHOICE),
                    offer_pos,
                    1,
                    str(a.get("card", "")),
                    int(a.get("upgraded", 0)),
                    aux=deck_pile_id,
                )
            )
            offer_pos += 1
            act_rows.append(_make_act_row(int(S.Verb.SELECT_CARD), crow_idx, int(S.Table.CARDS)))
        else:
            act_rows.append(_make_act_row(int(S.Verb.PROCEED), 0, -1))

    if card_rows:
        tables[int(S.Table.CARDS)] = np.stack(card_rows, axis=0)
    if relic_rows:
        tables[int(S.Table.RELICS)] = np.stack(relic_rows, axis=0)
    if opt_rows:
        tables[int(S.Table.OPTIONS)] = np.stack(opt_rows, axis=0)
    if act_rows:
        tables[int(S.Table.ACTIONS)] = np.stack(act_rows, axis=0)

    # Pack base 16 tables
    dir_words = np.zeros((S.N_TABLES, S.DIR_STRIDE), dtype=np.int32)
    body = bytearray()
    for t in range(S.N_TABLES):
        arr = tables[t]
        rows, cols = arr.shape
        raw_t = np.ascontiguousarray(arr, dtype="<i4").tobytes()
        byte_off = S.DATA_OFFSET + len(body)
        dir_words[t] = (t, rows, cols, byte_off, _i32(fnv1a32(raw_t)))
        body.extend(raw_t)

    # Optional trailer tables required by tok_cfg
    n_tables = S.N_TABLES
    trailers = bytearray()

    def _append_trailer(tid: int, arr: np.ndarray) -> None:
        nonlocal n_tables
        raw_t = np.ascontiguousarray(arr, dtype="<i4").tobytes()
        dir_off = S.DATA_OFFSET + len(body) + len(trailers)
        data_off = dir_off + S.DIR_STRIDE * S.WORD
        trailers.extend(struct.pack("<5i", tid, arr.shape[0], arr.shape[1], data_off, _i32(fnv1a32(raw_t))))
        trailers.extend(raw_t)
        n_tables += 1

    if tok_cfg is not None:
        if getattr(tok_cfg, "forecast", False):
            _append_trailer(S.FORECAST_TABLE, np.zeros((0, S.FORECAST_N_COLS), dtype=np.int32))
        if getattr(tok_cfg, "calc", False):
            for tid, nc in zip(S.CALC_TABLES, S.CALC_N_COLS):
                _append_trailer(tid, np.zeros((0, nc), dtype=np.int32))
        if getattr(tok_cfg, "structured_obs", False):
            _append_trailer(S.STRUCT_REF_TABLE, np.zeros((0, S.STRUCT_REF_N_COLS), dtype=np.int32))
        if getattr(tok_cfg, "public_inputs_v2", False):
            for tid, nc in zip(S.PUB_V2_TABLES, S.PUB_V2_N_COLS):
                if tid == S.PUB_RUN_TABLE:
                    # Single valid PUB_RUN row with default removal cost 75
                    pr = np.zeros((1, nc), dtype=np.int32)
                    pr[0, int(S.PubRunCol.NEXT_REMOVAL_PRICE)] = 75
                    _append_trailer(tid, pr)
                else:
                    _append_trailer(tid, np.zeros((0, nc), dtype=np.int32))
        if getattr(tok_cfg, "calc5_inputs", False):
            for tid, nc in zip(S.CALC5_TABLES, S.CALC5_N_COLS):
                _append_trailer(tid, np.zeros((0, nc), dtype=np.int32))
        if getattr(tok_cfg, "calc6_inputs", False):
            for tid, nc in zip(S.CALC6_TABLES, S.CALC6_N_COLS):
                _append_trailer(tid, np.zeros((0, nc), dtype=np.int32))
        if getattr(tok_cfg, "calc6r6_inputs", False):
            for tid, nc in zip(S.CALC6R6_TABLES, S.CALC6R6_N_COLS):
                _append_trailer(tid, np.zeros((0, nc), dtype=np.int32))

    total_bytes = S.DATA_OFFSET + len(body) + len(trailers)
    header = np.zeros(S.HEADER_LEN, dtype=np.int32)
    header[int(S.H.MAGIC)] = S.FRAME_MAGIC
    header[int(S.H.SCHEMA_VERSION)] = S.SCHEMA_VERSION
    header[int(S.H.MSG_TYPE)] = int(S.MsgType.OBS)
    header[int(S.H.VOCAB_HASH)] = int(vocab.hash)
    header[int(S.H.CATALOG_HASH)] = int(catalog.hash) if catalog is not None else 0
    header[int(S.H.EPISODE_ID)] = episode_id
    header[int(S.H.STEP_ID)] = step_id
    header[int(S.H.FRAME_BYTES)] = total_bytes
    header[int(S.H.N_TABLES)] = n_tables
    header[int(S.H.GLOBAL_LEN)] = S.GLOBAL_LEN
    header[int(S.H.N_ACTIONS)] = len(act_rows)

    return (
        header.astype("<i4").tobytes()
        + gvals.astype("<i4").tobytes()
        + dir_words.astype("<i4").tobytes()
        + bytes(body)
        + bytes(trailers)
    )


def state_to_frame(
    state: Mapping[str, Any],
    vocab: Vocab,
    catalog: Catalog | None = None,
    *,
    tok_cfg: Any = None,
    episode_id: int = 1,
    step_id: int = 0,
) -> Frame:
    """Build and parse a schema-verified :class:`Frame` from a canonical ``state`` dict."""
    raw = build_obs_frame_bytes(
        state, vocab, catalog, tok_cfg=tok_cfg, episode_id=episode_id, step_id=step_id
    )
    return parse_frame(raw, verify_hashes=False)
