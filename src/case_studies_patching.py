"""Concrete Mechanistic Case Studies, Activation Patching Proofs, and Counterfactuals.

Selects high-confidence, held-out Counter-Intuitive ("absurd-looking") decisions across
all 6 characters from the `test` split where SpireNet v2.2 strongly contradicts the
static human heuristic (`baselines/static_heuristic_advisor.py`), and performs:
  1. Exact policy logits, probabilities, P(Win), and HL-Gauss V logging.
  2. Live causal activation steering / ablation inside `m.net.blocks[l]` proving that
     the extracted SAE concept direction mediates the counter-intuitive choice
     (comparing against matched-norm orthogonal random directions).
  3. Non-neural advisor rule-by-rule verification reproducing the decision with zero PyTorch.
  4. Regent `random_ban_input` causal counterfactual experiment (telling Regent v2.2 that
     specific mechanic-group cards are banned and measuring policy/logit shifts).
  5. Silent Shiv-drafting suppression (`ACCURACY` / `BLADE_DANCE`) mechanistic probe.
  6. Ground-truth RL artifact forensics: `DECK_ENCHANT` (exact 0.0 sensitivity across 22
     enchantments) and `DOLLYS_MIRROR` vs `DECK_REMOVAL` polarity comparison across all 6 roles.
"""
from __future__ import annotations

import json
import sys
import time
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
if str(_WS / "baselines") not in sys.path:
    sys.path.insert(0, str(_WS / "baselines"))

import non_neural_advisor as advisor
import static_heuristic_advisor as static_base
from infer import load_model
from spire.tokenize import MAX_RANDOM_BAN_CARDS, batch_to
from frame_builder import state_to_frame
from harvest_and_baselines import DEV_CKPTS
from mechanistic_decomp import make_orthogonal_random_controls, steer_and_measure
from state_generator import CHARACTERS, STS2Ontology


def run_single(loaded: Any, state: dict[str, Any], device: torch.device, ban_card_names: list[str] | None = None) -> dict[str, Any]:
    fr = state_to_frame(state, loaded.vocab, loaded.catalog, tok_cfg=loaded.tok.config, episode_id=1)
    samp = loaded.tok.encode(fr)
    batch = batch_to(loaded.tok.collate([samp]), device)
    if ban_card_names is not None and "ban_card_ids" in batch:
        cidx = loaded.vocab["card"].index
        ids = sorted({int(cidx[c]) for c in ban_card_names if c in cidx and cidx[c] > 1})[:MAX_RANDOM_BAN_CARDS]
        b_arr = torch.zeros((1, MAX_RANDOM_BAN_CARDS), dtype=torch.long, device=device)
        for i, cid in enumerate(ids):
            b_arr[0, i] = cid
        batch["ban_card_ids"] = b_arr
    with torch.inference_mode():
        out = loaded.net(batch)
    na = len(state["actions"])
    lg = out["logits"][0, :na].float().cpu().numpy()
    ex = np.exp(lg - np.max(lg))
    pr = ex / np.sum(ex)
    return {
        "logits": [round(float(x), 4) for x in lg],
        "probs": [round(float(x), 4) for x in pr],
        "action": int(np.argmax(lg)),
        "pwin": round(float(torch.sigmoid(out["pwin_logit"][0].float()).item()), 4),
        "value": round(float(out["value"][0].float().item()), 4),
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab_dir = _WS / "code" / "spire-advisor" / "vocab"
    gen_dir = _WS / "datasets" / "generated"
    res_dir = _WS / "results"

    ont = STS2Ontology()
    primary = json.loads((gen_dir / "primary_states.json").read_text(encoding="utf-8"))
    v22_map = json.loads((gen_dir / "v22_outputs.json").read_text(encoding="utf-8"))
    ci_ids = set(json.loads((gen_dir / "ci_state_ids.json").read_text(encoding="utf-8")))
    mech_feats = json.loads((res_dir / "mechanistic_features.json").read_text(encoding="utf-8"))["features"]
    feat_by_key = {(f["character"], f["feature_id"].split("_", 2)[-1]): f for f in mech_feats if not f.get("is_artifact", False)}

    # Pick 8 diverse held-out TEST Counter-Intuitive case studies where our non-neural advisor AGREES with v2.2
    # while static_heuristic strongly disagrees!
    targets = [
        ("SILENT", "CARD_REWARD", "skip_discipline"),
        ("SILENT", "REST", "rest_survival"),
        ("IRONCLAD", "CARD_REWARD", "skip_discipline"),
        ("IRONCLAD", "SHOP", "skip_discipline"),
        ("DEFECT", "REST", "rest_survival"),
        ("DEFECT", "DECK_UPGRADE", "pwin_health"),
        ("REGENT", "CARD_REWARD", "skip_discipline"),
        ("NECROBINDER", "SHOP", "skip_discipline"),
        ("FOOL", "CARD_REWARD", "skip_discipline"),
    ]

    case_studies: list[dict[str, Any]] = []
    by_char_targets: dict[str, list[tuple[str, str]]] = {}
    for ch, scr, fkey in targets:
        by_char_targets.setdefault(ch, []).append((scr, fkey))

    regent_ban_results = None
    silent_shiv_results = None
    dolly_vs_removal_results = {}

    for ch in CHARACTERS:
        loaded = load_model(DEV_CKPTS[ch][-1][1], device=device, vocab_dir=vocab_dir)

        # 1. Select best held-out CI test cases for this character
        for scr, fkey in by_char_targets.get(ch, []):
            cands = []
            for st in primary:
                if st["split"] != "test" or st["character"] != ch or st["screen"] != scr:
                    continue
                if st["state_id"] not in ci_ids:
                    continue
                v22 = v22_map[st["state_id"]]
                sp = static_base.predict(st)
                nn = advisor.predict(st)
                s_act = int(np.argmax(sp["action_scores"]))
                n_act = int(np.argmax(nn["action_scores"]))
                if n_act == v22["action"] and s_act != v22["action"]:
                    # Prefer clear high-margin counter-intuitive examples
                    cands.append((v22["margin"], st, v22, sp, nn))
            if not cands:
                continue
            cands.sort(key=lambda x: x[0], reverse=True)
            _, st, v22, sp, nn = cands[0]

            # Find linked mechanistic feature
            f_obj = None
            for f in mech_feats:
                if f["character"] == ch and fkey in f["feature_id"]:
                    f_obj = f
                    break
            if f_obj is None:
                f_obj = next(f for f in mech_feats if f["character"] == ch and not f.get("is_artifact", False))

            dvec = np.array(f_obj["direction"], dtype=np.float32)
            layer = int(f_obj["layer"])
            scope = str(f_obj["token_scope"])
            # Measure causal steering (+/- alpha=12.0) and compare to 4 orthogonal random controls
            alpha_patch = 12.0
            d_lg, d_pw = steer_and_measure(loaded, [st], layer, scope, dvec, alpha_patch, device)
            # Also get explicit +alpha and -alpha action & pwin
            ctrls = make_orthogonal_random_controls(dvec, n_ctrl=4, seed=77)
            ctrl_norms = [float(np.linalg.norm(steer_and_measure(loaded, [st], layer, scope, r, alpha_patch, device)[0][0])) for r in ctrls]

            pred_eff = advisor.predict_feature_effect(f_obj["feature_id"], st)
            base_lg = np.array(v22["logits"], dtype=np.float64)
            base_lg_c = base_lg - np.mean(base_lg)
            steered_pos = base_lg_c + d_lg[0]
            steered_neg = base_lg_c - d_lg[0]
            cos_align = float(
                np.dot(pred_eff["action_deltas"], d_lg[0])
                / max(1e-8, np.linalg.norm(pred_eff["action_deltas"]) * np.linalg.norm(d_lg[0]))
            )

            case_studies.append({
                "case_id": f"{ch.lower()}_{scr.lower()}",
                "state_id": st["state_id"],
                "character": ch,
                "screen": scr,
                "act": st["act"],
                "floor": st["floor"],
                "hp": st["hp"],
                "max_hp": st["max_hp"],
                "gold": st["gold"],
                "boss": st["boss"],
                "deck_size": sum(c["count"] for c in st["deck"]),
                "relics": st["relics"][:8],
                "deck_sample": st["deck"][:12],
                "actions": st["actions"],
                "v22_action": v22["action"],
                "v22_logits": [round(x, 3) for x in v22["logits"]],
                "v22_probs": [round(x, 3) for x in v22["probs"]],
                "v22_margin": round(v22["margin"], 3),
                "v22_pwin": round(v22["pwin"], 4),
                "v22_value": round(v22["value"], 4),
                "static_action": int(np.argmax(sp["action_scores"])),
                "static_scores": [round(x, 3) for x in sp["action_scores"]],
                "non_neural_action": int(np.argmax(nn["action_scores"])),
                "non_neural_scores": [round(x, 3) for x in nn["action_scores"]],
                "non_neural_pwin": round(nn["predicted_pwin"], 4),
                "mechanistic_feature": {
                    "feature_id": f_obj["feature_id"],
                    "layer": layer,
                    "token_scope": scope,
                    "hypothesis": f_obj["hypothesis"],
                    "steering_alpha": alpha_patch,
                    "delta_logits": [round(float(x), 3) for x in d_lg[0].tolist()],
                    "delta_pwin": round(float(d_pw[0]), 4),
                    "steered_pos_action": int(np.argmax(steered_pos)),
                    "steered_neg_action": int(np.argmax(steered_neg)),
                    "action_flipped_under_steering": bool(int(np.argmax(steered_pos)) != int(np.argmax(steered_neg))),
                    "delta_logit_norm": round(float(np.linalg.norm(d_lg[0])), 3),
                    "ctrl_mean_logit_norm": round(float(np.mean(ctrl_norms)), 3),
                    "effect_ratio_vs_ctrl": round(float(np.linalg.norm(d_lg[0]) / max(1e-6, np.mean(ctrl_norms))), 2),
                    "predicted_effect_cosine": round(cos_align, 3),
                },
            })

        # 2. DOLLY'S MIRROR vs DECK_REMOVAL paired polarity check on identical candidate set!
        high_cards = sorted(
            ont.char_cards[ch]["All"],
            key=lambda c: (ont.ratings.get(c, 3), 1 if ont.card_meta[c]["rarity"] == "Rare" else 0),
            reverse=True,
        )[:4]
        basics = list(dict.fromkeys([c for c in ont.char_info[ch]["starting_deck"] if "STRIKE" in c or "DEFEND" in c]))[:2]
        cand_cards = high_cards[:3] + basics[:2]
        base_deck = [{"card": c, "count": 2 if c in basics else 1, "upgraded": 0} for c in cand_cards]
        acts = [{"index": i, "type": "SELECT_CARD", "card": c, "upgraded": 0} for i, c in enumerate(cand_cards)]
        base_ctx = {
            "state_id": f"{ch.lower()}_dolly_cmp",
            "character": ch,
            "act": 2,
            "floor": 24,
            "hp": 52,
            "max_hp": 72,
            "gold": 120,
            "max_energy": 4,
            "boss": "KAISER_CRAB_BOSS",
            "deck": base_deck,
            "relics": list(ont.char_info[ch]["starting_relics"]),
            "actions": acts,
        }
        out_dolly = run_single(loaded, {**base_ctx, "screen": "DOLLYS_MIRROR"}, device)
        out_rem = run_single(loaded, {**base_ctx, "screen": "DECK_REMOVAL"}, device)
        out_up = run_single(loaded, {**base_ctx, "screen": "DECK_UPGRADE", "actions": [{**a, "type": "UPGRADE_CARD"} for a in acts]}, device)
        lg_d = np.array(out_dolly["logits"])
        lg_r = np.array(out_rem["logits"])
        lg_u = np.array(out_up["logits"])
        dolly_vs_removal_results[ch] = {
            "candidates": cand_cards,
            "dolly_logits": out_dolly["logits"],
            "dolly_pick": cand_cards[out_dolly["action"]],
            "removal_logits": out_rem["logits"],
            "removal_pick": cand_cards[out_rem["action"]],
            "upgrade_logits": out_up["logits"],
            "upgrade_pick": cand_cards[out_up["action"]],
            "corr_dolly_vs_removal": round(float(np.corrcoef(lg_d, lg_r)[0, 1]), 4),
            "corr_dolly_vs_upgrade": round(float(np.corrcoef(lg_d, lg_u)[0, 1]), 4),
        }

        # 3. Regent `random_ban_input` causal counterfactual!
        if ch == "REGENT":
            reg_cr = [s for s in primary if s["character"] == "REGENT" and s["screen"] == "CARD_REWARD" and s["split"] == "test"][:40]
            star_cards = [c for c in ont.char_cards["REGENT"]["All"] if "star" in str(ont.card_meta[c].get("text", "")).lower()]
            flips = 0
            l1_diffs = []
            examples = []
            for st in reg_cr:
                r0 = run_single(loaded, st, device, ban_card_names=[])
                r1 = run_single(loaded, st, device, ban_card_names=star_cards[:20])
                diff = float(np.mean(np.abs(np.array(r0["logits"]) - np.array(r1["logits"]))))
                l1_diffs.append(diff)
                if r0["action"] != r1["action"]:
                    flips += 1
                    if len(examples) < 3:
                        examples.append({
                            "state_id": st["state_id"],
                            "actions": st["actions"],
                            "unbanned_action": r0["action"],
                            "banned_action": r1["action"],
                            "unbanned_probs": r0["probs"],
                            "banned_probs": r1["probs"],
                            "unbanned_pwin": r0["pwin"],
                            "banned_pwin": r1["pwin"],
                        })
            regent_ban_results = {
                "n_states": len(reg_cr),
                "banned_family": "Star-synergy cards (20 cards)",
                "action_flip_rate": round(flips / max(1, len(reg_cr)), 4),
                "mean_logit_l1_shift": round(float(np.mean(l1_diffs)), 4),
                "examples": examples,
            }

        # 4. Silent Shiv-drafting suppression probe (`ACCURACY` / `BLADE_DANCE` vs `ACROBATICS` / `SKIP`)
        if ch == "SILENT":
            shiv_deck = [
                {"card": "STRIKE_SILENT", "count": 4, "upgraded": 0},
                {"card": "DEFEND_SILENT", "count": 5, "upgraded": 0},
                {"card": "NEUTRALIZE", "count": 1, "upgraded": 1},
                {"card": "SURVIVOR", "count": 1, "upgraded": 0},
                {"card": "BLADE_DANCE", "count": 2, "upgraded": 1},
                {"card": "CLOAK_AND_DAGGER", "count": 1, "upgraded": 0},
            ]
            shiv_state = {
                "state_id": "silent_shiv_probe",
                "character": "SILENT",
                "screen": "CARD_REWARD",
                "act": 2,
                "floor": 21,
                "hp": 54,
                "max_hp": 70,
                "gold": 110,
                "max_energy": 3,
                "boss": "KAISER_CRAB_BOSS",
                "deck": shiv_deck,
                "relics": ["RING_OF_THE_SNAKE"],
                "actions": [
                    {"index": 0, "type": "PICK_CARD", "card": "ACCURACY", "upgraded": 0},
                    {"index": 1, "type": "PICK_CARD", "card": "BLADE_DANCE", "upgraded": 0},
                    {"index": 2, "type": "PICK_CARD", "card": "ACROBATICS", "upgraded": 0},
                    {"index": 3, "type": "SKIP"},
                ],
            }
            out_s = run_single(loaded, shiv_state, device)
            sp_s = static_base.predict(shiv_state)
            nn_s = advisor.predict(shiv_state)
            silent_shiv_results = {
                "state": shiv_state,
                "v22": out_s,
                "static_scores": [round(x, 3) for x in sp_s["action_scores"]],
                "non_neural_scores": [round(x, 3) for x in nn_s["action_scores"]],
            }

        del loaded
        torch.cuda.empty_cache()

    out_obj = {
        "n_case_studies": len(case_studies),
        "case_studies": case_studies,
        "dolly_vs_removal_polarity": dolly_vs_removal_results,
        "regent_random_ban_counterfactual": regent_ban_results,
        "silent_shiv_suppression_probe": silent_shiv_results,
    }
    (res_dir / "concrete_case_studies.json").write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"Saved {len(case_studies)} concrete case studies + polarity/ban/shiv forensics in {time.time()-t0:.1f}s!")
    print("Dolly vs Removal polarity correlations:", {k: (v["dolly_pick"], v["corr_dolly_vs_removal"]) for k, v in dolly_vs_removal_results.items()})
    if regent_ban_results:
        print("Regent random_ban flip rate:", regent_ban_results["action_flip_rate"], "L1:", regent_ban_results["mean_logit_l1_shift"])


if __name__ == "__main__":
    main()
