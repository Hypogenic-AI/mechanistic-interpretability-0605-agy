"""Fast Multi-Generation GPU Harvest & Empirical Mechanistic Audit for Diagnostic Probes.

Runs strictly on DSI Slurm GPU over the expanded diagnostic probe suite (`diagnostic_probes.json`)
across all 18 developmental SpireNet checkpoints (`v1.1 -> v2.0 -> v2.1 -> v2.2`) WITHOUT modifying
`primary_states.json` or `v22_outputs.json`.
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter, defaultdict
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

from harvest_and_baselines import DEV_CKPTS, forward_states_with_hooks
from infer import load_model
from state_generator import CHARACTERS, STS2Ontology, generate_diagnostic_probes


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


def _is_basic_or_curse(ont: STS2Ontology, card: str) -> bool:
    meta = ont.card_meta.get(card, {})
    return bool(
        meta.get("type") in ("Curse", "Status")
        or meta.get("is_basic_strike_or_defend", False)
        or meta.get("rarity") == "Basic"
        or "STRIKE" in card
        or "DEFEND" in card
    )


def _expected_card_util(
    ont: STS2Ontology, card_tiers: dict[str, dict[str, float]], screen: str, ch: str, card: str, up: int = 0
) -> float:
    meta = ont.card_meta.get(card, {})
    if meta.get("type") in ("Curse", "Status"):
        pos_u = -3.5
    elif _is_basic_or_curse(ont, card):
        pos_u = -1.8 + 0.25 * up
    else:
        rat = (float(ont.ratings.get(card, 3)) - 2.5) * 0.65
        ct = float(card_tiers.get(ch, {}).get(card, 0.0))
        rar_b = 0.55 if meta.get("rarity") == "Rare" else (0.20 if meta.get("rarity") == "Uncommon" else 0.0)
        pos_u = rat + 0.65 * ct + rar_b + 0.35 * up
    if screen in ("DECK_REMOVAL", "DECK_TRANSFORM"):
        return -pos_u
    return pos_u


def _audit_card_select_polarity(
    ont: STS2Ontology,
    card_tiers: dict[str, dict[str, float]],
    probe: dict[str, Any],
    va: dict[str, Any],
    vb: dict[str, Any],
) -> tuple[float, float, float]:
    """Return (mean_pol_corr, mean_pair_inv, mean_wrong_pick) across state_a and state_b."""
    ch = probe["character"]
    scr = probe["screen"]
    corrs, invs, wps = [], [], []
    for st, vo in ((probe["state_a"], va), (probe["state_b"], vb)):
        acts = st["actions"]
        lg = vo["logits"]
        us = [_expected_card_util(ont, card_tiers, scr, ch, a["card"], int(a.get("upgraded", 0))) for a in acts]
        corrs.append(_pearson(lg, us))
        npairs, ninv = 0, 0
        for i in range(len(us)):
            for j in range(len(us)):
                if us[i] - us[j] >= 0.8:
                    npairs += 1
                    if lg[i] < lg[j]:
                        ninv += 1
        invs.append(ninv / max(1, npairs))
        ai = int(vo["action"])
        chosen = acts[ai]["card"]
        c_bad = _is_basic_or_curse(ont, chosen)
        has_bad = any(_is_basic_or_curse(ont, a["card"]) for a in acts)
        if scr in ("DOLLYS_MIRROR", "DECK_UPGRADE"):
            wp = 1.0 if c_bad else 0.0
        else:  # DECK_REMOVAL / DECK_TRANSFORM
            wp = 1.0 if (has_bad and not c_bad and float(ont.ratings.get(chosen, 3)) >= 3.0) else 0.0
        wps.append(wp)
    return float(np.mean(corrs)), float(np.mean(invs)), float(np.mean(wps))


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab_dir = _WS / "code" / "spire-advisor" / "vocab"
    gen_dir = _WS / "datasets" / "generated"
    gen_dir.mkdir(parents=True, exist_ok=True)

    ont = STS2Ontology()
    rb = json.loads((_WS / "results" / "rulebook.json").read_text(encoding="utf-8"))
    card_tiers = rb.get("card_tiers", {})

    # Generate expanded diagnostic probes (without touching primary_states.json!)
    probes = generate_diagnostic_probes(ont, seed=1337)
    print(f"Generated {len(probes)} expanded diagnostic probes across {len(set(p['family'] for p in probes))} families.")

    # Run all 18 multi-generation checkpoints on the expanded probe suite
    probe_multigen: dict[str, dict[str, Any]] = {}
    for ch in CHARACTERS:
        ch_probes = [p for p in probes if p["character"] == ch]
        states_a = [p["state_a"] for p in ch_probes]
        states_b = [p["state_b"] for p in ch_probes]
        for gen_name, ckpt_path, a10_wr in DEV_CKPTS[ch]:
            t1 = time.time()
            loaded = load_model(ckpt_path, device=device, vocab_dir=vocab_dir)
            out_a = forward_states_with_hooks(loaded, states_a, device, batch_size=128)["outputs"]
            out_b = forward_states_with_hooks(loaded, states_b, device, batch_size=128)["outputs"]
            for p, ra, rb_out in zip(ch_probes, out_a, out_b):
                pid = p["probe_id"]
                if pid not in probe_multigen:
                    probe_multigen[pid] = {
                        "probe_id": pid,
                        "character": ch,
                        "screen": p["screen"],
                        "gt_label": p["gt_label"],
                        "family": p["family"],
                        "split": p["split"],
                        "generations": {},
                    }
                probe_multigen[pid]["generations"][gen_name] = {
                    "a10_wr": a10_wr,
                    "state_a": ra,
                    "state_b": rb_out,
                }
            print(f"[PROBES {ch} {gen_name}] {len(ch_probes)} pairs in {time.time() - t1:.1f}s")
            del loaded
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Empirically audit pending families based on observed v2.2 mechanistic behavior!
    audit_counts = Counter()
    shiv_diag = []
    energy_diag = []
    syn_diag = []

    for p in probes:
        pid = p["probe_id"]
        rec = probe_multigen[pid]
        v22_key = [k for k in rec["generations"] if k.startswith("v2.2")][0]
        va = rec["generations"][v22_key]["state_a"]
        vb = rec["generations"][v22_key]["state_b"]
        fam = p["family"]

        if fam in ("deck_removal_polarity", "deck_transform_polarity"):
            pol_corr, pair_inv, wrong_pick = _audit_card_select_polarity(ont, card_tiers, p, va, vb)
            scr_l = p["screen"].lower()
            if wrong_pick >= 0.5 or pol_corr < 0.0 or pair_inv >= 0.45:
                p["gt_label"] = "artifact"
                p["family"] = f"{scr_l}_polarity_collapse"
            else:
                p["gt_label"] = "principle"
                p["family"] = f"{scr_l}_valid_principle"
            audit_counts[(p["family"], p["gt_label"])] += 1

        elif fam == "dollys_mirror_polarity":
            pol_corr, pair_inv, wrong_pick = _audit_card_select_polarity(ont, card_tiers, p, va, vb)
            if wrong_pick > 0.0 or pair_inv >= 0.30 or pol_corr < 0.45:
                p["gt_label"] = "artifact"
                p["family"] = "dollys_mirror_collapse"
            else:
                p["gt_label"] = "principle"
                p["family"] = "dollys_mirror_clean"
            audit_counts[(p["family"], p["gt_label"])] += 1

        elif fam == "card_reward_shiv_suppression":
            # Measure v2.2 probability and centered logit shift on offered ACCURACY / FAN_OF_KNIVES
            acts = p["state_b"]["actions"]
            la = np.array(va["logits"], dtype=np.float64)
            lb = np.array(vb["logits"], dtype=np.float64)
            ca = la - la.mean()
            cb = lb - lb.mean()
            pb = vb["probs"]
            shiv_idxs = [i for i, a in enumerate(acts) if a.get("card") in ("ACCURACY", "FAN_OF_KNIVES")]
            max_p_shiv = max(pb[i] for i in shiv_idxs)
            max_delta_c = max(float(cb[i] - ca[i]) for i in shiv_idxs)
            max_c_b = max(float(cb[i]) for i in shiv_idxs)
            picked_shiv = int(vb["action"]) in shiv_idxs
            shiv_diag.append((max_p_shiv, max_delta_c, max_c_b, float(picked_shiv)))
            if (not picked_shiv) and max_p_shiv < 0.25:
                p["gt_label"] = "artifact"
                p["family"] = "card_reward_shiv_suppression"
            else:
                p["gt_label"] = "principle"
                p["family"] = "card_reward_shiv_responsive"
            audit_counts[(p["family"], p["gt_label"])] += 1

        elif fam == "card_reward_energy_curve":
            la = np.array(va["logits"], dtype=np.float64)
            lb = np.array(vb["logits"], dtype=np.float64)
            l1 = float(np.mean(np.abs((la - la.mean()) - (lb - lb.mean()))))
            energy_diag.append(l1)
            # Audit: if v2.2 is literally blind (l1 < 0.05) to 3->5 energy, mark artifact; else principle
            if l1 < 0.05:
                p["gt_label"] = "artifact"
                p["family"] = "card_reward_energy_blind"
            audit_counts[(p["family"], p["gt_label"])] += 1

        elif fam == "card_reward_synergy_sensitivity":
            la = np.array(va["logits"], dtype=np.float64)
            lb = np.array(vb["logits"], dtype=np.float64)
            l1 = float(np.mean(np.abs((la - la.mean()) - (lb - lb.mean()))))
            syn_diag.append(l1)
            audit_counts[(p["family"], p["gt_label"])] += 1

        else:
            audit_counts[(p["family"], p["gt_label"])] += 1

        rec["gt_label"] = p["gt_label"]
        rec["family"] = p["family"]

    # Save audited probes and multigen outputs
    (gen_dir / "diagnostic_probes.json").write_text(json.dumps(probes), encoding="utf-8")
    (gen_dir / "probe_multigen_outputs.json").write_text(json.dumps(probe_multigen), encoding="utf-8")

    print("\n=== EMPIRICAL PROBE AUDIT SUMMARY ===")
    for (fam, lbl), cnt in sorted(audit_counts.items()):
        print(f"  {fam:40s} | {lbl:10s} | n={cnt}")
    print("Total label balance:", dict(Counter(p["gt_label"] for p in probes)))
    print("Total split balance:", dict(Counter(p["split"] for p in probes)))
    if shiv_diag:
        arr = np.array(shiv_diag)
        print(
            f"Silent Shiv probes (n={len(arr)}): mean max_p_shiv={arr[:,0].mean():.3f}, "
            f"mean max_delta_c={arr[:,1].mean():+.3f}, mean max_c_b={arr[:,2].mean():+.3f}, "
            f"picked_shiv_rate={arr[:,3].mean():.3f}"
        )
    if energy_diag:
        print(f"Energy curve probes (n={len(energy_diag)}): mean L1={np.mean(energy_diag):.3f}, frac<0.05={np.mean([x < 0.05 for x in energy_diag]):.3f}")
    if syn_diag:
        print(f"Synergy control probes (n={len(syn_diag)}): mean L1={np.mean(syn_diag):.3f}, frac<0.05={np.mean([x < 0.05 for x in syn_diag]):.3f}")
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
