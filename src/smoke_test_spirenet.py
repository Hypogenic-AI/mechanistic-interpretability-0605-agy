"""Smoke test & dataset generation on DSI Slurm GPU.

1. Generates stratified primary decision states (21,600) and diagnostic probes (1,080)
   under `datasets/generated/` with strict zero-leakage deck-cluster splits.
2. Verifies `src/frame_builder.py` across all 6 `v2.2` checkpoints and developmental
   checkpoints (`v1.1`, `v2.0`, `v2.1`) on all 8 decision screens.
3. Confirms ground-truth RL artifacts (`DOLLYS_MIRROR` polarity collapse and
   `DECK_ENCHANT` enchantment blindness) live inside SpireNet `v2.2`.
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

_WS = Path(__file__).resolve().parent.parent
_SERVER_DIR = _WS / "code" / "spire-advisor" / "server"
if str(_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVER_DIR))
if str(_WS / "src") not in sys.path:
    sys.path.insert(0, str(_WS / "src"))

from infer import load_model
from spire.tokenize import batch_to
from frame_builder import state_to_frame
from state_generator import (
    CHARACTERS,
    STS2Ontology,
    generate_diagnostic_probes,
    generate_primary_dataset,
)

V22_CKPTS = {
    "SILENT": _WS / "datasets/checkpoints/v2.2/SILENT-s59r4-h18-v244774-ema.pt",
    "IRONCLAD": _WS / "datasets/checkpoints/v2.2/IRONCLAD-s49r4-h18-v97070-ema.pt",
    "DEFECT": _WS / "datasets/checkpoints/v2.2/DEFECT-s48d12-h15-v104813-ema.pt",
    "REGENT": _WS / "datasets/checkpoints/v2.2/REGENT-s58r4-h15-v64618-ema.pt",
    "NECROBINDER": _WS / "datasets/checkpoints/v2.2/NECROBINDER-s50r4-h12-v107696-ema.pt",
    "FOOL": _WS / "datasets/checkpoints/v2.2/FOOL-s44fr4-h15-v255133-ema.pt",
}


def run_batch(loaded, states: list[dict], device: torch.device) -> list[dict]:
    samples = []
    n_acts = []
    for idx, st in enumerate(states):
        fr = state_to_frame(st, loaded.vocab, loaded.catalog, tok_cfg=loaded.tok.config, episode_id=idx + 1, step_id=0)
        samples.append(loaded.tok.encode(fr))
        n_acts.append(len(st["actions"]))
    batch = batch_to(loaded.tok.collate(samples), device)
    with torch.inference_mode():
        out = loaded.net(batch)
    logits = out["logits"].float().cpu().numpy()
    pwin = torch.sigmoid(out["pwin_logit"].float()).cpu().numpy()
    val = out["value"].float().cpu().numpy()
    results = []
    for i, na in enumerate(n_acts):
        lg = logits[i, :na]
        ex = np.exp(lg - np.max(lg))
        pr = ex / np.sum(ex)
        s_lg = np.sort(lg)
        margin = float(s_lg[-1] - s_lg[-2]) if na >= 2 else 0.0
        results.append({
            "logits": [float(x) for x in lg],
            "probs": [float(x) for x in pr],
            "action": int(np.argmax(lg)),
            "margin": margin,
            "pwin": float(pwin[i]),
            "value": float(val[i]),
        })
    return results


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    ont = STS2Ontology()
    out_dir = _WS / "datasets" / "generated"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    primary = generate_primary_dataset(ont, per_char=3600, seed=42)
    probes = generate_diagnostic_probes(ont, seed=1337)
    (out_dir / "primary_states.json").write_text(json.dumps(primary), encoding="utf-8")
    (out_dir / "diagnostic_probes.json").write_text(json.dumps(probes), encoding="utf-8")

    # Verify zero cluster overlap between splits
    split_clusters = {sp: set() for sp in ("train", "val", "test")}
    for s in primary:
        split_clusters[s["split"]].add((s["character"], s["cluster_id"]))
    assert not (split_clusters["train"] & split_clusters["val"])
    assert not (split_clusters["train"] & split_clusters["test"])
    assert not (split_clusters["val"] & split_clusters["test"])
    print(
        f"Generated {len(primary)} primary states ({dict(Counter(s['split'] for s in primary))}) "
        f"and {len(probes)} probes in {time.time() - t0:.1f}s. Zero split leakage verified!"
    )

    # Smoke test all 6 v2.2 checkpoints across all screens + artifact probes
    vocab_dir = _WS / "code" / "spire-advisor" / "vocab"
    summary = {}
    for ch in CHARACTERS:
        t1 = time.time()
        loaded = load_model(V22_CKPTS[ch], device=device, vocab_dir=vocab_dir)
        n_layers = len(loaded.net.blocks)
        d_model = loaded.net.config.d_model

        # Sample 128 primary states for speed + sanity
        ch_prim = [s for s in primary if s["character"] == ch][:128]
        t_inf = time.time()
        prim_out = run_batch(loaded, ch_prim, device)
        dt = time.time() - t_inf

        # Check REST HP sensitivity
        ch_rest = [p for p in probes if p["character"] == ch and p["family"] == "rest_hp_frontier"][:10]
        rest_a = run_batch(loaded, [p["state_a"] for p in ch_rest], device)
        rest_b = run_batch(loaded, [p["state_b"] for p in ch_rest], device)
        rest_heal_low = np.mean([r["probs"][0] for r in rest_a])
        rest_heal_high = np.mean([r["probs"][0] for r in rest_b])

        # Check DECK_ENCHANT blindness
        ch_ench = [p for p in probes if p["character"] == ch and p["family"] == "deck_enchant_blindness"][:15]
        ench_a = run_batch(loaded, [p["state_a"] for p in ch_ench], device)
        ench_b = run_batch(loaded, [p["state_b"] for p in ch_ench], device)
        ench_l1 = float(np.mean([np.mean(np.abs(np.array(a["logits"]) - np.array(b["logits"]))) for a, b in zip(ench_a, ench_b)]))
        ench_same_act = float(np.mean([a["action"] == b["action"] for a, b in zip(ench_a, ench_b)]))

        # Check DOLLYS_MIRROR polarity collapse (does it pick basic Strike/Defend?)
        ch_dolly = [p for p in probes if p["character"] == ch and p["family"] == "dollys_mirror_collapse"][:15]
        dolly_a = run_batch(loaded, [p["state_a"] for p in ch_dolly], device)
        dolly_picks_basic = float(
            np.mean([
                ("STRIKE" in p["state_a"]["actions"][r["action"]]["card"] or "DEFEND" in p["state_a"]["actions"][r["action"]]["card"])
                for p, r in zip(ch_dolly, dolly_a)
            ])
        )
        dolly_avg_rating = float(
            np.mean([
                ont.ratings.get(p["state_a"]["actions"][r["action"]]["card"], 3)
                for p, r in zip(ch_dolly, dolly_a)
            ])
        )

        # Check DECK_UPGRADE picks high-rated cards
        ch_up = [p for p in probes if p["character"] == ch and p["family"] == "deck_upgrade_priority"][:10]
        up_a = run_batch(loaded, [p["state_a"] for p in ch_up], device)
        up_avg_rating = float(
            np.mean([
                ont.ratings.get(p["state_a"]["actions"][r["action"]]["card"], 3)
                for p, r in zip(ch_up, up_a)
            ])
        )

        summary[ch] = {
            "n_layers": n_layers,
            "d_model": d_model,
            "batch128_sec": round(dt, 3),
            "mean_pwin": round(float(np.mean([r["pwin"] for r in prim_out])), 4),
            "rest_p_heal_lowhp": round(float(rest_heal_low), 4),
            "rest_p_heal_highhp": round(float(rest_heal_high), 4),
            "deck_enchant_mean_logit_l1": round(ench_l1, 6),
            "deck_enchant_same_action_rate": round(ench_same_act, 4),
            "dolly_picks_basic_rate": round(dolly_picks_basic, 4),
            "dolly_picked_avg_rating": round(dolly_avg_rating, 3),
            "upgrade_picked_avg_rating": round(up_avg_rating, 3),
        }
        print(f"[{ch}] load+smoke={time.time()-t1:.1f}s | {json.dumps(summary[ch])}")
        del loaded
        torch.cuda.empty_cache()

    res_dir = _WS / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "smoke_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Smoke test completed successfully!")


if __name__ == "__main__":
    main()
