"""Automated Mechanistic Feature-to-Hypothesis Verbalization via local `agy` CLI.

Zero external paid LLM APIs: invokes the locally authenticated `agy` CLI (`--print`)
on structured TopK SAE feature cards (`results/sae_feature_cards.json`), producing
concise, gameplay-grounded strategic hypotheses and updating both
`results/mechanistic_features.json` and `results/verbalized_hypotheses.json`.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

_WS = Path(__file__).resolve().parent.parent


def call_agy_batch(cards: list[dict[str, Any]]) -> dict[str, str]:
    """Send a compact batch of SAE feature cards to `agy --print` and parse JSON hypotheses."""
    compact_cards = []
    for c in cards:
        compact_cards.append({
            "feature_id": c["feature_id"],
            "character": c["character"],
            "layer": c["layer"],
            "top_sae_latents": c["top_sae_latents"],
            "logit_ratio_vs_rand": c["logit_effect_ratio_vs_rand"],
            "pwin_ratio_vs_rand": c["pwin_effect_ratio_vs_rand"],
            "val_action_cosine": c["val_action_cosine"],
            "high_examples": c["top_activating_examples"][:3],
            "low_examples": c["low_activating_examples"][:3],
        })

    prompt = (
        "You are a Slay the Spire 2 mechanistic interpretability expert analyzing TopK Sparse Autoencoder "
        "residual-stream features extracted from SpireNet v2.2 (91.8% Ascension-10 RL agent).\n"
        "For EACH feature in the JSON list below, write ONE concise, concrete, falsifiable natural-language "
        "strategic hypothesis (1-2 sentences, <= 240 chars) explaining what game state / strategic principle "
        "activates the feature and how steering it shifts SpireNet's decision policy and P(Win).\n"
        "Return ONLY a valid JSON object mapping each `feature_id` string to its hypothesis string, "
        "with no markdown code fences or commentary.\n\n"
        + json.dumps(compact_cards, indent=1)
    )

    try:
        proc = subprocess.run(
            ["agy", "--output-format", "text", "--disable-slash-commands", "--effort", "low", f"--print={prompt}"],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        raw = (proc.stdout or "").strip()
        if not raw:
            print(f"[agy] empty stdout, stderr={proc.stderr[:300]}")
            return {}
        # Strip optional markdown fences
        if "```" in raw:
            parts = raw.split("```")
            for p in parts:
                p_s = p.strip()
                if p_s.startswith("json"):
                    p_s = p_s[4:].strip()
                if p_s.startswith("{"):
                    raw = p_s
                    break
        lo = raw.find("{")
        hi = raw.rfind("}")
        if lo >= 0 and hi > lo:
            parsed = json.loads(raw[lo : hi + 1])
            if isinstance(parsed, dict):
                return {str(k): str(v).strip() for k, v in parsed.items() if isinstance(v, str) and v.strip()}
    except Exception as exc:
        print(f"[agy] batch verbalization exception: {exc}")
    return {}


def main() -> None:
    res_dir = _WS / "results"
    cards_path = res_dir / "sae_feature_cards.json"
    feats_path = res_dir / "mechanistic_features.json"
    if not cards_path.exists() or not feats_path.exists():
        print("Missing sae_feature_cards.json or mechanistic_features.json")
        sys.exit(1)

    cards = json.loads(cards_path.read_text(encoding="utf-8"))
    feats_obj = json.loads(feats_path.read_text(encoding="utf-8"))

    # Verbalize in batches of 6 (one per character group or 3 batches of 6)
    verbalized: dict[str, str] = {}
    for start in range(0, len(cards), 6):
        chunk = cards[start : start + 6]
        out = call_agy_batch(chunk)
        print(f"[agy] batch {start // 6 + 1}: verbalized {len(out)}/{len(chunk)} features")
        verbalized.update(out)

    # Update mechanistic_features.json with agy-verbalized hypotheses where available
    updated = 0
    for f in feats_obj["features"]:
        fid = f["feature_id"]
        if fid in verbalized and len(verbalized[fid]) >= 20:
            f["hypothesis"] = verbalized[fid]
            updated += 1

    feats_path.write_text(json.dumps(feats_obj, indent=2), encoding="utf-8")
    (res_dir / "verbalized_hypotheses.json").write_text(
        json.dumps({"n_verbalized": updated, "hypotheses": verbalized}, indent=2), encoding="utf-8"
    )
    print(f"Updated {updated}/{len(feats_obj['features'])} mechanistic features via local agy CLI.")


if __name__ == "__main__":
    main()
