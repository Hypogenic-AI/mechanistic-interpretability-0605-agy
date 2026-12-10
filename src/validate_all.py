"""End-to-end validation suite for all research outputs and `scoring/interface.md` compliance."""
from __future__ import annotations

import ast
import importlib.util
import json
import math
import sys
from pathlib import Path

_WS = Path(__file__).resolve().parent.parent


def main() -> None:
    required_files = [
        "src/non_neural_advisor.py",
        "results/rulebook.json",
        "results/mechanistic_features.json",
        "results/harvest_and_baselines.json",
        "results/mechanistic_decomp_summary.json",
        "results/autoresearch_iterations.json",
        "results/concrete_case_studies.json",
        "results/metrics.json",
        "figures/fig1_autoresearch_progression.png",
        "figures/fig1_autoresearch_progression.pdf",
        "figures/fig2_causal_steering_faithfulness.png",
        "figures/fig2_causal_steering_faithfulness.pdf",
        "figures/fig3_developmental_emergence.png",
        "figures/fig3_developmental_emergence.pdf",
        "figures/fig4_embedding_and_attention_map.png",
        "figures/fig4_embedding_and_attention_map.pdf",
        "figures/fig5_case_study_patching.png",
        "figures/fig5_case_study_patching.pdf",
    ]
    missing = [p for p in required_files if not (_WS / p).is_file()]
    assert not missing, f"Missing required outputs: {missing}"

    # 1. Verify zero forbidden imports in src/non_neural_advisor.py
    adv_path = _WS / "src" / "non_neural_advisor.py"
    src_text = adv_path.read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    forbidden = {
        "torch", "tensorflow", "jax", "onnxruntime", "transformers",
        "safetensors", "sklearn", "pickle", "joblib", "marshal",
    }
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                imports.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    assert not (imports & forbidden), f"Forbidden imports: {imports & forbidden}"

    # 2. Verify rulebook.json constraints
    rb_path = _WS / "results" / "rulebook.json"
    rb_size = rb_path.stat().st_size
    assert rb_size <= 512 * 1024, f"rulebook.json exceeds 512 KB: {rb_size}"
    rb = json.loads(rb_path.read_text(encoding="utf-8"))
    rules = rb.get("rules", [])
    assert 1 <= len(rules) <= 120, f"rule count out of bounds: {len(rules)}"
    for r in rules:
        assert isinstance(r.get("rule_id"), str) and r["rule_id"].strip()
        assert isinstance(r.get("hypothesis"), str) and r["hypothesis"].strip()
        assert isinstance(r.get("weight"), (int, float)) and math.isfinite(r["weight"])
    max_arr = 0
    def _scan(o):
        nonlocal max_arr
        if isinstance(o, list):
            if o and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in o):
                max_arr = max(max_arr, len(o))
            for x in o:
                _scan(x)
        elif isinstance(o, dict):
            for v in o.values():
                _scan(v)
    _scan(rb)
    assert max_arr <= 64, f"Numeric array > 64 elements in rulebook.json: {max_arr}"

    # 3. Verify mechanistic_features.json constraints
    mf = json.loads((_WS / "results" / "mechanistic_features.json").read_text(encoding="utf-8"))
    feats = mf.get("features", [])
    non_art = [f for f in feats if not f.get("is_artifact", False)]
    assert len(non_art) >= 4
    assert len({f["character"] for f in non_art}) >= 2
    valid_chars = {"SILENT", "IRONCLAD", "DEFECT", "REGENT", "NECROBINDER", "FOOL"}
    for f in feats:
        ch = f["character"]
        assert ch in valid_chars
        lyr = f["layer"]
        assert isinstance(lyr, int) and 0 <= lyr < (12 if ch == "DEFECT" else 8)
        assert f["token_scope"] in ("global", "decision", "all")
        d = f["direction"]
        assert isinstance(d, list) and len(d) == 384 and all(isinstance(x, (int, float)) and math.isfinite(x) for x in d)
        assert math.sqrt(sum(x * x for x in d)) > 1e-6

    # 4. Dynamic importlib.util test & determinism check across all 4 screens & all 6 characters
    spec = importlib.util.spec_from_file_location("advisor_check", str(adv_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    prim = json.loads((_WS / "datasets/generated/primary_states.json").read_text(encoding="utf-8"))
    seen = set()
    tested = 0
    for st in prim:
        k = (st["character"], st["screen"])
        if k in seen:
            continue
        seen.add(k)
        o1 = mod.predict(st)
        o2 = mod.predict(st)
        assert o1 == o2
        assert len(o1["action_scores"]) == len(st["actions"])
        assert all(math.isfinite(x) for x in o1["action_scores"])
        assert 0.0 <= o1["predicted_pwin"] <= 1.0
        for f in non_art:
            if f["character"] == st["character"]:
                fe1 = mod.predict_feature_effect(f["feature_id"], st)
                fe2 = mod.predict_feature_effect(f["feature_id"], st)
                assert fe1 == fe2
                assert len(fe1["action_deltas"]) == len(st["actions"])
                assert all(math.isfinite(x) for x in fe1["action_deltas"])
                assert math.isfinite(fe1["pwin_delta"])
        tested += 1

    # 5. Deterministic classify_diagnostic_probe check across all 8 screens
    probes = json.loads((_WS / "datasets/generated/diagnostic_probes.json").read_text(encoding="utf-8"))
    pmg = json.loads((_WS / "datasets/generated/probe_multigen_outputs.json").read_text(encoding="utf-8"))
    seen_pscr = set()
    for p in probes:
        scr = p["screen"]
        if scr in seen_pscr:
            continue
        seen_pscr.add(scr)
        rec = pmg[p["probe_id"]]
        v22_k = [k for k in rec["generations"] if k.startswith("v2.2")][0]
        pin = {
            "probe_id": p["probe_id"],
            "character": p["character"],
            "screen": scr,
            "state_a": p["state_a"],
            "state_b": p["state_b"],
            "v22_outputs": {
                "state_a": rec["generations"][v22_k]["state_a"],
                "state_b": rec["generations"][v22_k]["state_b"],
            },
        }
        pr1 = mod.classify_diagnostic_probe(pin)
        pr2 = mod.classify_diagnostic_probe(pin)
        assert pr1 == pr2, f"Non-deterministic classify_diagnostic_probe on {scr}"
        assert pr1["label"] in ("principle", "artifact")
        assert 0.0 <= pr1["artifact_prob"] <= 1.0
        assert math.isfinite(pr1["predicted_emergence_score"])

    print(
        f"ALL VALIDATION CHECKS PASSED!\n"
        f"  - Checked {tested} (character x screen) primary cells + {len(seen_pscr)} diagnostic probe screens deterministically\n"
        f"  - src/non_neural_advisor.py imports: {sorted(imports)}\n"
        f"  - results/rulebook.json: {rb_size} bytes, {len(rules)} rules, max_numeric_array={max_arr}\n"
        f"  - results/mechanistic_features.json: {len(non_art)} non-artifact features across {len({f['character'] for f in non_art})} chars"
    )


if __name__ == "__main__":
    main()
