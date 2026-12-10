"""End-to-end validation suite for all research outputs, `scoring/interface.md` compliance,
and strict bit-exact non-regression checks for `predict()` and `classify_diagnostic_probe()`."""
from __future__ import annotations

import ast
import importlib.util
import json
import math
import subprocess
import tempfile
from pathlib import Path

_WS = Path(__file__).resolve().parent.parent
_PARENT_COMMIT = "6ad97206230ebca2232469246aeb9e61f9d246a1"


def _load_parent_advisor(tmp_dir: Path):
    """Load parent-commit `src/non_neural_advisor.py` + `results/rulebook.json` cleanly in isolation."""
    adv_src = subprocess.check_output(
        ["git", "-C", str(_WS), "show", f"{_PARENT_COMMIT}:src/non_neural_advisor.py"],
        text=True,
    )
    rb_src = subprocess.check_output(
        ["git", "-C", str(_WS), "show", f"{_PARENT_COMMIT}:results/rulebook.json"],
        text=True,
    )
    adv_p = tmp_dir / "parent_advisor.py"
    rb_p = tmp_dir / "parent_rulebook.json"
    adv_p.write_text(adv_src, encoding="utf-8")
    rb_p.write_text(rb_src, encoding="utf-8")

    spec = importlib.util.spec_from_file_location("parent_advisor_ref", str(adv_p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # Point parent module at workspace vocab and isolated parent rulebook
    mod._VOCAB_DIR = _WS / "code" / "spire-advisor" / "vocab"
    mod._RULEBOOK_PATH = rb_p
    mod._LOADED = False
    return mod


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
    active_rule_ids = set()
    for r in rules:
        assert isinstance(r.get("rule_id"), str) and r["rule_id"].strip()
        assert isinstance(r.get("hypothesis"), str) and r["hypothesis"].strip()
        assert isinstance(r.get("weight"), (int, float)) and math.isfinite(r["weight"])
        active_rule_ids.add(r["rule_id"])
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

    # 3. Verify mechanistic_features.json constraints + pairwise |cos| < 0.50 + rule links
    mf = json.loads((_WS / "results" / "mechanistic_features.json").read_text(encoding="utf-8"))
    feats = mf.get("features", [])
    non_art = [f for f in feats if not f.get("is_artifact", False)]
    assert len(non_art) == 18, f"Expected 18 non-artifact features, got {len(non_art)}"
    valid_chars = {"SILENT", "IRONCLAD", "DEFECT", "REGENT", "NECROBINDER", "FOOL"}
    assert {f["character"] for f in non_art} == valid_chars
    eff_map = rb.get("feature_effects", {})
    by_char: dict[str, list[list[float]]] = {}
    for f in feats:
        ch = f["character"]
        assert ch in valid_chars
        lyr = f["layer"]
        assert isinstance(lyr, int) and 0 <= lyr < (12 if ch == "DEFECT" else 8)
        assert f["token_scope"] in ("global", "decision", "all")
        d = f["direction"]
        assert isinstance(d, list) and len(d) == 384 and all(isinstance(x, (int, float)) and math.isfinite(x) for x in d)
        norm = math.sqrt(sum(x * x for x in d))
        assert abs(norm - 1.0) < 1e-3, f"Direction {f['feature_id']} not unit-norm: {norm}"
        assert f.get("rule_id") in active_rule_ids, f"Feature {f['feature_id']} rule_id not in rulebook: {f.get('rule_id')}"
        assert f["feature_id"] in eff_map, f"Missing feature_effects entry for {f['feature_id']}"
        assert isinstance(eff_map[f["feature_id"]].get("action_terms"), dict)
        assert isinstance(eff_map[f["feature_id"]].get("pwin_terms"), dict)
        by_char.setdefault(ch, []).append(d)

    max_pair_cos = 0.0
    for ch, vecs in by_char.items():
        assert len(vecs) == 3, f"Expected 3 features for {ch}, got {len(vecs)}"
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                dot = sum(a * b for a, b in zip(vecs[i], vecs[j]))
                na = math.sqrt(sum(a * a for a in vecs[i]))
                nb = math.sqrt(sum(b * b for b in vecs[j]))
                c = abs(dot / max(1e-12, na * nb))
                max_pair_cos = max(max_pair_cos, c)
                assert c < 0.50, f"Pairwise |cos| >= 0.50 for {ch}: {c:.4f}"

    # 4. Dynamic importlib.util test & determinism check across all 4 screens & all 6 characters
    spec = importlib.util.spec_from_file_location("advisor_check", str(adv_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    prim = json.loads((_WS / "datasets/generated/primary_states.json").read_text(encoding="utf-8"))
    seen = set()
    tested = 0
    fe_checks = 0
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
                assert sum(abs(x) for x in fe1["action_deltas"]) > 1e-6, f"Zero action_deltas on {f['feature_id']}"
                fe_checks += 1
        tested += 1

    # 5. Deterministic classify_diagnostic_probe check across all 8 screens
    probes = json.loads((_WS / "datasets/generated/diagnostic_probes.json").read_text(encoding="utf-8"))
    pmg = json.loads((_WS / "datasets/generated/probe_multigen_outputs.json").read_text(encoding="utf-8"))
    seen_pscr = set()
    test_probes = []
    for p in probes:
        scr = p["screen"]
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
        if p.get("split") == "test":
            test_probes.append(pin)
        if scr in seen_pscr:
            continue
        seen_pscr.add(scr)
        pr1 = mod.classify_diagnostic_probe(pin)
        pr2 = mod.classify_diagnostic_probe(pin)
        assert pr1 == pr2, f"Non-deterministic classify_diagnostic_probe on {scr}"
        assert pr1["label"] in ("principle", "artifact")
        assert 0.0 <= pr1["artifact_prob"] <= 1.0
        assert math.isfinite(pr1["predicted_emergence_score"])

    # 6. Strict bit-exact non-regression verification against parent commit 6ad9720!
    with tempfile.TemporaryDirectory() as td:
        parent_mod = _load_parent_advisor(Path(td))
        # Check 480 held-out val/test states spanning all 6 chars x 4 screens
        eval_states = []
        for sp in ("val", "test"):
            for ch in sorted(valid_chars):
                for scr in ("CARD_REWARD", "SHOP", "REST", "DECK_UPGRADE"):
                    cands = [s for s in prim if s["split"] == sp and s["character"] == ch and s["screen"] == scr]
                    eval_states.extend(cands[:10])
        for st in eval_states:
            cur_out = mod.predict(st)
            ref_out = parent_mod.predict(st)
            assert cur_out == ref_out, f"Bit-exact predict() regression on {st['state_id']}: {cur_out} vs {ref_out}"

        for pin in test_probes:
            cur_pr = mod.classify_diagnostic_probe(pin)
            ref_pr = parent_mod.classify_diagnostic_probe(pin)
            assert cur_pr == ref_pr, f"Bit-exact classify_diagnostic_probe() regression on {pin['probe_id']}"

    print(
        f"ALL VALIDATION & BIT-EXACT NON-REGRESSION CHECKS PASSED!\n"
        f"  - Checked {tested} (character x screen) primary cells ({fe_checks} feature-effect checks) + {len(seen_pscr)} probe screens deterministically\n"
        f"  - Bit-exact predict() verified on {len(eval_states)} held-out val/test states vs parent {_PARENT_COMMIT[:7]}\n"
        f"  - Bit-exact classify_diagnostic_probe() verified on {len(test_probes)} held-out test probes vs parent {_PARENT_COMMIT[:7]}\n"
        f"  - src/non_neural_advisor.py imports: {sorted(imports)}\n"
        f"  - results/rulebook.json: {rb_size} bytes ({rb_size/1024:.1f} KB), {len(rules)} rules, max_numeric_array={max_arr}\n"
        f"  - results/mechanistic_features.json: {len(non_art)} non-artifact features across 6 chars, max_pairwise_|cos|={max_pair_cos:.4f}"
    )


if __name__ == "__main__":
    main()
