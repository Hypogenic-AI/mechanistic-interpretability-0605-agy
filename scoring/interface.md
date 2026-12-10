# Artifact Protocol

The experiment_runner must produce the artifacts below. Conform exactly to
paths, signatures, and schemas. Any deviation will cause the post-run
scorer to fail.

## Files to produce

| Path | Purpose | Required |
|---|---|---|
| `src/non_neural_advisor.py` | Standalone zero-PyTorch human-readable non-neural strategic advisor and diagnostic probe classifier | yes |
| `results/rulebook.json` | Compact human-readable JSON rulebook of verbalized strategic hypotheses and weights used by `src/non_neural_advisor.py` | yes |
| `results/mechanistic_features.json` | Exported mechanistic concept directions (`blocks[layer]` residual-stream vectors) linked to rules for causal verification | yes |

## Entry points

### `src/non_neural_advisor.py`

Must be a standalone, **zero-PyTorch**, human-readable non-neural Python
module. It must **not** import neural-network or serialized-weight libraries
(`torch`, `tensorflow`, `jax`, `onnxruntime`, `transformers`, `safetensors`,
`sklearn.neural_network`, `pickle`, `joblib`, `marshal`) and must **not**
load binary model weight files (`.pt`, `.pth`, `.ckpt`, `.bin`, `.onnx`,
`.npy`, `.npz`). It may read `results/rulebook.json` and the static game
ontology JSON files under `code/spire-advisor/vocab/`.

Must define three top-level functions:

```python
def predict(state: dict) -> dict:
    """Return unnormalized action scores and predicted win probability for a decision state."""
```

- `state`: JSON-compatible `dict` with keys:
  - `state_id` (`str`): opaque identifier
  - `character` (`str`): one of `"SILENT"`, `"IRONCLAD"`, `"DEFECT"`, `"REGENT"`, `"NECROBINDER"`, `"FOOL"`
  - `screen` (`str`): one of `"CARD_REWARD"`, `"SHOP"`, `"REST"`, `"DECK_UPGRADE"`
  - `act` (`int`): `1`, `2`, or `3`
  - `floor` (`int`): total floor (`1..51`)
  - `hp` (`int`), `max_hp` (`int`), `gold` (`int`), `max_energy` (`int`)
  - `boss` (`str`): act boss encounter vocab name (e.g. `"THE_KIN_BOSS"`)
  - `deck` (`list[dict]`): each entry has `{"card": str, "count": int, "upgraded": int}`
  - `relics` (`list[str]`): owned relic vocab names
  - `actions` (`list[dict]`): legal actions in order, each containing `"index"` (`int`) and `"type"` (`str`):
    - For `"CARD_REWARD"`: `{"index": i, "type": "PICK_CARD", "card": str, "upgraded": int}` or `{"index": i, "type": "SKIP"}`
    - For `"SHOP"`: `{"index": i, "type": "BUY_CARD", "card": str, "upgraded": int, "price": int}`, `{"index": i, "type": "BUY_RELIC", "relic": str, "price": int}`, `{"index": i, "type": "REMOVE_CARD", "price": int}`, or `{"index": i, "type": "LEAVE_SHOP"}`
    - For `"REST"`: `{"index": i, "type": "HEAL"}` or `{"index": i, "type": "SMITH"}`
    - For `"DECK_UPGRADE"`: `{"index": i, "type": "UPGRADE_CARD", "card": str, "upgraded": int}`
- Returns: `dict` with keys:
  - `"action_scores"` (`list[float]`): finite unnormalized log-probabilities/scores of length `len(state["actions"])`
  - `"predicted_pwin"` (`float`): predicted win probability in `[0.0, 1.0]`
- No side effects. No external network or subprocess I/O during the call. Deterministic.
- Must be importable via `importlib.util` without command-line args.

```python
def predict_feature_effect(feature_id: str, state: dict) -> dict:
    """Predict the directional policy-logit and win-rate shift induced by mechanistic feature `feature_id` on `state`."""
```

- `feature_id` (`str`): matches a `"feature_id"` entry in `results/mechanistic_features.json`
- `state` (`dict`): same schema as `predict(state)`
- Returns: `dict` with keys:
  - `"action_deltas"` (`list[float]`): finite predicted signed shift per action of length `len(state["actions"])`
  - `"pwin_delta"` (`float`): finite predicted signed shift in $P(\text{Win})$
- Pure non-neural computation from `state` and `results/rulebook.json`. Deterministic.

```python
def classify_diagnostic_probe(probe: dict) -> dict:
    """Classify whether a single-model behavioral probe reflects a genuine superhuman principle or an RL artifact."""
```

- `probe`: JSON-compatible `dict` with keys:
  - `probe_id` (`str`): opaque identifier
  - `character` (`str`): character vocab name
  - `screen` (`str`): screen name (`"CARD_REWARD"`, `"SHOP"`, `"REST"`, `"DECK_UPGRADE"`, `"DECK_ENCHANT"`, `"DECK_REMOVAL"`, `"DECK_TRANSFORM"`, `"DOLLYS_MIRROR"`)
  - `state_a` (`dict`), `state_b` (`dict`): paired decision states following the `state` schema (for `"DECK_ENCHANT"`, states also include `"enchantment": str` and `"enchantment_amount": int`; for `"DECK_ENCHANT"`, `"DECK_REMOVAL"`, `"DECK_TRANSFORM"`, and `"DOLLYS_MIRROR"`, action entries have `{"index": i, "type": "SELECT_CARD", "card": str, "upgraded": int}`)
  - `v22_outputs` (`dict`): `{"state_a": {"logits": list[float], "probs": list[float], "action": int, "margin": float, "pwin": float, "value": float}, "state_b": {...}}`
- Returns: `dict` with keys:
  - `"label"` (`str`): either `"principle"` or `"artifact"`
  - `"artifact_prob"` (`float`): probability in `[0.0, 1.0]` that the probe is an RL artifact
  - `"predicted_emergence_score"` (`float`): finite scalar (higher for late-emerging genuine strategic principles, lower for static or inverted RL artifacts)
- Pure non-neural computation. Deterministic.

### `results/rulebook.json`

Human-readable JSON file ($\le 512$ KB) containing compact, named strategic rules used by `src/non_neural_advisor.py`:

```json
{
  "version": "1.0",
  "rules": [
    {
      "rule_id": "silent_act1_block_over_greed",
      "character": "SILENT",
      "screen": "CARD_REWARD",
      "hypothesis": "Natural-language description of the strategic rule",
      "weight": 1.25,
      "feature_id": "optional_linked_mechanistic_feature_id"
    }
  ]
}
```

- Must contain a `"rules"` list with `1 <= len(rules) <= 120` active human-readable rules.
- Each rule must be a `dict` with non-empty string `"rule_id"` and `"hypothesis"`, and numeric `"weight"`.
- Must not embed dense unnamed weight matrices (no numeric array inside `results/rulebook.json` may exceed 64 elements).

### `results/mechanistic_features.json`

JSON file exporting discovered internal mechanistic concept directions (e.g., from TopK SAEs, Skip Transcoders, Crosscoders, linear probes, or attention circuits) for live residual-stream verification inside SpireNet `v2.2`:

```json
{
  "features": [
    {
      "feature_id": "silent_L5_f1024",
      "rule_id": "silent_act1_block_over_greed",
      "character": "SILENT",
      "layer": 5,
      "token_scope": "global",
      "direction": [0.01, -0.02, "... 384 floats total ..."],
      "hypothesis": "Human-readable description of what this residual direction encodes",
      "is_artifact": false
    }
  ]
}
```

- Must contain a `"features"` list with at least 4 distinct non-artifact (`"is_artifact": false`) features spanning at least 2 characters.
- `"character"` must be one of `"SILENT"`, `"IRONCLAD"`, `"DEFECT"`, `"REGENT"`, `"NECROBINDER"`, `"FOOL"`.
- `"layer"` must be an integer transformer block index (`0 <= layer < 12` for `"DEFECT"`, `0 <= layer < 8` for all other characters).
- `"token_scope"` must be one of `"global"` (token 0), `"decision"` (token 1), or `"all"` (all active tokens).
- `"direction"` must be a finite numeric list of length `384` with nonzero $L_2$ norm.

## Invocation

`src/non_neural_advisor.py` is imported via `importlib.util` and its functions
`predict(state)`, `predict_feature_effect(feature_id, state)`, and
`classify_diagnostic_probe(probe)` are called directly in-process on private
decision states and diagnostic probes. `results/rulebook.json` is validated for
compactness and human-readability, and the residual-stream directions in
`results/mechanistic_features.json` are evaluated via forward-hook directional
steering inside the corresponding SpireNet `v2.2` checkpoints alongside
`predict_feature_effect(feature_id, state)`.

## What is measured (context only — do not tune)

- **counterintuitive_top1_acc** (direction: max, Top-1 decision agreement of the compact zero-PyTorch non-neural advisor with SpireNet `v2.2` on held-out counter-intuitive states)
- **counterintuitive_kl** (direction: min, mean KL divergence between SpireNet `v2.2`'s action distribution and the compact zero-PyTorch non-neural advisor on held-out counter-intuitive states)
- **causal_faithfulness_score** (direction: max, live residual-stream steering effect over matched-norm orthogonal random controls combined with directional alignment against `predict_feature_effect` inside SpireNet `v2.2`)
- **artifact_and_emergence_score** (direction: max, balanced macro-F1 separating genuine superhuman principles from ground-truth RL artifacts combined with Spearman rank correlation of predicted vs. empirical developmental emergence)

Test inputs, the baseline, and numeric targets are private. Do not read
`scoring/eval.py`, `scoring/targets.json`, or anything under `data/.test/`.
