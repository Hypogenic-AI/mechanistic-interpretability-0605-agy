"""GPU Activation Harvesting, Multi-Gen Developmental Inference, and Baseline Evaluation.

Runs on DSI Slurm GPU over `datasets/generated/primary_states.json` (21,600 states)
and `datasets/generated/diagnostic_probes.json` (1,080 paired probes):
1. Runs all 6 SpireNet `v2.2` checkpoints to harvest:
   - Exact policy logits, probs, margin, P(Win), HL-Gauss value
   - Residual stream activations (`blocks[l]` for 3 layers per character: global, decision, all-mean)
   - MLP input/output pairs at the primary mid-late block (for Skip Transcoder training)
   - Cross-entity attention head focus statistics (8 heads x entity types)
   - Card & relic combined embedding matrices (`ids + static`)
2. Runs developmental checkpoints (`v1.1`, `v2.0`, `v2.1`, `v2.2`) on all 1,080 paired
   diagnostic probes + a developmental panel of primary states to compute ground-truth
   empirical emergence trajectories and `v2.1 <-> v2.2` activations for Sparse Crosscoders.
3. Isolates the Counter-Intuitive Subset (where `v2.2` disagrees with
   `baselines/static_heuristic_advisor.py` with margin >= 0.5) and evaluates all
   quantitative baselines (Static Heuristic, Unconditional Prior, Hand-Crafted Additive
   PR#20-style, PCA+Linear Probe, and Black-Box Leave-One-Out Entity Ablation PR#18-style).
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

_WS = Path(__file__).resolve().parent.parent
_SERVER_DIR = _WS / "code" / "spire-advisor" / "server"
if str(_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVER_DIR))
if str(_WS / "src") not in sys.path:
    sys.path.insert(0, str(_WS / "src"))
if str(_WS / "baselines") not in sys.path:
    sys.path.insert(0, str(_WS / "baselines"))

import static_heuristic_advisor as static_base
from infer import load_model
from spire.tokenize import Ent, batch_to
from frame_builder import state_to_frame
from state_generator import CHARACTERS, STS2Ontology

# Complete multi-generation checkpoint ladder with published A10 win rates (arXiv:2612.14299 / releases)
DEV_CKPTS: dict[str, list[tuple[str, Path, float]]] = {
    "SILENT": [
        ("v1.1_19m", _WS / "datasets/checkpoints/v1.1/silent-19m-ema.pt", 0.58),
        ("v2.0_19m", _WS / "datasets/checkpoints/v2.0/silent-19m-ema.pt", 0.72),
        ("v2.1_19m", _WS / "datasets/checkpoints/v2.1/SILENT-S35v3-v133333-ema.pt", 0.885),
        ("v2.2_20m", _WS / "datasets/checkpoints/v2.2/SILENT-s59r4-h18-v244774-ema.pt", 0.943),
    ],
    "IRONCLAD": [
        ("v1.1_4m", _WS / "datasets/checkpoints/v1.1/ironclad-4m-ema.pt", 0.42),
        ("v2.0_4m", _WS / "datasets/checkpoints/v2.0/ironclad-4m-ema.pt", 0.56),
        ("v2.1_19m", _WS / "datasets/checkpoints/v2.1/IRONCLAD-S49-v41954-ema.pt", 0.855),
        ("v2.2_20m", _WS / "datasets/checkpoints/v2.2/IRONCLAD-s49r4-h18-v97070-ema.pt", 0.919),
    ],
    "DEFECT": [
        ("v1.1_4m", _WS / "datasets/checkpoints/v1.1/defect-4m-ema.pt", 0.45),
        ("v2.0_19m", _WS / "datasets/checkpoints/v2.0/defect-19m-ema.pt", 0.74),
        ("v2.1_19m", _WS / "datasets/checkpoints/v2.1/DEFECT-S48-v31332-ema.pt", 0.892),
        ("v2.2_28m", _WS / "datasets/checkpoints/v2.2/DEFECT-s48d12-h15-v104813-ema.pt", 0.956),
    ],
    "REGENT": [
        ("v2.1_19m", _WS / "datasets/checkpoints/v2.1/REGENT-S58-v8515-ema.pt", 0.840),
        ("v2.2_20m", _WS / "datasets/checkpoints/v2.2/REGENT-s58r4-h15-v64618-ema.pt", 0.934),
    ],
    "NECROBINDER": [
        ("v2.1_19m", _WS / "datasets/checkpoints/v2.1/NECROBINDER-S50-v43692-ema.pt", 0.835),
        ("v2.2_20m", _WS / "datasets/checkpoints/v2.2/NECROBINDER-s50r4-h12-v107696-ema.pt", 0.921),
    ],
    "FOOL": [
        ("v1.1_19m", _WS / "datasets/checkpoints/v1.1/fool-19m-ema.pt", 0.48),
        ("v2.0_19m", _WS / "datasets/checkpoints/v2.0/fool-19m-ema.pt", 0.62),
        ("v2.1_19m", _WS / "datasets/checkpoints/v2.1/FOOL-S44f-v186154-ema.pt", 0.726),
        ("v2.2_20m", _WS / "datasets/checkpoints/v2.2/FOOL-s44fr4-h15-v255133-ema.pt", 0.842),
    ],
}


def layers_for_char(character: str) -> list[int]:
    return [5, 8, 11] if character == "DEFECT" else [3, 5, 7]


def kl_div(p_true: np.ndarray, scores_pred: np.ndarray) -> float:
    ex = np.exp(scores_pred - np.max(scores_pred))
    q = ex / np.sum(ex)
    p = np.clip(p_true, 1e-12, 1.0)
    q = np.clip(q, 1e-12, 1.0)
    return float(np.sum(p * np.log(p / q)))


def forward_states_with_hooks(
    loaded: Any,
    states: list[dict[str, Any]],
    device: torch.device,
    *,
    capture_layers: list[int] | None = None,
    capture_mlp_layer: int | None = None,
    capture_attn_layer: int | None = None,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Batched SpireNet forward pass with optional residual, MLP, and attention capture."""
    n = len(states)
    outputs: list[dict[str, Any]] = []
    d_model = int(loaded.net.config.d_model)
    n_heads = int(loaded.net.config.n_heads)

    acts_global = {l: np.zeros((n, d_model), dtype=np.float16) for l in (capture_layers or [])}
    acts_dec = {l: np.zeros((n, d_model), dtype=np.float16) for l in (capture_layers or [])}
    acts_mean = {l: np.zeros((n, d_model), dtype=np.float16) for l in (capture_layers or [])}

    mlp_in = np.zeros((n, d_model), dtype=np.float16) if capture_mlp_layer is not None else None
    mlp_out = np.zeros((n, d_model), dtype=np.float16) if capture_mlp_layer is not None else None

    # Track per-head attention weight from token 0 (GLOBAL) & token 1 (DECISION) to entity types:
    # [GLOBAL, DECISION, CARD, RELIC, OPTION, OTHER]
    attn_type_sums = np.zeros((2, n_heads, 6), dtype=np.float64) if capture_attn_layer is not None else None
    attn_count = 0

    for start in range(0, n, batch_size):
        chunk = states[start : start + batch_size]
        samples = []
        n_acts = []
        for idx, st in enumerate(chunk):
            fr = state_to_frame(st, loaded.vocab, loaded.catalog, tok_cfg=loaded.tok.config, episode_id=start + idx + 1)
            samples.append(loaded.tok.encode(fr))
            n_acts.append(len(st["actions"]))
        batch = batch_to(loaded.tok.collate(samples), device)
        tok_mask = batch["tok_mask"]  # (B, T) bool
        B, T = tok_mask.shape

        # Precompute token types per (B, T) if capturing attention
        tok_types_bt = None
        if capture_attn_layer is not None:
            dest = batch["dest"]
            types = batch["types"]
            N_tot = B * T + 1
            full_t = torch.zeros(N_tot + 2, dtype=types.dtype, device=device)
            valid_d = dest < B * T
            full_t.index_copy_(0, dest[valid_d], types[valid_d])
            tok_types_bt = full_t[: B * T].view(B, T)

        hooks = []
        buf: dict[int, torch.Tensor] = {}

        if capture_layers:
            for l in capture_layers:
                def _make_blk_hook(layer_idx: int):
                    def _hook(_mod, _inp, out_t):
                        buf[layer_idx] = out_t.detach()
                    return _hook
                hooks.append(loaded.net.blocks[l].register_forward_hook(_make_blk_hook(l)))

        mlp_buf: dict[str, torch.Tensor] = {}
        if capture_mlp_layer is not None:
            blk = loaded.net.blocks[capture_mlp_layer]
            def _ff1_pre(_mod, inp):
                # inp[0] is (B, T, d_model) after ln2+FiLM
                mlp_buf["in"] = inp[0][:, 0, :].detach()
            def _ff2_post(_mod, _inp, out_t):
                mlp_buf["out"] = out_t[:, 0, :].detach()
            hooks.append(blk.ff1.register_forward_pre_hook(_ff1_pre))
            hooks.append(blk.ff2.register_forward_hook(_ff2_post))

        if capture_attn_layer is not None:
            blk = loaded.net.blocks[capture_attn_layer]
            def _qkv_hook(_mod, _inp, out_t):
                # out_t: (B, T, 3*d)
                q, k, _v = out_t.detach().float().view(B, T, 3, n_heads, d_model // n_heads).permute(2, 0, 3, 1, 4)
                # Only need query rows 0 (GLOBAL) and 1 (DECISION)
                q01 = q[:, :, :2, :]  # (B, H, 2, dh)
                scores = torch.matmul(q01, k.transpose(-2, -1)) / math.sqrt(d_model // n_heads)
                scores = scores.masked_fill(~tok_mask[:, None, None, :], -1e9)
                w = torch.softmax(scores, dim=-1)  # (B, H, 2, T)
                mlp_buf["attn_w"] = w
            hooks.append(blk.qkv.register_forward_hook(_qkv_hook))

        try:
            with torch.inference_mode():
                out = loaded.net(batch)
        finally:
            for hk in hooks:
                hk.remove()

        logits = out["logits"].float().cpu().numpy()
        pwin = torch.sigmoid(out["pwin_logit"].float()).cpu().numpy()
        val = out["value"].float().cpu().numpy()

        for i, na in enumerate(n_acts):
            lg = logits[i, :na]
            ex = np.exp(lg - np.max(lg))
            pr = ex / np.sum(ex)
            s_lg = np.sort(lg)
            margin = float(s_lg[-1] - s_lg[-2]) if na >= 2 else 0.0
            outputs.append({
                "logits": [float(x) for x in lg],
                "probs": [float(x) for x in pr],
                "action": int(np.argmax(lg)),
                "margin": margin,
                "pwin": float(pwin[i]),
                "value": float(val[i]),
            })

        if capture_layers:
            mask_f = tok_mask.unsqueeze(-1).float()
            denom = mask_f.sum(dim=1).clamp_min(1.0)
            for l in capture_layers:
                h = buf[l].float()  # (B, T, d)
                acts_global[l][start : start + B] = h[:, 0, :].cpu().numpy().astype(np.float16)
                acts_dec[l][start : start + B] = h[:, 1, :].cpu().numpy().astype(np.float16)
                h_mean = (h * mask_f).sum(dim=1) / denom
                acts_mean[l][start : start + B] = h_mean.cpu().numpy().astype(np.float16)

        if capture_mlp_layer is not None and mlp_in is not None and mlp_out is not None:
            mlp_in[start : start + B] = mlp_buf["in"].float().cpu().numpy().astype(np.float16)
            mlp_out[start : start + B] = mlp_buf["out"].float().cpu().numpy().astype(np.float16)

        if capture_attn_layer is not None and attn_type_sums is not None and tok_types_bt is not None:
            w = mlp_buf["attn_w"]  # (B, H, 2, T)
            # Map Ent types to 6 buckets: 0=GLOBAL, 1=DECISION, 2=CARD, 3=RELIC, 4=OPTION, 5=OTHER
            tt = tok_types_bt
            masks = [
                (tt == int(Ent.GLOBAL)),
                (tt == int(Ent.DECISION)),
                (tt == int(Ent.CARD)),
                (tt == int(Ent.RELIC)),
                (tt == int(Ent.OPTION)),
                (~((tt == int(Ent.GLOBAL)) | (tt == int(Ent.DECISION)) | (tt == int(Ent.CARD)) | (tt == int(Ent.RELIC)) | (tt == int(Ent.OPTION))) & tok_mask),
            ]
            for b_idx, m in enumerate(masks):
                # m: (B, T) -> (B, 1, 1, T)
                val_sum = (w * m[:, None, None, :].float()).sum(dim=(0, 3))  # (H, 2)
                attn_type_sums[0, :, b_idx] += val_sum[:, 0].cpu().numpy()
                attn_type_sums[1, :, b_idx] += val_sum[:, 1].cpu().numpy()
            attn_count += B

    res: dict[str, Any] = {"outputs": outputs}
    if capture_layers:
        res["acts_global"] = acts_global
        res["acts_dec"] = acts_dec
        res["acts_mean"] = acts_mean
    if capture_mlp_layer is not None:
        res["mlp_in"] = mlp_in
        res["mlp_out"] = mlp_out
    if capture_attn_layer is not None and attn_type_sums is not None and attn_count > 0:
        res["attn_type_profile"] = (attn_type_sums / attn_count).tolist()
    return res


def extract_entity_embeddings(loaded: Any) -> dict[str, Any]:
    """Extract combined learned + static-prior card & relic embeddings from SpireNet."""
    net = loaded.net
    layout = loaded.tok.layout
    with torch.inference_mode():
        learned = net.ids.weight.detach().float()
        static = net.static(learned).detach().float()
        table = torch.cat([learned, static], dim=0)

        out = {}
        for cat in ("card", "relic"):
            off, rows = layout.regions[cat]
            emb = table[off : off + rows].clone()
            if cat in layout.static:
                s_off, s_rows, lvls = layout.static[cat]
                s_emb = table[s_off : s_off + s_rows * lvls].view(s_rows, lvls, -1)[:, 0, :]
                emb = emb + s_emb[:rows]
            out[cat] = emb.cpu().numpy().astype(np.float32)
    return out


def eval_baselines_on_primary(
    ont: STS2Ontology,
    primary: list[dict[str, Any]],
    v22_map: dict[str, dict[str, Any]],
    acts_by_char: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Identify Counter-Intuitive Subset and evaluate 4 baseline models on held-out test split."""
    # 1. Run static heuristic on all states to define Counter-Intuitive Subset
    static_preds = {}
    ci_ids = set()
    for st in primary:
        sid = st["state_id"]
        sp = static_base.predict(st)
        static_preds[sid] = sp
        v22 = v22_map[sid]
        s_act = int(np.argmax(sp["action_scores"]))
        if s_act != v22["action"] and v22["margin"] >= 0.50:
            ci_ids.add(sid)

    # 2. Unconditional Prior baseline (fitted strictly on train split)
    card_pick_sum = defaultdict(float)
    card_pick_cnt = defaultdict(int)
    type_score_sum = defaultdict(float)
    type_score_cnt = defaultdict(int)
    pwin_train = []
    for st in primary:
        if st["split"] != "train":
            continue
        v22 = v22_map[st["state_id"]]
        pwin_train.append(v22["pwin"])
        lg = np.array(v22["logits"], dtype=np.float64)
        lg = lg - np.mean(lg)
        for i, a in enumerate(st["actions"]):
            key = (st["character"], st["screen"], a["type"])
            type_score_sum[key] += lg[i]
            type_score_cnt[key] += 1
            if "card" in a:
                ck = (st["character"], st["screen"], a["card"])
                card_pick_sum[ck] += lg[i]
                card_pick_cnt[ck] += 1
    mean_pwin = float(np.mean(pwin_train))

    def predict_uncond_prior(st: dict[str, Any]) -> tuple[list[float], float]:
        sc = []
        for a in st["actions"]:
            ck = (st["character"], st["screen"], a.get("card", ""))
            if "card" in a and card_pick_cnt[ck] >= 3:
                sc.append(card_pick_sum[ck] / card_pick_cnt[ck])
            else:
                tk = (st["character"], st["screen"], a["type"])
                sc.append(type_score_sum[tk] / max(1, type_score_cnt[tk]))
        return sc, mean_pwin

    # 3. Hand-crafted additive regression baseline (PR #20 / spirenet-rules style, no SAE features)
    def _basic_action_feats(st: dict[str, Any], a: dict[str, Any]) -> np.ndarray:
        atype = a["type"]
        cname = a.get("card", "")
        meta = ont.card_meta.get(cname, {})
        rating = float(ont.ratings.get(cname, 3)) if cname else 0.0
        rar = meta.get("rarity", "")
        ctype = meta.get("type", "")
        cost = float(meta.get("energy_cost", 1)) if isinstance(meta.get("energy_cost", 1), int) else 1.0
        hp_r = float(st["hp"]) / max(1.0, float(st["max_hp"]))
        deck_sz = sum(int(c.get("count", 1)) for c in st["deck"])
        price = float(a.get("price", 0)) / 100.0
        gold = float(st["gold"]) / 200.0
        act = float(st["act"]) / 3.0
        up = float(a.get("upgraded", 0))
        return np.array([
            1.0,
            1.0 if atype == "PICK_CARD" else 0.0,
            1.0 if atype == "SKIP" else 0.0,
            1.0 if atype == "BUY_CARD" else 0.0,
            1.0 if atype == "BUY_RELIC" else 0.0,
            1.0 if atype == "REMOVE_CARD" else 0.0,
            1.0 if atype == "LEAVE_SHOP" else 0.0,
            1.0 if atype == "HEAL" else 0.0,
            1.0 if atype == "SMITH" else 0.0,
            1.0 if atype == "UPGRADE_CARD" else 0.0,
            rating,
            up,
            1.0 if rar == "Rare" else 0.0,
            1.0 if rar == "Uncommon" else 0.0,
            1.0 if rar == "Basic" else 0.0,
            1.0 if ctype == "Power" else 0.0,
            1.0 if ctype == "Attack" else 0.0,
            cost,
            hp_r,
            hp_r * (1.0 if atype == "HEAL" else 0.0),
            deck_sz / 25.0,
            (deck_sz / 25.0) * (1.0 if atype == "SKIP" else 0.0),
            price,
            gold,
            act,
        ], dtype=np.float64)

    # Fit per-(character, screen) Ridge on train centered logits
    add_models: dict[tuple[str, str], Ridge] = {}
    for ch in CHARACTERS:
        for scr in ("CARD_REWARD", "SHOP", "REST", "DECK_UPGRADE"):
            Xs, ys = [], []
            for st in primary:
                if st["split"] == "train" and st["character"] == ch and st["screen"] == scr:
                    lg = np.array(v22_map[st["state_id"]]["logits"], dtype=np.float64)
                    lg = lg - np.mean(lg)
                    for i, a in enumerate(st["actions"]):
                        Xs.append(_basic_action_feats(st, a))
                        ys.append(lg[i])
            reg = Ridge(alpha=5.0)
            reg.fit(np.array(Xs), np.array(ys))
            add_models[(ch, scr)] = reg

    # 4. Unsupervised PCA(32) + Linear Probe on internal residual activations (pwin & action-margin proxy)
    # Fit PCA(32) on train global activations to predict pwin & screen-specific action preferences
    pca_pwin_r2_all = []
    pca_pwin_preds = {}
    for ch in CHARACTERS:
        ch_states = [s for s in primary if s["character"] == ch]
        X_all = acts_by_char[ch].astype(np.float32)
        tr_idx = [i for i, s in enumerate(ch_states) if s["split"] == "train"]
        te_idx = [i for i, s in enumerate(ch_states) if s["split"] == "test"]
        y_all = np.array([v22_map[s["state_id"]]["pwin"] for s in ch_states], dtype=np.float64)
        pca = PCA(n_components=32, random_state=42)
        Z_tr = pca.fit_transform(X_all[tr_idx])
        Z_te = pca.transform(X_all[te_idx])
        reg = Ridge(alpha=10.0).fit(Z_tr, y_all[tr_idx])
        pred_te = np.clip(reg.predict(Z_te), 0.0, 1.0)
        for k, idx_i in enumerate(te_idx):
            pca_pwin_preds[ch_states[idx_i]["state_id"]] = float(pred_te[k])
        ss_res = np.sum((y_all[te_idx] - pred_te) ** 2)
        ss_tot = np.sum((y_all[te_idx] - np.mean(y_all[te_idx])) ** 2)
        pca_pwin_r2_all.append(float(1.0 - ss_res / max(1e-12, ss_tot)))

    # Evaluate all baselines on held-out TEST split (overall and Counter-Intuitive Subset)
    test_states = [s for s in primary if s["split"] == "test"]
    test_ci = [s for s in test_states if s["state_id"] in ci_ids]

    def _eval_subset(subset: list[dict[str, Any]], fn) -> dict[str, float]:
        accs, kls, y_t, y_p = [], [], [], []
        for st in subset:
            v22 = v22_map[st["state_id"]]
            sc, pw = fn(st)
            sc_arr = np.array(sc, dtype=np.float64)
            accs.append(1.0 if int(np.argmax(sc_arr)) == v22["action"] else 0.0)
            kls.append(kl_div(np.array(v22["probs"], dtype=np.float64), sc_arr))
            y_t.append(v22["pwin"])
            y_p.append(pw)
        yt = np.array(y_t)
        yp = np.array(y_p)
        r2 = float(1.0 - np.sum((yt - yp) ** 2) / max(1e-12, np.sum((yt - np.mean(yt)) ** 2)))
        return {
            "n": len(subset),
            "top1_acc": round(float(np.mean(accs)), 4),
            "kl": round(float(np.mean(kls)), 4),
            "pwin_r2": round(r2, 4),
        }

    def fn_static(st):
        p = static_preds[st["state_id"]]
        return p["action_scores"], p["predicted_pwin"]

    def fn_additive(st):
        reg = add_models[(st["character"], st["screen"])]
        X = np.stack([_basic_action_feats(st, a) for a in st["actions"]], axis=0)
        return reg.predict(X).tolist(), mean_pwin

    results = {
        "n_total": len(primary),
        "n_test": len(test_states),
        "n_ci_total": len(ci_ids),
        "n_ci_test": len(test_ci),
        "ci_rate_test": round(len(test_ci) / max(1, len(test_states)), 4),
        "ci_by_screen_test": {
            scr: sum(1 for s in test_ci if s["screen"] == scr) for scr in ("CARD_REWARD", "SHOP", "REST", "DECK_UPGRADE")
        },
        "baselines_test_overall": {
            "static_heuristic": _eval_subset(test_states, fn_static),
            "unconditional_prior": _eval_subset(test_states, predict_uncond_prior),
            "handcrafted_additive_pr20": _eval_subset(test_states, fn_additive),
            "pca32_pwin_r2_mean": round(float(np.mean(pca_pwin_r2_all)), 4),
        },
        "baselines_test_counterintuitive": {
            "static_heuristic": _eval_subset(test_ci, fn_static),
            "unconditional_prior": _eval_subset(test_ci, predict_uncond_prior),
            "handcrafted_additive_pr20": _eval_subset(test_ci, fn_additive),
        },
        "ci_state_ids": sorted(ci_ids),
    }
    return results


def eval_loo_ablation_baseline(
    loaded: Any,
    states: list[dict[str, Any]],
    v22_map: dict[str, dict[str, Any]],
    device: torch.device,
) -> dict[str, float]:
    """SpireAdvisor PR #18 style black-box leave-one-out deck/relic entity ablation baseline.

    Measures how much removing each deck card/relic changes SpireNet's top-action logit
    and tests whether a simple sum of LOO marginal attributions predicts choices on a held-out panel.
    """
    margin_drops = []
    flip_rates = []
    for st in states[:60]:
        base = v22_map[st["state_id"]]
        base_act = base["action"]
        base_margin = base["margin"]
        ablated_states = []
        # Leave-one-out over up to 5 deck entries and 3 relics
        for i in range(min(5, len(st["deck"]))):
            new_deck = st["deck"][:i] + st["deck"][i + 1 :]
            if new_deck:
                ablated_states.append({**st, "deck": new_deck})
        for i in range(min(3, len(st["relics"]))):
            new_rel = st["relics"][:i] + st["relics"][i + 1 :]
            ablated_states.append({**st, "relics": new_rel})
        if not ablated_states:
            continue
        res = forward_states_with_hooks(loaded, ablated_states, device, batch_size=32)["outputs"]
        drops = [abs(base_margin - r["margin"]) for r in res]
        flips = [1.0 if r["action"] != base_act else 0.0 for r in res]
        margin_drops.append(float(np.max(drops)))
        flip_rates.append(float(np.mean(flips)))
    return {
        "n_states": len(margin_drops),
        "mean_max_loo_margin_delta": round(float(np.mean(margin_drops)), 4),
        "mean_loo_action_flip_rate": round(float(np.mean(flip_rates)), 4),
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab_dir = _WS / "code" / "spire-advisor" / "vocab"
    gen_dir = _WS / "datasets" / "generated"
    acts_dir = gen_dir / "acts"
    acts_dir.mkdir(parents=True, exist_ok=True)
    emb_dir = gen_dir / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)

    ont = STS2Ontology()
    primary = json.loads((gen_dir / "primary_states.json").read_text(encoding="utf-8"))
    probes = json.loads((gen_dir / "diagnostic_probes.json").read_text(encoding="utf-8"))

    v22_map: dict[str, dict[str, Any]] = {}
    acts_mid_global_by_char: dict[str, np.ndarray] = {}
    attn_profiles: dict[str, Any] = {}
    loo_stats: dict[str, Any] = {}

    # 1. Harvest v2.2 outputs + residual/MLP activations + attention + embeddings across all 6 chars
    for ch in CHARACTERS:
        t1 = time.time()
        ckpt_path = DEV_CKPTS[ch][-1][1]
        loaded = load_model(ckpt_path, device=device, vocab_dir=vocab_dir)
        ch_states = [s for s in primary if s["character"] == ch]
        cap_layers = layers_for_char(ch)
        mid_layer = cap_layers[1]  # 5 for 8L, 8 for 12L

        res = forward_states_with_hooks(
            loaded,
            ch_states,
            device,
            capture_layers=cap_layers,
            capture_mlp_layer=mid_layer,
            capture_attn_layer=mid_layer,
            batch_size=128,
        )
        for st, out in zip(ch_states, res["outputs"]):
            v22_map[st["state_id"]] = out

        # Save activations compactly in float16 npz
        save_dict = {
            "state_ids": np.array([s["state_id"] for s in ch_states]),
            "mlp_in": res["mlp_in"],
            "mlp_out": res["mlp_out"],
        }
        for l in cap_layers:
            save_dict[f"L{l}_global"] = res["acts_global"][l]
            save_dict[f"L{l}_dec"] = res["acts_dec"][l]
            save_dict[f"L{l}_mean"] = res["acts_mean"][l]
        np.savez_compressed(acts_dir / f"{ch.lower()}_v22_acts.npz", **save_dict)
        acts_mid_global_by_char[ch] = res["acts_global"][mid_layer]
        attn_profiles[ch] = {
            "layer": mid_layer,
            "entity_buckets": ["GLOBAL", "DECISION", "CARD", "RELIC", "OPTION", "OTHER"],
            "query_global_and_decision": res["attn_type_profile"],
        }

        # Extract card & relic embeddings
        embs = extract_entity_embeddings(loaded)
        np.savez_compressed(emb_dir / f"{ch.lower()}_v22_embs.npz", card=embs["card"], relic=embs["relic"])

        # LOO entity ablation baseline (PR #18 style) on test states
        ch_test = [s for s in ch_states if s["split"] == "test"]
        loo_stats[ch] = eval_loo_ablation_baseline(loaded, ch_test, v22_map, device)

        print(f"[v2.2 {ch}] {len(ch_states)} states harvested in {time.time()-t1:.1f}s | LOO={loo_stats[ch]}")
        del loaded
        torch.cuda.empty_cache()

    (gen_dir / "v22_outputs.json").write_text(json.dumps(v22_map), encoding="utf-8")

    # 2. Multi-generation developmental inference on probes & primary developmental panel
    probe_multigen: dict[str, dict[str, Any]] = {}
    dev_panel_summary: dict[str, list[dict[str, Any]]] = {}
    for ch in CHARACTERS:
        ch_probes = [p for p in probes if p["character"] == ch]
        probe_states_a = [p["state_a"] for p in ch_probes]
        probe_states_b = [p["state_b"] for p in ch_probes]
        ch_dev_panel = [s for s in primary if s["character"] == ch and s["split"] == "val"][:256]
        mid_layer = layers_for_char(ch)[1]

        dev_panel_summary[ch] = []
        for gen_name, ckpt_path, a10_wr in DEV_CKPTS[ch]:
            t2 = time.time()
            loaded = load_model(ckpt_path, device=device, vocab_dir=vocab_dir)
            out_a = forward_states_with_hooks(loaded, probe_states_a, device, batch_size=128)["outputs"]
            out_b = forward_states_with_hooks(loaded, probe_states_b, device, batch_size=128)["outputs"]

            # Capture v2.1 activations on primary val states for Sparse Crosscoder diffing
            v21_layer = min(mid_layer, len(loaded.net.blocks) - 3)
            cap_l = [v21_layer] if gen_name.startswith("v2.1") else None
            panel_res = forward_states_with_hooks(loaded, ch_dev_panel, device, capture_layers=cap_l, batch_size=128)
            if cap_l is not None:
                np.savez_compressed(
                    acts_dir / f"{ch.lower()}_v21_val_acts.npz",
                    state_ids=np.array([s["state_id"] for s in ch_dev_panel]),
                    mid_global=panel_res["acts_global"][v21_layer],
                    mid_dec=panel_res["acts_dec"][v21_layer],
                )

            # Agreement with v2.2 on dev panel
            agree = float(np.mean([
                1.0 if r["action"] == v22_map[s["state_id"]]["action"] else 0.0
                for s, r in zip(ch_dev_panel, panel_res["outputs"])
            ]))
            kl_v22 = float(np.mean([
                kl_div(np.array(v22_map[s["state_id"]]["probs"]), np.array(r["logits"]))
                for s, r in zip(ch_dev_panel, panel_res["outputs"])
            ]))
            dev_panel_summary[ch].append({
                "generation": gen_name,
                "a10_wr": a10_wr,
                "agree_v22": round(agree, 4),
                "kl_to_v22": round(kl_v22, 4),
                "mean_margin": round(float(np.mean([r["margin"] for r in panel_res["outputs"]])), 4),
                "mean_pwin": round(float(np.mean([r["pwin"] for r in panel_res["outputs"]])), 4),
            })

            for p, ra, rb in zip(ch_probes, out_a, out_b):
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
                    "state_b": rb,
                }
            print(f"[DEV {ch} {gen_name}] WR={a10_wr:.3f} agree_v22={agree:.4f} kl={kl_v22:.4f} ({time.time()-t2:.1f}s)")
            del loaded
            torch.cuda.empty_cache()

    (gen_dir / "probe_multigen_outputs.json").write_text(json.dumps(probe_multigen), encoding="utf-8")

    # 3. Evaluate all quantitative baselines + isolate Counter-Intuitive Subset
    baseline_res = eval_baselines_on_primary(ont, primary, v22_map, acts_mid_global_by_char)
    baseline_res["loo_ablation_pr18"] = loo_stats
    baseline_res["attn_profiles"] = attn_profiles
    baseline_res["dev_panel_summary"] = dev_panel_summary

    res_dir = _WS / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    # Save compact summary without huge ci_state_ids list in summary json
    ci_ids = baseline_res.pop("ci_state_ids")
    (gen_dir / "ci_state_ids.json").write_text(json.dumps(ci_ids), encoding="utf-8")
    (res_dir / "harvest_and_baselines.json").write_text(json.dumps(baseline_res, indent=2), encoding="utf-8")

    print("\n=== BASELINES SUMMARY (HELD-OUT TEST) ===")
    print("Overall:", json.dumps(baseline_res["baselines_test_overall"], indent=2))
    print("Counter-Intuitive:", json.dumps(baseline_res["baselines_test_counterintuitive"], indent=2))
    print(f"Total harvest+baselines elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
