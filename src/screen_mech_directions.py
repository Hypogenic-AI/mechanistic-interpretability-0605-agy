"""Fast GPU screening of SpireNet v2.2 residual-stream causal leverage across
(layer, token_scope) and sparse SAE / Jacobian concept directions.

Strictly uses train states for direction extraction and val states for live SNR
and predictability screening (test split is completely untouched).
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

from infer import load_model
from harvest_and_baselines import DEV_CKPTS, layers_for_char
from mechanistic_decomp import (
    TopKSAE,
    make_orthogonal_random_controls,
    precollate_panel,
    steer_and_measure,
    train_topk_sae,
)
from state_generator import CHARACTERS
import non_neural_advisor as nna


def _sample_panel(ch_states: list[dict[str, Any]], split_name: str, per_scr: int) -> list[dict[str, Any]]:
    out = []
    for scr in ("CARD_REWARD", "SHOP", "REST", "DECK_UPGRADE"):
        cand = [s for s in ch_states if s["split"] == split_name and s["screen"] == scr]
        out.extend(cand[:per_scr])
    return out


def compute_jacobian_and_grads(
    loaded: Any,
    states: list[dict[str, Any]],
    precollated: list[tuple[dict[str, torch.Tensor], list[int]]],
    layer: int,
    token_scope: str,
    device: torch.device,
) -> dict[str, Any]:
    """Compute centered-logit Jacobian Gram M_pol, mean pwin grad, and semantic grads on train panel."""
    # Precompute non-neural advisor centered scores for semantic alignment gradient
    nna_scores = []
    for st in states:
        sc = np.array(nna.predict(st)["action_scores"], dtype=np.float64)
        sc = sc - np.mean(sc)
        nrm = float(np.linalg.norm(sc))
        if nrm > 1e-6:
            sc = sc / nrm
        nna_scores.append(sc)

    M_pol = np.zeros((384, 384), dtype=np.float64)
    g_pwin = np.zeros(384, dtype=np.float64)
    g_margin = np.zeros(384, dtype=np.float64)
    g_skip = np.zeros(384, dtype=np.float64)
    g_rest = np.zeros(384, dtype=np.float64)
    g_nna = np.zeros(384, dtype=np.float64)
    h_norms = []
    h_vecs = []

    n_states = 0
    n_skip = 0
    n_rest = 0
    idx_off = 0

    for batch, n_acts in precollated:
        B = len(n_acts)
        max_a = max(n_acts)
        tok_mask = batch["tok_mask"]
        mask_f = tok_mask.unsqueeze(-1).float()
        tok_cnt = mask_f.sum(dim=1).clamp_min(1.0)  # (B, 1)

        def _reduce_grad(g_h: torch.Tensor) -> torch.Tensor:
            # g_h: (B, T, 384) -> gradient w.r.t. a uniform delta applied to token_scope
            if token_scope == "global":
                return g_h[:, 0, :]
            elif token_scope == "decision":
                return g_h[:, 1, :]
            else:
                return (g_h * mask_f).sum(dim=1)

        def _extract_h(h_t: torch.Tensor) -> torch.Tensor:
            if token_scope == "global":
                return h_t[:, 0, :]
            elif token_scope == "decision":
                return h_t[:, 1, :]
            else:
                return (h_t * mask_f).sum(dim=1) / tok_cnt

        box: dict[str, torch.Tensor] = {}

        def _hook(_mod, _inp, out_t):
            h_req = out_t.detach().requires_grad_(True)
            box["h"] = h_req
            return h_req

        hk = loaded.net.blocks[layer].register_forward_hook(_hook)
        try:
            with torch.enable_grad():
                out = loaded.net(batch)
                h_req = box["h"]
                with torch.no_grad():
                    hv = _extract_h(h_req.detach().float())
                    h_norms.extend(hv.norm(dim=-1).cpu().numpy().tolist())
                    h_vecs.append(hv.cpu().numpy())

                lg = out["logits"].float()
                pw = out["pwin_logit"].float()

                # 1. pwin gradient
                gp = torch.autograd.grad(pw.sum(), h_req, retain_graph=True)[0]
                g_pwin += _reduce_grad(gp.detach().float()).sum(dim=0).cpu().numpy()

                # 2. margin / sharpness gradient: sum_i sum_a softmax(lg)_a * (lg_a - mean_lg)
                # Plus nna_score alignment, skip, rest
                margin_terms = []
                nna_terms = []
                skip_terms = []
                rest_terms = []
                for i in range(B):
                    na = n_acts[i]
                    st = states[idx_off + i]
                    v = lg[i, :na]
                    vc = v - v.mean()
                    probs = torch.softmax(v.detach(), dim=-1)
                    margin_terms.append((probs * vc).sum())
                    w_nna = torch.tensor(nna_scores[idx_off + i], dtype=torch.float32, device=device)
                    nna_terms.append((w_nna * vc).sum())
                    if st["screen"] in ("CARD_REWARD", "SHOP") and na >= 2:
                        skip_terms.append(v[na - 1] - v[: na - 1].mean())
                        n_skip += 1
                    elif st["screen"] == "REST" and na >= 2:
                        rest_terms.append(v[0] - v[1])
                        n_rest += 1

                gm = torch.autograd.grad(torch.stack(margin_terms).sum(), h_req, retain_graph=True)[0]
                g_margin += _reduce_grad(gm.detach().float()).sum(dim=0).cpu().numpy()

                gn = torch.autograd.grad(torch.stack(nna_terms).sum(), h_req, retain_graph=True)[0]
                g_nna += _reduce_grad(gn.detach().float()).sum(dim=0).cpu().numpy()

                if skip_terms:
                    gs = torch.autograd.grad(torch.stack(skip_terms).sum(), h_req, retain_graph=True)[0]
                    g_skip += _reduce_grad(gs.detach().float()).sum(dim=0).cpu().numpy()
                if rest_terms:
                    gr = torch.autograd.grad(torch.stack(rest_terms).sum(), h_req, retain_graph=True)[0]
                    g_rest += _reduce_grad(gr.detach().float()).sum(dim=0).cpu().numpy()

                # 3. Exact centered-logit Jacobian Gram M_pol via per-action-index backward!
                # For each action slot a < max_a, sum (lg[i, a] - mean_lg[i]) over states with na > a
                # Wait: to get sum_i J_i^T J_i exactly, we need per-sample grads, which is fast via
                # random Rademacher projections OR exact loop over action slots when computing per-state!
                # Actually, for each action slot a, we can do `grad` on `sum_i r_i * vc[i, a]`? No,
                # even better: compute per-sample grad of `vc[i, a]` across all `i` simultaneously because
                # sample `i`'s `vc[i, a]` ONLY depends on `h_req[i]`!
                # Therefore `grad(sum_i vc[i, a], h_req)[i]` IS THE EXACT gradient of `vc[i, a]` w.r.t. `h_req[i]`!!
                for a_idx in range(max_a):
                    terms = []
                    valid_i = []
                    for i in range(B):
                        na = n_acts[i]
                        if a_idx < na:
                            v = lg[i, :na]
                            vc = v - v.mean()
                            terms.append(vc[a_idx])
                            valid_i.append(i)
                    if not terms:
                        continue
                    retain = (a_idx < max_a - 1)
                    ga = torch.autograd.grad(torch.stack(terms).sum(), h_req, retain_graph=retain)[0]
                    ga_red = _reduce_grad(ga.detach().float())[valid_i].cpu().numpy().astype(np.float64)
                    # Weight each state by 1 / na so all screens contribute cleanly
                    w_inv = np.array([1.0 / max(1, n_acts[i]) for i in valid_i], dtype=np.float64)[:, None]
                    M_pol += (ga_red * np.sqrt(w_inv)).T @ (ga_red * np.sqrt(w_inv))

                n_states += B
        finally:
            hk.remove()
            loaded.net.zero_grad(set_to_none=True)
        idx_off += B

    M_pol /= max(1, n_states)
    eigvals, eigvecs = np.linalg.eigh(M_pol)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    tr = float(np.sum(np.maximum(eigvals, 0.0)))
    theo_snr = [float(np.sqrt(384.0 * max(0.0, eigvals[k]) / max(1e-12, tr))) for k in range(5)]

    def _unit(v: np.ndarray) -> np.ndarray:
        nrm = float(np.linalg.norm(v))
        return (v / nrm).astype(np.float32) if nrm > 1e-12 else np.zeros(384, dtype=np.float32)

    return {
        "h_norm_mean": float(np.mean(h_norms)),
        "H_mat": np.concatenate(h_vecs, axis=0),
        "M_pol": M_pol,
        "eigvals_top5": [round(float(x), 5) for x in eigvals[:5]],
        "theo_snr_top5": [round(x, 2) for x in theo_snr],
        "dirs": {
            "eig0": _unit(eigvecs[:, 0]),
            "eig1": _unit(eigvecs[:, 1]),
            "eig2": _unit(eigvecs[:, 2]),
            "g_pwin": _unit(g_pwin),
            "g_margin": _unit(g_margin),
            "g_nna": _unit(g_nna),
            "g_skip": _unit(g_skip),
            "g_rest": _unit(g_rest),
        },
    }


def eval_live_snr(
    loaded: Any,
    states: list[dict[str, Any]],
    precollated: list[tuple[dict[str, torch.Tensor], list[int]]],
    layer: int,
    token_scope: str,
    dvec: np.ndarray,
    alpha: float,
    device: torch.device,
    ctrl_cache: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    # Compute or reuse 8 random controls for (layer, token_scope)
    key = (layer, token_scope)
    if key not in ctrl_cache:
        ctrls = make_orthogonal_random_controls(dvec, n_ctrl=8, seed=777 + layer * 13)
        c_lg_all, c_pw_all = [], []
        for rv in ctrls:
            cdlg, cdpw = steer_and_measure(loaded, states, layer, token_scope, rv, alpha, device, precollated=precollated)
            c_lg_all.append(np.array([float(np.linalg.norm(x)) for x in cdlg]))
            c_pw_all.append(np.abs(cdpw))
        ctrl_cache[key] = (np.mean(c_lg_all, axis=0), np.mean(c_pw_all, axis=0))

    c_lg, c_pw = ctrl_cache[key]
    dlg, dpw = steer_and_measure(loaded, states, layer, token_scope, dvec, alpha, device, precollated=precollated)
    f_lg = np.array([float(np.linalg.norm(x)) for x in dlg])
    f_pw = np.abs(dpw)

    lg_snr = float(np.mean(f_lg) / max(1e-8, np.mean(c_lg)))
    pw_snr = float(np.mean(f_pw) / max(1e-8, np.mean(c_pw)))

    # Per-screen logit SNR
    scr_snr = {}
    for scr in ("CARD_REWARD", "SHOP", "REST", "DECK_UPGRADE"):
        idx = [i for i, s in enumerate(states) if s["screen"] == scr]
        if idx:
            scr_snr[scr] = round(float(np.mean(f_lg[idx]) / max(1e-8, np.mean(c_lg[idx]))), 2)

    return {
        "lg_snr": round(lg_snr, 2),
        "pw_snr": round(pw_snr, 2),
        "mean_lg": round(float(np.mean(f_lg)), 4),
        "mean_pw": round(float(np.mean(f_pw)), 4),
        "scr_snr": scr_snr,
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab_dir = _WS / "code" / "spire-advisor" / "vocab"
    primary = json.loads((_WS / "datasets" / "generated" / "primary_states.json").read_text(encoding="utf-8"))

    report: dict[str, Any] = {}
    # Screen ALL 6 characters across late layers & all 3 scopes!
    for ch in CHARACTERS:
        t1 = time.time()
        ch_states = [s for s in primary if s["character"] == ch]
        tr_panel = _sample_panel(ch_states, "train", 30)  # 120 states
        va_panel = _sample_panel(ch_states, "val", 40)    # 160 states

        ckpt_path = DEV_CKPTS[ch][-1][1]
        loaded = load_model(ckpt_path, device=device, vocab_dir=vocab_dir)
        tr_pre = precollate_panel(loaded, tr_panel, device)
        va_pre = precollate_panel(loaded, va_panel, device)

        n_layers = 12 if ch == "DEFECT" else 8
        cand_layers = [n_layers - 3, n_layers - 2, n_layers - 1]
        scopes = ["global", "all", "decision"]

        ch_res: dict[str, Any] = {}
        ctrl_cache: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}
        print(f"\n=== {ch} (layers={cand_layers}) ===")
        for lyr in cand_layers:
            for sc in scopes:
                info = compute_jacobian_and_grads(loaded, tr_panel, tr_pre, lyr, sc, device)
                alpha = 0.25 * info["h_norm_mean"]
                if alpha < 1e-4:
                    continue
                live = {}
                for name in ("eig0", "eig1", "eig2", "g_margin", "g_nna", "g_skip", "g_rest", "g_pwin"):
                    d = info["dirs"][name]
                    if np.linalg.norm(d) < 0.5:
                        continue
                    live[name] = eval_live_snr(loaded, va_panel, va_pre, lyr, sc, d, alpha, device, ctrl_cache)
                ch_res[f"L{lyr}_{sc}"] = {
                    "h_norm": round(info["h_norm_mean"], 3),
                    "alpha": round(alpha, 3),
                    "theo_snr_top5": info["theo_snr_top5"],
                    "live": live,
                }
                e0 = live.get("eig0", {})
                e1 = live.get("eig1", {})
                e2 = live.get("eig2", {})
                gm = live.get("g_margin", {})
                gs = live.get("g_skip", {})
                gp = live.get("g_pwin", {})
                print(
                    f"  L{lyr} {sc:8s} | theo={info['theo_snr_top5'][:3]} | "
                    f"eig0={e0.get('lg_snr')}/{e0.get('pw_snr')} "
                    f"eig1={e1.get('lg_snr')}/{e1.get('pw_snr')} "
                    f"eig2={e2.get('lg_snr')}/{e2.get('pw_snr')} | "
                    f"mrg={gm.get('lg_snr')}/{gm.get('pw_snr')} "
                    f"skp={gs.get('lg_snr')}/{gs.get('pw_snr')} "
                    f"pw={gp.get('lg_snr')}/{gp.get('pw_snr')} | "
                    f"eig0_scr={e0.get('scr_snr')}"
                )
        report[ch] = ch_res
        del loaded
        torch.cuda.empty_cache()
        print(f"  [{ch} done in {time.time() - t1:.1f}s]")

    out_path = _WS / "artifacts" / "screen_mech_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
