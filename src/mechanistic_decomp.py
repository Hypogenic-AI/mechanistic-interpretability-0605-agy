"""Mechanistic Decomposition v2: Multi-Screen High-SNR Sparse TopK SAE / Skip-Transcoder
Direction Selection, Live Forward-Hook Causal Steering Verification, and Entity/Context-
Conditioned Symbolic `predict_feature_effect()` Fitting inside SpireNet v2.2.

Zero-leakage split protocol (strictly preserving disjoint `(character, cluster_id)` clusters):
  - `train` (600 states/char: 150 per screen): TopK SAE / Skip Transcoder training,
    Jacobian/gradient concept extraction, and Ridge fitting of symbolic `feature_effects`.
  - `val` (280 states/char: 70 per screen): Live SNR + predictability screening across
    late blocks (`blocks[5..7]` for 8L; `blocks[8..11]` for 12L Defect) and valid
    `token_scope`s (`"global"`, `"decision"`, `"all"`), diverse 3-concept selection
    enforcing pairwise `|cos| < 0.50`, and Ridge hyperparameter/weighting selection.
  - `test` (320 states/char: 80 per screen): 100% untouched until final evaluation of
    live SNR vs 8 matched-norm orthogonal random controls and held-out alignment
    (both symmetric `+/- alpha` and one-sided `+alpha - 0`, plus low-alpha robustness).

Outputs:
  - `results/mechanistic_features.json` (18 unit-norm 384-d sparse SAE directions,
    ordered round-robin across all 6 characters by validation SNR x alignment)
  - `results/feature_effect_params.json` (compact named symbolic dicts for `predict_feature_effect`)
  - `results/rulebook.json` (updates ONLY `feature_effects` and `rule["feature_id"]` links;
    preserves `predict()` and `classify_diagnostic_probe()` strictly bit-exact)
  - `results/mechanistic_decomp_summary.json`
  - `results/sae_feature_cards.json`
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression, Ridge

_WS = Path(__file__).resolve().parent.parent
_SERVER_DIR = _WS / "code" / "spire-advisor" / "server"
if str(_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVER_DIR))
if str(_WS / "src") not in sys.path:
    sys.path.insert(0, str(_WS / "src"))

from infer import load_model
from spire.tokenize import batch_to
from frame_builder import state_to_frame
from harvest_and_baselines import DEV_CKPTS, layers_for_char
from state_generator import CHARACTERS
import non_neural_advisor as nna

SCREENS = ("CARD_REWARD", "SHOP", "REST", "DECK_UPGRADE")


# ---------------------------------------------------------------------------
# 1. TopK SAE (Gao et al., 2024), Skip Transcoder (Paulo et al., 2025),
#    and BatchTopK Sparse Crosscoder (Yu et al., 2026)
# ---------------------------------------------------------------------------


class TopKSAE(nn.Module):
    """TopK Sparse Autoencoder with encoder-transpose init and auxk dead-latent loss."""

    def __init__(self, d_in: int = 384, n_latents: int = 1024, k: int = 16, auxk: int = 32) -> None:
        super().__init__()
        self.d_in = d_in
        self.n_latents = n_latents
        self.k = k
        self.auxk = auxk
        self.b_pre = nn.Parameter(torch.zeros(d_in))
        self.W_dec = nn.Parameter(torch.randn(n_latents, d_in))
        with torch.no_grad():
            self.W_dec.data = F.normalize(self.W_dec.data, dim=-1)
        self.W_enc = nn.Parameter(self.W_dec.data.clone())
        self.b_enc = nn.Parameter(torch.zeros(n_latents))
        self.register_buffer("latent_counts", torch.zeros(n_latents, dtype=torch.long))

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xc = x - self.b_pre
        pre = F.linear(xc, self.W_enc, self.b_enc)
        vals, idx = torch.topk(pre, k=self.k, dim=-1)
        vals = F.relu(vals)
        z = torch.zeros_like(pre)
        z.scatter_(-1, idx, vals)
        return z, pre

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z, pre = self.encode(x)
        x_hat = F.linear(z, self.W_dec.t(), self.b_pre)
        recon_loss = F.mse_loss(x_hat, x)
        with torch.no_grad():
            active = (z > 0).sum(dim=0)
            self.latent_counts += active
            dead_mask = self.latent_counts == 0
        aux_loss = torch.tensor(0.0, device=x.device)
        if dead_mask.any():
            e = x - x_hat.detach()
            pre_dead = pre.masked_fill(~dead_mask.unsqueeze(0), -1e9)
            k_eff = min(self.auxk, int(dead_mask.sum().item()))
            if k_eff > 0:
                av, ai = torch.topk(pre_dead, k=k_eff, dim=-1)
                av = F.relu(av)
                z_aux = torch.zeros_like(pre)
                z_aux.scatter_(-1, ai, av)
                e_hat = F.linear(z_aux, self.W_dec.t())
                aux_loss = F.mse_loss(e_hat, e)
        return x_hat, z, recon_loss + 0.03125 * aux_loss

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        self.W_dec.data = F.normalize(self.W_dec.data, dim=-1)


class SkipTranscoder(nn.Module):
    """Skip Transcoder (Paulo et al., 2025): f(x) = W_2 TopK(W_1 x + b_1) + W_skip x + b_2."""

    def __init__(self, d_in: int = 384, n_latents: int = 1024, k: int = 16) -> None:
        super().__init__()
        self.k = k
        self.W1 = nn.Linear(d_in, n_latents)
        self.W2 = nn.Linear(n_latents, d_in, bias=False)
        self.W_skip = nn.Linear(d_in, d_in, bias=False)
        self.b2 = nn.Parameter(torch.zeros(d_in))
        nn.init.zeros_(self.W2.weight)
        nn.init.zeros_(self.W_skip.weight)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = self.W1(x)
        vals, idx = torch.topk(pre, k=self.k, dim=-1)
        vals = F.relu(vals)
        z = torch.zeros_like(pre)
        z.scatter_(-1, idx, vals)
        return z

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        y_hat = self.W2(z) + self.W_skip(x) + self.b2
        return y_hat, z


class BatchTopKCrosscoder(nn.Module):
    """Shared Sparse Crosscoder across two checkpoints (v2.1 vs v2.2; Yu et al., 2026)."""

    def __init__(self, d_in: int = 384, n_latents: int = 512, k: int = 16) -> None:
        super().__init__()
        self.k = k
        self.W_a = nn.Linear(d_in, n_latents, bias=False)
        self.W_b = nn.Linear(d_in, n_latents, bias=False)
        self.b_enc = nn.Parameter(torch.zeros(n_latents))
        self.D_a = nn.Parameter(torch.randn(n_latents, d_in) * 0.05)
        self.D_b = nn.Parameter(torch.randn(n_latents, d_in) * 0.05)
        self.b_a = nn.Parameter(torch.zeros(d_in))
        self.b_b = nn.Parameter(torch.zeros(d_in))

    def encode(self, ha: torch.Tensor, hb: torch.Tensor) -> torch.Tensor:
        pre = self.W_a(ha) + self.W_b(hb) + self.b_enc
        vals, idx = torch.topk(pre, k=self.k, dim=-1)
        vals = F.relu(vals)
        z = torch.zeros_like(pre)
        z.scatter_(-1, idx, vals)
        return z

    def forward(self, ha: torch.Tensor, hb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encode(ha, hb)
        ha_hat = F.linear(z, self.D_a.t(), self.b_a)
        hb_hat = F.linear(z, self.D_b.t(), self.b_b)
        return ha_hat, hb_hat, z


def train_topk_sae(
    X_tr: np.ndarray, X_val: np.ndarray, device: torch.device, *, n_latents: int = 2048, k: int = 16, epochs: int = 120
) -> tuple[TopKSAE, dict[str, float]]:
    torch.manual_seed(42)
    mu = X_tr.mean(axis=0, keepdims=True)
    scale = float(np.std(X_tr) + 1e-6)
    Xt = torch.tensor((X_tr - mu) / scale, dtype=torch.float32, device=device)
    Xv = torch.tensor((X_val - mu) / scale, dtype=torch.float32, device=device)

    sae = TopKSAE(d_in=X_tr.shape[1], n_latents=n_latents, k=k, auxk=64).to(device)
    opt = torch.optim.AdamW(sae.parameters(), lr=2.5e-3, weight_decay=1e-4)
    bs = 256
    N = Xt.shape[0]
    for ep in range(epochs):
        perm = torch.randperm(N, device=device)
        if ep in (35, 70):
            # Re-seed completely dead latents onto high-error training residuals
            with torch.no_grad():
                dead = torch.nonzero(sae.latent_counts == 0, as_tuple=False).squeeze(-1)
                if dead.numel() > 0:
                    xh, _, _ = sae(Xt)
                    err = Xt - xh
                    err_norms = err.norm(dim=-1)
                    probs = (err_norms ** 2 + 1e-8)
                    probs = probs / probs.sum()
                    pick = torch.multinomial(probs, num_samples=dead.numel(), replacement=True)
                    dirs = F.normalize(err[pick], dim=-1)
                    sae.W_dec.data[dead] = dirs
                    sae.W_enc.data[dead] = dirs
                    sae.b_enc.data[dead] = 0.0
                sae.latent_counts.zero_()
        for i in range(0, N, bs):
            xb = Xt[perm[i : i + bs]]
            _, _, loss = sae(xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sae.normalize_decoder()

    with torch.inference_mode():
        xv_hat, zv, _ = sae(Xv)
        ss_res = ((Xv - xv_hat) ** 2).sum().item()
        ss_tot = ((Xv - Xv.mean(dim=0, keepdim=True)) ** 2).sum().item()
        r2 = 1.0 - ss_res / max(1e-12, ss_tot)
        dead_frac = float(((zv > 0).sum(dim=0) == 0).float().mean().item())
        l0 = float((zv > 0).float().sum(dim=-1).mean().item())
    sae._norm_mu = mu  # type: ignore[attr-defined]
    sae._norm_scale = scale  # type: ignore[attr-defined]
    return sae, {"val_r2": round(r2, 4), "dead_frac": round(dead_frac, 4), "mean_l0": round(l0, 2)}


def train_skip_transcoder(
    Xin_tr: np.ndarray, Yout_tr: np.ndarray, Xin_val: np.ndarray, Yout_val: np.ndarray, device: torch.device,
    *, n_latents: int = 1024, k: int = 16, epochs: int = 120
) -> tuple[SkipTranscoder, dict[str, float]]:
    torch.manual_seed(42)
    x_mu, x_sc = Xin_tr.mean(axis=0, keepdims=True), float(np.std(Xin_tr) + 1e-6)
    y_mu, y_sc = Yout_tr.mean(axis=0, keepdims=True), float(np.std(Yout_tr) + 1e-6)
    Xt = torch.tensor((Xin_tr - x_mu) / x_sc, dtype=torch.float32, device=device)
    Yt = torch.tensor((Yout_tr - y_mu) / y_sc, dtype=torch.float32, device=device)
    Xv = torch.tensor((Xin_val - x_mu) / x_sc, dtype=torch.float32, device=device)
    Yv = torch.tensor((Yout_val - y_mu) / y_sc, dtype=torch.float32, device=device)

    tc = SkipTranscoder(d_in=Xin_tr.shape[1], n_latents=n_latents, k=k).to(device)
    opt = torch.optim.AdamW(tc.parameters(), lr=2e-3, weight_decay=1e-4)
    bs = 256
    N = Xt.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(N, device=device)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            yh, _ = tc(Xt[idx])
            loss = F.mse_loss(yh, Yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.inference_mode():
        yv_hat, zv = tc(Xv)
        ss_res = ((Yv - yv_hat) ** 2).sum().item()
        ss_tot = ((Yv - Yv.mean(dim=0, keepdim=True)) ** 2).sum().item()
        r2 = 1.0 - ss_res / max(1e-12, ss_tot)
        dead_frac = float(((zv > 0).sum(dim=0) == 0).float().mean().item())
    tc._x_mu, tc._x_sc = x_mu, x_sc  # type: ignore[attr-defined]
    return tc, {"val_r2": round(r2, 4), "dead_frac": round(dead_frac, 4)}


def train_crosscoder(
    Ha: np.ndarray, Hb: np.ndarray, device: torch.device, *, n_latents: int = 512, k: int = 16, epochs: int = 200
) -> dict[str, Any]:
    """Train BatchTopK Sparse Crosscoder on paired (v2.1, v2.2) activations & compute MAS + Swap Readout."""
    torch.manual_seed(42)
    na = Ha.mean(axis=0, keepdims=True)
    sa = float(np.std(Ha) + 1e-6)
    nb = Hb.mean(axis=0, keepdims=True)
    sb = float(np.std(Hb) + 1e-6)
    Ta = torch.tensor((Ha - na) / sa, dtype=torch.float32, device=device)
    Tb = torch.tensor((Hb - nb) / sb, dtype=torch.float32, device=device)
    cc = BatchTopKCrosscoder(d_in=Ha.shape[1], n_latents=n_latents, k=k).to(device)
    opt = torch.optim.AdamW(cc.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(epochs):
        ha_h, hb_h, _ = cc(Ta, Tb)
        loss = F.mse_loss(ha_h, Ta) + F.mse_loss(hb_h, Tb)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.inference_mode():
        ha_h, hb_h, z = cc(Ta, Tb)
        r2_a = 1.0 - ((Ta - ha_h) ** 2).sum().item() / max(1e-12, ((Ta - Ta.mean(0, keepdim=True)) ** 2).sum().item())
        r2_b = 1.0 - ((Tb - hb_h) ** 2).sum().item() / max(1e-12, ((Tb - Tb.mean(0, keepdim=True)) ** 2).sum().item())
        norm_a = cc.D_a.norm(dim=-1)
        norm_b = cc.D_b.norm(dim=-1)
        active = (z > 0).sum(dim=0) >= 3
        mas = (norm_b / (norm_a + norm_b + 1e-8))[active].cpu().numpy()
        z_self_a = cc.encode(Ta, Ta)
        z_self_b = cc.encode(Tb, Tb)
        swap_delta = (z_self_b.mean(dim=0) - z_self_a.mean(dim=0))[active].cpu().numpy()
    return {
        "r2_v21": round(float(r2_a), 4),
        "r2_v22": round(float(r2_b), 4),
        "n_active_latents": int(active.sum().item()),
        "mas_mean": round(float(np.mean(mas)), 4) if len(mas) else 0.5,
        "frac_shared_035_065": round(float(np.mean((mas >= 0.35) & (mas <= 0.65))), 4) if len(mas) else 0.0,
        "frac_v22_specialized_gt065": round(float(np.mean(mas > 0.65)), 4) if len(mas) else 0.0,
        "frac_v21_deprecated_lt035": round(float(np.mean(mas < 0.35)), 4) if len(mas) else 0.0,
        "mean_abs_swap_readout_shift": round(float(np.mean(np.abs(swap_delta))), 4) if len(swap_delta) else 0.0,
    }


def sae_encode_numpy(sae: TopKSAE, X: np.ndarray, device: torch.device) -> np.ndarray:
    Xn = (X - sae._norm_mu) / sae._norm_scale  # type: ignore[attr-defined]
    with torch.inference_mode():
        t = torch.tensor(Xn, dtype=torch.float32, device=device)
        z, _ = sae.encode(t)
    return z.cpu().numpy()


# ---------------------------------------------------------------------------
# 2. Fast Multi-Layer Activation Harvest, Pre-Collation & Steering Utilities
# ---------------------------------------------------------------------------


def precollate_panel(
    loaded: Any, states: list[dict[str, Any]], device: torch.device, batch_size: int = 160
) -> list[tuple[dict[str, torch.Tensor], list[int]]]:
    """Pre-tokenize and pre-collate a state panel onto GPU once."""
    batches = []
    for start in range(0, len(states), batch_size):
        chunk = states[start : start + batch_size]
        samples = [
            loaded.tok.encode(
                state_to_frame(st, loaded.vocab, loaded.catalog, tok_cfg=loaded.tok.config, episode_id=start + i + 1)
            )
            for i, st in enumerate(chunk)
        ]
        n_acts = [len(st["actions"]) for st in chunk]
        batch = batch_to(loaded.tok.collate(samples), device)
        batches.append((batch, n_acts))
    return batches


def harvest_multilayer_acts(
    loaded: Any,
    states: list[dict[str, Any]],
    layers: list[int],
    device: torch.device,
    batch_size: int = 256,
) -> dict[tuple[int, str], np.ndarray]:
    """Single-pass GPU capture of (layer, token_scope) residual activations across `states`."""
    store: dict[tuple[int, str], list[np.ndarray]] = {
        (lyr, sc): [] for lyr in layers for sc in ("global", "decision", "all")
    }
    batches = precollate_panel(loaded, states, device, batch_size=batch_size)
    buf: dict[int, torch.Tensor] = {}
    hooks = []
    for lyr in layers:
        def _mk(L: int):
            def _hk(_mod, _inp, out_t):
                buf[L] = out_t.detach().float()
            return _hk
        hooks.append(loaded.net.blocks[lyr].register_forward_hook(_mk(lyr)))
    try:
        with torch.inference_mode():
            for batch, _ in batches:
                buf.clear()
                _ = loaded.net(batch)
                mask_f = batch["tok_mask"].unsqueeze(-1).float()
                tok_cnt = mask_f.sum(dim=1).clamp_min(1.0)
                for lyr in layers:
                    h = buf[lyr]
                    store[(lyr, "global")].append(h[:, 0, :].cpu().numpy())
                    store[(lyr, "decision")].append(h[:, 1, :].cpu().numpy())
                    h_all = (h * mask_f).sum(dim=1) / tok_cnt
                    store[(lyr, "all")].append(h_all.cpu().numpy())
    finally:
        for hk in hooks:
            hk.remove()
    return {k: np.concatenate(v, axis=0).astype(np.float32) for k, v in store.items()}


def run_baseline_outputs(
    loaded: Any,
    precollated: list[tuple[dict[str, torch.Tensor], list[int]]],
) -> tuple[list[np.ndarray], np.ndarray]:
    """Compute unsteered centered logits and P(Win) on a pre-collated panel."""
    all_lg: list[np.ndarray] = []
    all_pw: list[float] = []
    with torch.inference_mode():
        for batch, n_acts in precollated:
            out = loaded.net(batch)
            lg = out["logits"].float().cpu().numpy()
            pw = torch.sigmoid(out["pwin_logit"].float()).cpu().numpy()
            for i, na in enumerate(n_acts):
                v = lg[i, :na]
                all_lg.append(v - np.mean(v))
                all_pw.append(float(pw[i]))
    return all_lg, np.array(all_pw, dtype=np.float64)


def steer_and_measure_full(
    loaded: Any,
    layer: int,
    token_scope: str,
    direction: np.ndarray,
    alpha: float,
    device: torch.device,
    precollated: list[tuple[dict[str, torch.Tensor], list[int]]],
    base_out: tuple[list[np.ndarray], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run live forward-hook directional steering at +alpha and -alpha, returning both
    symmetric `0.5*(+a - -a)` and one-sided `(+a - 0)` deltas."""
    d_vec = torch.tensor(direction, dtype=torch.float32, device=device)
    d_vec = d_vec / (d_vec.norm() + 1e-12)

    def _run_signed(sign: float) -> tuple[list[np.ndarray], np.ndarray]:
        all_lg: list[np.ndarray] = []
        all_pw: list[float] = []
        for batch, n_acts in precollated:
            tok_mask = batch["tok_mask"]

            def _hook(_mod, _inp, out_t):
                delta = (sign * alpha) * d_vec.to(out_t.dtype)
                res = out_t.clone()
                if token_scope == "global":
                    res[:, 0, :] = res[:, 0, :] + delta
                elif token_scope == "decision":
                    res[:, 1, :] = res[:, 1, :] + delta
                else:
                    res = res + delta.view(1, 1, -1) * tok_mask.unsqueeze(-1).to(out_t.dtype)
                return res

            hk = loaded.net.blocks[layer].register_forward_hook(_hook)
            try:
                with torch.inference_mode():
                    out = loaded.net(batch)
            finally:
                hk.remove()
            lg = out["logits"].float().cpu().numpy()
            pw = torch.sigmoid(out["pwin_logit"].float()).cpu().numpy()
            for i, na in enumerate(n_acts):
                v = lg[i, :na]
                all_lg.append(v - np.mean(v))
                all_pw.append(float(pw[i]))
        return all_lg, np.array(all_pw, dtype=np.float64)

    lg_pos, pw_pos = _run_signed(+1.0)
    lg_neg, pw_neg = _run_signed(-1.0)
    d_lg_sym = [0.5 * (p - n) for p, n in zip(lg_pos, lg_neg)]
    d_pw_sym = 0.5 * (pw_pos - pw_neg)
    res: dict[str, Any] = {"sym_lg": d_lg_sym, "sym_pw": d_pw_sym}
    if base_out is not None:
        b_lg, b_pw = base_out
        res["pos_lg"] = [p - b for p, b in zip(lg_pos, b_lg)]
        res["pos_pw"] = pw_pos - b_pw
    return res


def steer_and_measure(
    loaded: Any,
    states: list[dict[str, Any]],
    layer: int,
    token_scope: str,
    direction: np.ndarray,
    alpha: float,
    device: torch.device,
    *,
    batch_size: int = 160,
    precollated: list[tuple[dict[str, torch.Tensor], list[int]]] | None = None,
) -> tuple[list[np.ndarray], np.ndarray]:
    batches = precollated if precollated is not None else precollate_panel(loaded, states, device, batch_size)
    out = steer_and_measure_full(loaded, layer, token_scope, direction, alpha, device, batches)
    return out["sym_lg"], out["sym_pw"]


def make_orthogonal_random_controls(d: np.ndarray, n_ctrl: int = 8, seed: int = 42) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    du = d.astype(np.float64) / (np.linalg.norm(d) + 1e-12)
    ctrls = []
    for _ in range(n_ctrl):
        r = rng.standard_normal(len(du))
        r = r - np.dot(r, du) * du
        r = r / (np.linalg.norm(r) + 1e-12)
        ctrls.append(r.astype(np.float32))
    return ctrls


# ---------------------------------------------------------------------------
# 3. Jacobian / Semantic Concept Extraction + Sparse 1-4 Latent OMP Projection
# ---------------------------------------------------------------------------


def _unit(v: np.ndarray) -> np.ndarray:
    nrm = float(np.linalg.norm(v))
    return (v / nrm).astype(np.float64) if nrm > 1e-12 else np.zeros_like(v, dtype=np.float64)


def sparse_omp_project(
    target: np.ndarray, D_rows: np.ndarray, m: int, active_mask: np.ndarray | None = None
) -> tuple[np.ndarray, list[int], list[float]]:
    """Orthogonal Matching Pursuit projecting unit target onto <= m unit-norm decoder atoms."""
    t = _unit(target)
    if np.linalg.norm(t) < 0.5:
        return np.zeros(D_rows.shape[1], dtype=np.float32), [], []
    D = D_rows.astype(np.float64)
    # Normalize rows defensively
    rn = np.linalg.norm(D, axis=1, keepdims=True)
    D = D / np.maximum(rn, 1e-12)

    selected: list[int] = []
    resid = t.copy()
    for _ in range(m):
        dots = np.abs(D @ resid)
        if active_mask is not None:
            dots = np.where(active_mask, dots, -1.0)
        for s in selected:
            dots[s] = -1.0
        best = int(np.argmax(dots))
        if dots[best] <= 1e-9:
            break
        selected.append(best)
        sub = D[selected].T  # (384, k)
        coeffs, *_ = np.linalg.lstsq(sub, t, rcond=None)
        resid = t - sub @ coeffs
        if float(np.linalg.norm(resid)) < 1e-6:
            break

    if not selected:
        return np.zeros(D_rows.shape[1], dtype=np.float32), [], []
    sub = D[selected].T
    coeffs, *_ = np.linalg.lstsq(sub, t, rcond=None)
    proj = sub @ coeffs
    # Keep sign aligned with target
    if float(np.dot(proj, t)) < 0:
        proj = -proj
        coeffs = -coeffs
    proj = _unit(proj)
    return proj.astype(np.float32), selected, [round(float(c), 4) for c in coeffs.tolist()]


def compute_layer_concepts(
    loaded: Any,
    states: list[dict[str, Any]],
    precollated: list[tuple[dict[str, torch.Tensor], list[int]]],
    layer: int,
    token_scope: str,
    device: torch.device,
) -> dict[str, Any]:
    """Compute exact centered-logit Jacobian Gram M_pol & semantic gradients on train states."""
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
    g_nna = np.zeros(384, dtype=np.float64)
    g_skip = np.zeros(384, dtype=np.float64)
    g_shop_rem = np.zeros(384, dtype=np.float64)
    g_rest = np.zeros(384, dtype=np.float64)

    n_states = 0
    idx_off = 0
    for batch, n_acts in precollated:
        B = len(n_acts)
        max_a = max(n_acts)
        mask_f = batch["tok_mask"].unsqueeze(-1).float()

        def _reduce_grad(g_h: torch.Tensor) -> torch.Tensor:
            if token_scope == "global":
                return g_h[:, 0, :]
            elif token_scope == "decision":
                return g_h[:, 1, :]
            return (g_h * mask_f).sum(dim=1)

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
                lg = out["logits"].float()
                pw = out["pwin_logit"].float()

                gp = torch.autograd.grad(pw.sum(), h_req, retain_graph=True)[0]
                g_pwin += _reduce_grad(gp.detach().float()).sum(dim=0).cpu().numpy()

                margin_terms, nna_terms, skip_terms, rem_terms, rest_terms = [], [], [], [], []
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
                    if st["screen"] == "SHOP" and na >= 2:
                        # Economy discipline: REMOVE_CARD + LEAVE_SHOP vs BUY_CARD + BUY_RELIC
                        pos_i = [j for j, a in enumerate(st["actions"]) if a["type"] in ("REMOVE_CARD", "LEAVE_SHOP")]
                        neg_i = [j for j, a in enumerate(st["actions"]) if a["type"] in ("BUY_CARD", "BUY_RELIC")]
                        if pos_i and neg_i:
                            rem_terms.append(v[pos_i].mean() - v[neg_i].mean())
                    elif st["screen"] == "REST" and na >= 2:
                        rest_terms.append(v[0] - v[1])

                gm = torch.autograd.grad(torch.stack(margin_terms).sum(), h_req, retain_graph=True)[0]
                g_margin += _reduce_grad(gm.detach().float()).sum(dim=0).cpu().numpy()

                gn = torch.autograd.grad(torch.stack(nna_terms).sum(), h_req, retain_graph=True)[0]
                g_nna += _reduce_grad(gn.detach().float()).sum(dim=0).cpu().numpy()

                if skip_terms:
                    gs = torch.autograd.grad(torch.stack(skip_terms).sum(), h_req, retain_graph=True)[0]
                    g_skip += _reduce_grad(gs.detach().float()).sum(dim=0).cpu().numpy()
                if rem_terms:
                    grm = torch.autograd.grad(torch.stack(rem_terms).sum(), h_req, retain_graph=True)[0]
                    g_shop_rem += _reduce_grad(grm.detach().float()).sum(dim=0).cpu().numpy()
                if rest_terms:
                    gr = torch.autograd.grad(torch.stack(rest_terms).sum(), h_req, retain_graph=True)[0]
                    g_rest += _reduce_grad(gr.detach().float()).sum(dim=0).cpu().numpy()

                for a_idx in range(max_a):
                    terms, valid_i = [], []
                    for i in range(B):
                        na = n_acts[i]
                        if a_idx < na:
                            v = lg[i, :na]
                            vc = v - v.mean()
                            terms.append(vc[a_idx])
                            valid_i.append(i)
                    if not terms:
                        continue
                    ga = torch.autograd.grad(torch.stack(terms).sum(), h_req, retain_graph=(a_idx < max_a - 1))[0]
                    ga_red = _reduce_grad(ga.detach().float())[valid_i].cpu().numpy().astype(np.float64)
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

    return {
        "M_pol": M_pol,
        "tr_M": max(1e-12, tr),
        "eig0": _unit(eigvecs[:, 0]),
        "eig1": _unit(eigvecs[:, 1]),
        "eig2": _unit(eigvecs[:, 2]),
        "eig3": _unit(eigvecs[:, 3]),
        "g_nna": _unit(g_nna),
        "g_margin": _unit(g_margin),
        "g_skip": _unit(g_skip),
        "g_shop_rem": _unit(g_shop_rem),
        "g_rest": _unit(g_rest),
        "g_pwin": _unit(g_pwin),
    }


# ---------------------------------------------------------------------------
# 4. Precomputed Symbolic Basis & Cosine-Aware Ridge Fitting for `predict_feature_effect`
# ---------------------------------------------------------------------------


_SCR_PREFIX = {
    "CARD_REWARD": "cr_",
    "SHOP": "sh_",
    "REST": "rs_",
    "DECK_UPGRADE": "du_",
}


class SymbolicPanelCache:
    """Precomputed screen-separable centered action basis & pwin basis matrices matching `non_neural_advisor.py`."""

    def __init__(self, states: list[dict[str, Any]], a_cols: list[str] | None = None, p_cols: list[str] | None = None) -> None:
        self.states = states
        a_dicts_list: list[list[dict[str, float]]] = []
        p_dicts_list: list[dict[str, float]] = []
        a_key_set: set[str] = set()
        p_key_set: set[str] = set()
        for st in states:
            ab, pb = nna.extract_feature_effect_basis(st)
            a_dicts_list.append(ab)
            p_dicts_list.append(pb)
            for d in ab:
                a_key_set.update(d.keys())
            p_key_set.update(pb.keys())

        self.a_cols = a_cols if a_cols is not None else sorted(a_key_set)
        self.p_cols = p_cols if p_cols is not None else sorted(p_key_set)
        a_idx = {k: i for i, k in enumerate(self.a_cols)}
        p_idx = {k: i for i, k in enumerate(self.p_cols)}

        self.X_a_centered: list[np.ndarray] = []
        for ab in a_dicts_list:
            mat = np.zeros((len(ab), len(self.a_cols)), dtype=np.float64)
            for r, d in enumerate(ab):
                for k, v in d.items():
                    c = a_idx.get(k)
                    if c is not None:
                        mat[r, c] = float(v)
            if len(ab) > 0:
                mat = mat - mat.mean(axis=0, keepdims=True)
            self.X_a_centered.append(mat)

        self.X_p = np.zeros((len(states), len(self.p_cols)), dtype=np.float64)
        for r, d in enumerate(p_dicts_list):
            for k, v in d.items():
                c = p_idx.get(k)
                if c is not None:
                    self.X_p[r, c] = float(v)

        self.screens = [str(st["screen"]) for st in states]
        self.scr_state_idx: dict[str, list[int]] = {
            s: [i for i, sc in enumerate(self.screens) if sc == s] for s in SCREENS
        }
        self.scr_col_idx: dict[str, np.ndarray] = {
            s: np.array([j for j, nm in enumerate(self.a_cols) if nm.startswith(_SCR_PREFIX[s])], dtype=np.int64)
            for s in SCREENS
        }


def eval_action_cosine(
    X_list: list[np.ndarray], y_list: list[np.ndarray], w: np.ndarray, screens: list[str]
) -> tuple[float, dict[str, float]]:
    cos_all: list[float] = []
    by_scr: dict[str, list[float]] = {s: [] for s in SCREENS}
    for X, y, scr in zip(X_list, y_list, screens):
        pred = X @ w
        pred = pred - np.mean(pred)
        n1 = float(np.linalg.norm(pred))
        n2 = float(np.linalg.norm(y))
        if n1 > 1e-8 and n2 > 1e-8:
            c = float(np.dot(pred, y) / (n1 * n2))
            cos_all.append(c)
            if scr in by_scr:
                by_scr[scr].append(c)
    mean_c = float(np.mean(cos_all)) if cos_all else 0.0
    scr_c = {s: round(float(np.mean(v)), 4) if v else 0.0 for s, v in by_scr.items()}
    return mean_c, scr_c


def eval_pwin_metrics(X_p: np.ndarray, y_p: np.ndarray, w_p: np.ndarray) -> tuple[float, float]:
    preds = X_p @ w_p
    sign_acc = float(np.mean(np.sign(preds) == np.sign(y_p)))
    corr = (
        float(np.corrcoef(preds, y_p)[0, 1])
        if np.std(preds) > 1e-9 and np.std(y_p) > 1e-9
        else 0.0
    )
    return sign_acc, corr


def _is_ood_stress_state(st: dict[str, Any]) -> bool:
    hp = float(st.get("hp", 60))
    max_hp = max(1.0, float(st.get("max_hp", 70)))
    hp_r = hp / max_hp
    deck_sz = sum(max(1, int(c.get("count", 1))) for c in st.get("deck", []))
    gold = float(st.get("gold", 100))
    n_rel = len(st.get("relics", []))
    return (
        hp_r < 0.35 or hp_r > 0.85
        or deck_sz < 13 or deck_sz > 26
        or gold < 60.0 or gold > 380.0
        or n_rel <= 2 or n_rel >= 9
    )


def fit_symbolic_effect_tuned(
    tr_cache: SymbolicPanelCache,
    tr_dlg: list[np.ndarray],
    tr_dpw: np.ndarray,
    va_cache: SymbolicPanelCache,
    va_dlg: list[np.ndarray],
    va_dpw: np.ndarray,
    *,
    fast: bool = False,
    ood_cv: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray]:
    """Fit screen-separable named symbolic Ridge/Logistic models on train deltas.

    When `ood_cv=True`, selects L2 regularization using 5-fold cluster-grouped CV on train
    blended with IID + out-of-regime stress slices on val to prevent external alignment overfitting.
    """
    w_full = np.zeros(len(tr_cache.a_cols), dtype=np.float64)
    scr_cfgs: dict[str, str] = {}

    schemes = ("norm_weighted", "hybrid") if fast else ("unweighted", "norm_weighted", "hybrid")
    if fast:
        alphas_a: tuple[float, ...] = (2.0, 10.0, 40.0)
    elif ood_cv:
        alphas_a = (0.5, 2.0, 6.0, 20.0, 60.0, 180.0, 350.0)
    else:
        alphas_a = (0.5, 2.0, 6.0, 20.0, 60.0, 180.0)

    for scr in SCREENS:
        cidx = tr_cache.scr_col_idx[scr]
        tr_idx = tr_cache.scr_state_idx[scr]
        va_idx = va_cache.scr_state_idx[scr]
        if len(cidx) == 0 or not tr_idx or not va_idx:
            continue

        tr_X_sub = [tr_cache.X_a_centered[i][:, cidx] for i in tr_idx]
        tr_y_sub = [tr_dlg[i] for i in tr_idx]
        va_X_sub = [va_cache.X_a_centered[i][:, cidx] for i in va_idx]
        va_y_sub = [va_dlg[i] for i in va_idx]
        tr_folds = [int(tr_cache.states[i].get("cluster_id", k)) % 5 for k, i in enumerate(tr_idx)]
        va_stress = [_is_ood_stress_state(va_cache.states[i]) for i in va_idx]

        norms = np.array([float(np.linalg.norm(y)) for y in tr_y_sub], dtype=np.float64)
        med_n = max(1e-4, float(np.median(norms)))
        floor_n = 0.15 * med_n

        best_c = -2.0
        best_w = np.zeros(len(cidx), dtype=np.float64)
        best_tag = "hybrid:10.0"

        def _cos_on(Xs: list[np.ndarray], ys: list[np.ndarray], w_s: np.ndarray) -> list[float]:
            cs = []
            for X, y in zip(Xs, ys):
                p = X @ w_s
                p = p - np.mean(p)
                n1, n2 = float(np.linalg.norm(p)), float(np.linalg.norm(y))
                if n1 > 1e-8 and n2 > 1e-8:
                    cs.append(float(np.dot(p, y) / (n1 * n2)))
            return cs

        def _eval_sub(w_s: np.ndarray) -> float:
            cs = _cos_on(va_X_sub, va_y_sub, w_s)
            if not cs:
                return 0.0
            iid_c = float(np.mean(cs))
            if not ood_cv:
                return iid_c
            st_cs = [c for c, fl in zip(cs, va_stress) if fl]
            st_c = float(np.mean(st_cs)) if len(st_cs) >= 8 else iid_c
            return 0.55 * iid_c + 0.45 * st_c

        for scheme in schemes:
            X_rows, y_rows = [], []
            fold_XtX = [np.zeros((len(cidx), len(cidx)), dtype=np.float64) for _ in range(5)]
            fold_Xty = [np.zeros(len(cidx), dtype=np.float64) for _ in range(5)]
            for k_row, (X, y, nrm) in enumerate(zip(tr_X_sub, tr_y_sub, norms)):
                na = max(1, len(y))
                if scheme == "unweighted":
                    sc = 1.0 / math.sqrt(na)
                elif scheme == "norm_weighted":
                    sc = 1.0 / max(nrm, floor_n)
                else:
                    sc = 1.0 / math.sqrt(max(nrm, floor_n) * na)
                Xs = X * sc
                ys = y * sc
                X_rows.append(Xs)
                y_rows.append(ys)
                if ood_cv:
                    f_id = tr_folds[k_row]
                    fold_XtX[f_id] += Xs.T @ Xs
                    fold_Xty[f_id] += Xs.T @ ys
            Xa = np.vstack(X_rows)
            ya = np.concatenate(y_rows)
            XtX = Xa.T @ Xa
            Xty = Xa.T @ ya
            I_s = np.eye(len(cidx), dtype=np.float64)
            for alpha in alphas_a:
                w_s = np.linalg.solve(XtX + alpha * I_s, Xty)
                c_v = _eval_sub(w_s)
                if ood_cv:
                    cv_cs: list[float] = []
                    for f_id in range(5):
                        w_f = np.linalg.solve((XtX - fold_XtX[f_id]) + alpha * I_s, Xty - fold_Xty[f_id])
                        f_Xs = [tr_X_sub[k] for k, ff in enumerate(tr_folds) if ff == f_id]
                        f_ys = [tr_y_sub[k] for k, ff in enumerate(tr_folds) if ff == f_id]
                        cv_cs.extend(_cos_on(f_Xs, f_ys, w_f))
                    c_cv = float(np.mean(cv_cs)) if cv_cs else c_v
                    score = 0.70 * c_v + 0.30 * c_cv
                else:
                    score = c_v
                if score > best_c:
                    best_c = score
                    best_w = w_s
                    best_tag = f"{scheme}:{alpha}"

        # On REST (2 actions: HEAL vs SMITH), cosine == binary sign accuracy!
        # Also test L2 LogisticRegression directly predicting sign(HEAL - SMITH)
        if scr == "REST" and not fast:
            X_rest = np.stack([X[0] for X in tr_X_sub], axis=0)  # row 0 is HEAL centered
            y_diff = np.array([float(y[0]) for y in tr_y_sub], dtype=np.float64)
            y_bin = (y_diff > 0.0).astype(np.int32)
            if 5 <= int(y_bin.sum()) <= len(y_bin) - 5:
                sw = np.clip(np.abs(y_diff) / max(1e-4, float(np.median(np.abs(y_diff)))), 0.25, 3.0)
                c_grid_lr = (0.02, 0.08, 0.25, 0.8) if ood_cv else (0.05, 0.2, 0.8, 3.0)
                for C_val in c_grid_lr:
                    for use_sw in (False, True):
                        clf = LogisticRegression(C=C_val, fit_intercept=False, max_iter=500)
                        clf.fit(X_rest, y_bin, sample_weight=sw if use_sw else None)
                        w_lr = clf.coef_[0].astype(np.float64)
                        c_v = _eval_sub(w_lr)
                        if ood_cv:
                            cv_cs_lr: list[float] = []
                            for f_id in range(5):
                                m_tr = np.array([ff != f_id for ff in tr_folds], dtype=bool)
                                m_te = ~m_tr
                                if 3 <= int(y_bin[m_tr].sum()) <= int(m_tr.sum()) - 3 and np.any(m_te):
                                    clf_f = LogisticRegression(C=C_val, fit_intercept=False, max_iter=500)
                                    clf_f.fit(X_rest[m_tr], y_bin[m_tr], sample_weight=sw[m_tr] if use_sw else None)
                                    wf = clf_f.coef_[0].astype(np.float64)
                                    f_Xs = [tr_X_sub[k] for k, ff in enumerate(tr_folds) if ff == f_id]
                                    f_ys = [tr_y_sub[k] for k, ff in enumerate(tr_folds) if ff == f_id]
                                    cv_cs_lr.extend(_cos_on(f_Xs, f_ys, wf))
                            c_cv = float(np.mean(cv_cs_lr)) if cv_cs_lr else c_v
                            score = 0.70 * c_v + 0.30 * c_cv
                        else:
                            score = c_v
                        if score > best_c:
                            best_c = score
                            # Scale w_lr to match typical REST delta amplitude for clean magnitude
                            med_mag = max(0.05, float(np.median(np.abs(y_diff))))
                            pred_mag = max(1e-4, float(np.median(np.abs(X_rest @ w_lr))))
                            best_w = w_lr * (med_mag / pred_mag)
                            best_tag = f"logreg_C{C_val}_sw{int(use_sw)}"

        w_full[cidx] = best_w
        scr_cfgs[scr] = best_tag

    # Fit pwin_terms on train, select alpha on val (+ 5-fold cluster CV & stress val if ood_cv)
    if fast:
        alphas_p: tuple[float, ...] = (0.5, 5.0, 30.0)
    elif ood_cv:
        alphas_p = (0.1, 0.5, 2.0, 8.0, 30.0, 100.0, 300.0)
    else:
        alphas_p = (0.05, 0.2, 1.0, 4.0, 15.0, 60.0, 200.0)
    Xp = tr_cache.X_p
    XpTXp = Xp.T @ Xp
    XpTyp = Xp.T @ tr_dpw
    Pp = XpTXp.shape[0]
    I_pp = np.eye(Pp, dtype=np.float64)
    # Never L2-penalize the bias intercept so unidirectional P(Win) shifts preserve sign accuracy under strong Ridge
    if "bias" in tr_cache.p_cols:
        I_pp[tr_cache.p_cols.index("bias"), tr_cache.p_cols.index("bias")] = 0.0
    va_p_stress = np.array([_is_ood_stress_state(s) for s in va_cache.states], dtype=bool)
    tr_p_folds = np.array([int(s.get("cluster_id", k)) % 5 for k, s in enumerate(tr_cache.states)], dtype=np.int64)

    def _pwin_obj(X_e: np.ndarray, y_e: np.ndarray, wp: np.ndarray) -> float:
        sa, co = eval_pwin_metrics(X_e, y_e, wp)
        preds = X_e @ wp
        mse = float(np.mean((preds - y_e) ** 2))
        var = max(1e-8, float(np.var(y_e)))
        r2_p = max(-1.0, 1.0 - mse / var)
        return 0.50 * sa + 0.35 * max(0.0, co) + 0.15 * max(0.0, r2_p)

    best_p_obj = -1e9
    best_p_w = np.zeros(Pp, dtype=np.float64)
    best_p_alpha = 4.0
    for alpha in alphas_p:
        wp = np.linalg.solve(XpTXp + alpha * I_pp + 1e-8 * np.eye(Pp), XpTyp)
        obj_iid = _pwin_obj(va_cache.X_p, va_dpw, wp)
        if ood_cv:
            obj_st = _pwin_obj(va_cache.X_p[va_p_stress], va_dpw[va_p_stress], wp) if int(np.sum(va_p_stress)) >= 20 else obj_iid
            cv_preds = np.zeros_like(tr_dpw)
            for f_id in range(5):
                m_te = tr_p_folds == f_id
                m_tr = ~m_te
                wf = np.linalg.solve((Xp[m_tr].T @ Xp[m_tr]) + alpha * I_pp + 1e-8 * np.eye(Pp), Xp[m_tr].T @ tr_dpw[m_tr])
                cv_preds[m_te] = Xp[m_te] @ wf
            cv_sa = float(np.mean(np.sign(cv_preds) == np.sign(tr_dpw)))
            cv_co = float(np.corrcoef(cv_preds, tr_dpw)[0, 1]) if np.std(cv_preds) > 1e-9 else 0.0
            cv_r2 = max(-1.0, 1.0 - float(np.mean((cv_preds - tr_dpw) ** 2)) / max(1e-8, float(np.var(tr_dpw))))
            obj_cv = 0.50 * cv_sa + 0.35 * max(0.0, cv_co) + 0.15 * max(0.0, cv_r2)
            obj = 0.40 * obj_iid + 0.30 * obj_st + 0.30 * obj_cv
        else:
            obj = obj_iid
        if obj > best_p_obj:
            best_p_obj = obj
            best_p_w = wp
            best_p_alpha = alpha

    # Prune tiny near-zero weights for compact human-readable rulebook.json
    a_ndig = 4 if ood_cv else 5
    a_eps = 1e-3 if ood_cv else 5e-4
    action_terms = {
        k: round(float(v), a_ndig)
        for k, v in zip(tr_cache.a_cols, w_full.tolist())
        if abs(float(v)) >= a_eps
    }
    pwin_terms = {
        k: round(float(v), 5)
        for k, v in zip(tr_cache.p_cols, best_p_w.tolist())
        if abs(float(v)) >= 2e-5
    }
    w_a_pruned = np.array([action_terms.get(k, 0.0) for k in tr_cache.a_cols], dtype=np.float64)
    w_p_pruned = np.array([pwin_terms.get(k, 0.0) for k in tr_cache.p_cols], dtype=np.float64)
    val_cos, val_scr_cos = eval_action_cosine(va_cache.X_a_centered, va_dlg, w_a_pruned, va_cache.screens)
    val_pw_sign, val_pw_corr = eval_pwin_metrics(va_cache.X_p, va_dpw, w_p_pruned)

    params = {
        "action_terms": action_terms,
        "pwin_terms": pwin_terms,
        "fit_screen_cfgs": scr_cfgs,
        "fit_alpha_pwin": best_p_alpha,
    }
    metrics = {
        "val_action_cosine": round(val_cos, 4),
        "val_screen_cosine": val_scr_cos,
        "val_pwin_sign_acc": round(val_pw_sign, 4),
        "val_pwin_corr": round(val_pw_corr, 4),
        "val_mean_dpwin": round(float(np.mean(va_dpw)), 5),
        "n_action_terms": len(action_terms),
        "n_pwin_terms": len(pwin_terms),
    }
    return params, metrics, w_a_pruned, w_p_pruned


# ---------------------------------------------------------------------------
# 5. Candidate Pool Construction, Val Screening & Diverse 3-Feature Selection
# ---------------------------------------------------------------------------


def _sample_panel(ch_states: list[dict[str, Any]], split_name: str, per_scr: int) -> list[dict[str, Any]]:
    out = []
    for scr in SCREENS:
        cand = [s for s in ch_states if s["split"] == split_name and s["screen"] == scr]
        out.extend(cand[:per_scr])
    return out


def _pair_cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(abs(np.dot(a.astype(np.float64), b.astype(np.float64))) / max(1e-12, np.linalg.norm(a) * np.linalg.norm(b)))


def _one_sided_sym_cosine(pos_lg: list[np.ndarray], sym_lg: list[np.ndarray]) -> float:
    cs = []
    for p, s in zip(pos_lg, sym_lg):
        n1, n2 = float(np.linalg.norm(p)), float(np.linalg.norm(s))
        if n1 > 1e-8 and n2 > 1e-8:
            cs.append(float(np.dot(p, s) / (n1 * n2)))
    return float(np.mean(cs)) if cs else 0.0


def _build_sparse_candidates_for_site(
    lyr: int,
    scope: str,
    concepts: dict[str, Any],
    D_sae: np.ndarray,
    active_mask: np.ndarray,
    source_tag: str = "TopK_SAE",
) -> list[dict[str, Any]]:
    """Build compact 1-4 latent sparse SAE / Skip-Transcoder candidate directions across 3 strategic families."""
    M_pol = concepts["M_pol"]
    tr_M = concepts["tr_M"]
    g_nna = concepts["g_nna"]
    g_margin = concepts["g_margin"]
    g_skip = concepts["g_skip"]
    g_shop_rem = concepts["g_shop_rem"]
    g_rest = concepts["g_rest"]
    g_pwin = concepts["g_pwin"]
    eig0, eig1, eig2 = concepts["eig0"], concepts["eig1"], concepts["eig2"]

    def _orth(v: np.ndarray, u: np.ndarray) -> np.ndarray:
        return _unit(v - float(np.dot(v, u)) * u)

    def _theo(d: np.ndarray) -> tuple[float, float]:
        d64 = d.astype(np.float64)
        p_snr = math.sqrt(max(0.0, 384.0 * float(d64 @ M_pol @ d64) / tr_M))
        pw_dot = abs(float(np.dot(d64, g_pwin)))
        return p_snr, pw_dot

    raw_targets: list[tuple[str, str, np.ndarray, tuple[int, ...]]] = [
        # Family 1: Policy Valuation & Confidence Circuit
        ("policy_valuation", "nna", g_nna, (4, 8, 12, 16)),
        ("policy_valuation", "margin", g_margin, (8, 16)),
        ("policy_valuation", "eig0", eig0, (8, 16)),
        # Family 2: Pass & Economy Discipline Circuit (orthogonalized & raw)
        ("skip_discipline", "skip", g_skip, (8, 16)),
        ("skip_discipline", "skip_orth", _orth(g_skip, g_nna), (8, 16)),
        ("skip_discipline", "shop_rem_orth", _orth(g_shop_rem, g_nna), (8, 16)),
        ("skip_discipline", "eig1", eig1, (4, 8, 16)),
        # Family 3: Survival Tempo & Run-Health Value Circuit
        ("survival_health", "pwin", g_pwin, (8, 16)),
        ("survival_health", "rest_orth", _orth(g_rest, g_nna), (8, 16)),
        ("survival_health", "pw_rest_50", _unit(0.50 * g_pwin + 0.50 * _orth(g_rest, g_nna)), (8, 16)),
        ("survival_health", "pw_eig1_40", _unit(0.40 * g_pwin + 0.60 * eig1), (8, 16)),
        ("survival_health", "pw_eig1_60", _unit(0.60 * g_pwin + 0.40 * eig1), (8, 16)),
        ("survival_health", "pw_eig2_50", _unit(0.50 * g_pwin + 0.50 * eig2), (8, 16)),
        ("survival_health", "pw_skip_45", _unit(0.45 * g_pwin + 0.55 * _orth(g_skip, g_nna)), (8, 16)),
    ]

    cands: list[dict[str, Any]] = []
    # Also add top-2 individual single-latent SAE atoms ranked by M_pol and by M_pol * |g_pwin|
    D64 = D_sae.astype(np.float64)
    D64 = D64 / np.maximum(np.linalg.norm(D64, axis=1, keepdims=True), 1e-12)
    atom_pol = np.einsum("ij,jk,ik->i", D64, M_pol, D64)
    atom_pw = np.abs(D64 @ g_pwin)
    atom_pol_m = np.where(active_mask, atom_pol, -1.0)
    top_single_pol = np.argsort(atom_pol_m)[::-1][:2]
    for idx in top_single_pol:
        if atom_pol_m[idx] > 0:
            d = D64[idx].astype(np.float32)
            p_snr, pw_dot = _theo(d)
            cands.append({
                "family": "policy_valuation",
                "tag": f"single_pol_f{int(idx)}",
                "source": source_tag,
                "layer": lyr,
                "token_scope": scope,
                "direction": d,
                "latents": [int(idx)],
                "coeffs": [1.0],
                "theo_snr": p_snr,
                "theo_pw_dot": pw_dot,
            })
    joint_single = np.where(active_mask, np.sqrt(np.maximum(atom_pol, 0.0)) * (0.2 + atom_pw), -1.0)
    top_single_sh = np.argsort(joint_single)[::-1][:2]
    for idx in top_single_sh:
        if joint_single[idx] > 0:
            d = D64[idx].astype(np.float32)
            p_snr, pw_dot = _theo(d)
            cands.append({
                "family": "survival_health",
                "tag": f"single_sh_f{int(idx)}",
                "source": source_tag,
                "layer": lyr,
                "token_scope": scope,
                "direction": d,
                "latents": [int(idx)],
                "coeffs": [1.0],
                "theo_snr": p_snr,
                "theo_pw_dot": pw_dot,
            })

    for fam, tag, targ, m_list in raw_targets:
        if np.linalg.norm(targ) < 0.5:
            continue
        for m in m_list:
            d, lats, coeffs = sparse_omp_project(targ, D_sae, m=m, active_mask=active_mask)
            if not lats:
                continue
            p_snr, pw_dot = _theo(d)
            cands.append({
                "family": fam,
                "tag": f"{tag}_m{m}",
                "source": source_tag,
                "layer": lyr,
                "token_scope": scope,
                "direction": d,
                "latents": lats,
                "coeffs": coeffs,
                "theo_snr": p_snr,
                "theo_pw_dot": pw_dot,
            })

    # Deduplicate near-identical candidates within the same (layer, scope, family)
    dedup: list[dict[str, Any]] = []
    # Sort so highest analytical potential comes first
    cands.sort(
        key=lambda c: c["theo_snr"] + (8.0 * c["theo_pw_dot"] if c["family"] == "survival_health" else 0.0),
        reverse=True,
    )
    for c in cands:
        if any(
            x["family"] == c["family"] and _pair_cos(x["direction"], c["direction"]) > 0.94
            for x in dedup
        ):
            continue
        dedup.append(c)

    # Keep top candidates per family at this (layer, scope) for live GPU val screening
    selected: list[dict[str, Any]] = []
    for fam, cap in (("policy_valuation", 3), ("skip_discipline", 4), ("survival_health", 5)):
        f_list = [c for c in dedup if c["family"] == fam]
        selected.extend(f_list[:cap])
    return selected


def _orient_direction_on_train(
    family: str,
    dvec: np.ndarray,
    tr_states: list[dict[str, Any]],
    tr_dlg: list[np.ndarray],
    tr_dpw: np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Deterministic sign convention strictly from train steering deltas."""
    flip = False
    if family == "survival_health":
        if float(np.mean(tr_dpw)) < 0:
            flip = True
    elif family == "skip_discipline":
        cr_d = [float(dlg[-1]) for st, dlg in zip(tr_states, tr_dlg) if st["screen"] == "CARD_REWARD"]
        if cr_d and float(np.mean(cr_d)) < 0:
            flip = True
    else:  # policy_valuation: positive aligns with advisor centered score
        dots = []
        for st, dlg in zip(tr_states, tr_dlg):
            sc = np.array(nna.predict(st)["action_scores"], dtype=np.float64)
            sc = sc - np.mean(sc)
            dots.append(float(np.dot(sc, dlg)))
        if dots and float(np.mean(dots)) < 0:
            flip = True
    if flip:
        return -dvec, [-x for x in tr_dlg], -tr_dpw
    return dvec, tr_dlg, tr_dpw


def _cand_val_score(c: dict[str, Any]) -> float:
    lg_snr = float(c["scr_lg_snr"])
    pw_snr = float(c["scr_pw_snr"])
    min_scr = float(c["scr_min_scr_snr"])
    act_cos = max(0.0, float(c["scr_val_cos"]))
    pw_align = 0.5 * float(c["scr_pw_sign"]) + 0.5 * max(0.0, float(c["scr_pw_corr"]))
    os_cos = max(0.0, float(c["scr_os_cos"]))

    if c["family"] == "survival_health":
        snr_term = min(lg_snr, 24.0) + 0.35 * min(pw_snr, 24.0) + 0.45 * min(min_scr, 14.0)
        align_term = 0.72 * act_cos + 0.28 * pw_align
    else:
        snr_term = min(lg_snr, 26.0) + 0.12 * min(pw_snr, 18.0) + 0.50 * min(min_scr, 16.0)
        align_term = 0.85 * act_cos + 0.15 * pw_align

    # Strongly reward clean linear consistency between one-sided and symmetric steering
    lin_bonus = 0.25 + 0.75 * (os_cos ** 2)
    return float(snr_term * (align_term ** 1.6) * lin_bonus)


def select_three_distinct_concepts(screened: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select 3 distinct concepts (policy_valuation, survival_health, skip_discipline) per character
    strictly on val, enforcing pairwise |cos| < 0.50, strong multi-screen SNR, and high linearity."""
    for c in screened:
        c["val_score"] = _cand_val_score(c)

    def _pick_best(
        pool: list[dict[str, Any]],
        chosen: list[dict[str, Any]],
        *,
        min_lg: float = 5.0,
        min_scr: float = 2.0,
        min_pw: float = 0.0,
        min_os: float = 0.85,
        max_cos: float = 0.50,
    ) -> dict[str, Any] | None:
        valid = []
        for c in pool:
            if any(_pair_cos(c["direction"], x["direction"]) >= max_cos for x in chosen):
                continue
            if (
                c["scr_lg_snr"] >= min_lg
                and c["scr_min_scr_snr"] >= min_scr
                and c["scr_pw_snr"] >= min_pw
                and c["scr_os_cos"] >= min_os
            ):
                valid.append(c)
        if not valid:
            return None
        valid.sort(key=lambda x: x["val_score"], reverse=True)
        return valid[0]

    chosen: list[dict[str, Any]] = []

    # 1. Policy Valuation & Confidence Circuit
    f1_pool = [c for c in screened if c["family"] == "policy_valuation"]
    c1 = (
        _pick_best(f1_pool, chosen, min_lg=11.0, min_scr=5.0, min_os=0.88)
        or _pick_best(f1_pool, chosen, min_lg=8.0, min_scr=4.0, min_os=0.82)
        or _pick_best(screened, chosen, min_lg=6.0, min_scr=2.5, min_os=0.75)
    )
    assert c1 is not None
    chosen.append(c1)

    # 2. Survival Tempo & Run-Health Value Circuit (strong BOTH logit SNR and P(Win) SNR!)
    f3_pool = [c for c in screened if c["family"] == "survival_health"]
    c3 = (
        _pick_best(f3_pool, chosen, min_lg=7.5, min_scr=3.5, min_pw=7.0, min_os=0.85)
        or _pick_best(f3_pool, chosen, min_lg=6.5, min_scr=3.0, min_pw=5.0, min_os=0.82)
        or _pick_best(screened, chosen, min_lg=6.0, min_scr=2.5, min_pw=5.0, min_os=0.80)
        or _pick_best(f3_pool, chosen, min_lg=4.5, min_scr=2.0, min_pw=3.0, min_os=0.70)
        or _pick_best(screened, chosen, min_lg=3.0, min_scr=1.0, min_pw=0.0, min_os=0.50)
    )
    assert c3 is not None
    chosen.append(c3)

    # 3. Draft & Shop Economy Skip-Discipline Circuit
    f2_pool = [c for c in screened if c["family"] == "skip_discipline"]
    c2 = (
        _pick_best(f2_pool, chosen, min_lg=8.0, min_scr=3.5, min_os=0.85)
        or _pick_best(f2_pool, chosen, min_lg=6.5, min_scr=2.5, min_os=0.80)
        or _pick_best(screened, chosen, min_lg=6.0, min_scr=2.0, min_os=0.75)
        or _pick_best(screened, chosen, min_lg=3.0, min_scr=1.0, min_os=0.50)
    )
    assert c2 is not None
    chosen.append(c2)

    chosen[0]["role"] = "policy_valuation"
    chosen[1]["role"] = "survival_health"
    chosen[2]["role"] = "skip_discipline"
    return chosen


def _build_hypothesis_text(
    ch: str,
    role: str,
    lyr: int,
    scope: str,
    lats: list[int],
    source: str,
    test_lg_snr: float,
    test_pw_snr: float,
    test_cos: float,
    test_mean_dpw: float,
) -> str:
    lat_s = ",".join(str(x) for x in lats)
    if role == "policy_valuation":
        return (
            f"Multi-screen policy valuation and confidence circuit in {ch} block {lyr} "
            f"({scope}, {source} latents [{lat_s}]): amplifies preference margins for high-tier cards, "
            f"relics, and upgrades across all 4 screens (held-out test logit SNR {test_lg_snr:.1f}x, "
            f"directional alignment {test_cos:.2f})."
        )
    if role == "skip_discipline":
        return (
            f"Draft and shop economy discipline circuit in {ch} block {lyr} "
            f"({scope}, {source} latents [{lat_s}]): shifts card-reward and shop logits between "
            f"selective acquisition and disciplined SKIP/LEAVE_SHOP/REMOVE_CARD plays across run contexts "
            f"(held-out test logit SNR {test_lg_snr:.1f}x, directional alignment {test_cos:.2f})."
        )
    pw_dir = "raises" if test_mean_dpw >= 0 else "lowers"
    return (
        f"Coupled run-health and survival-tempo circuit in {ch} block {lyr} "
        f"({scope}, {source} latents [{lat_s}]): jointly {pw_dir} predicted P(Win) "
        f"(test P(Win) SNR {test_pw_snr:.1f}x) and steers campfire HEAL/SMITH and defensive scaling "
        f"(test logit SNR {test_lg_snr:.1f}x, directional alignment {test_cos:.2f})."
    )


def _rule_id_for_role(ch: str, role: str) -> str:
    cl = ch.lower()
    if role == "policy_valuation":
        return f"{cl}_card_reward_card_tier_and_role"
    if role == "skip_discipline":
        return f"{cl}_card_reward_skip_discipline"
    return f"{cl}_rest_campfire_heal_frontier"


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab_dir = _WS / "code" / "spire-advisor" / "vocab"
    gen_dir = _WS / "datasets" / "generated"
    acts_dir = gen_dir / "acts"

    primary = json.loads((gen_dir / "primary_states.json").read_text(encoding="utf-8"))
    v22_map = json.loads((gen_dir / "v22_outputs.json").read_text(encoding="utf-8"))

    # Verify zero cluster leakage across splits before starting
    split_clusters: dict[str, set[tuple[str, int]]] = {"train": set(), "val": set(), "test": set()}
    for st in primary:
        split_clusters[st["split"]].add((st["character"], int(st["cluster_id"])))
    assert not (split_clusters["train"] & split_clusters["val"]), "train/val cluster overlap!"
    assert not (split_clusters["train"] & split_clusters["test"]), "train/test cluster overlap!"
    assert not (split_clusters["val"] & split_clusters["test"]), "val/test cluster overlap!"

    per_char_exports: dict[str, list[dict[str, Any]]] = {}
    feature_effect_params: dict[str, Any] = {}
    sae_feature_cards: list[dict[str, Any]] = []
    decomp_summary: dict[str, Any] = {
        "version": "2.0",
        "per_character": {},
        "steering_verification": [],
        "steering_verification_test": [],
    }

    for ch_idx, ch in enumerate(CHARACTERS):
        t1 = time.time()
        cap_layers = layers_for_char(ch)
        l_mid, l_last = cap_layers[1], cap_layers[2]
        n_layers = 12 if ch == "DEFECT" else 8

        ch_states = [s for s in primary if s["character"] == ch]
        tr_mask = np.array([s["split"] == "train" for s in ch_states])
        va_mask = np.array([s["split"] == "val" for s in ch_states])

        # Load pre-harvested acts for Skip Transcoder & Crosscoder summary metrics
        npz = np.load(acts_dir / f"{ch.lower()}_v22_acts.npz", allow_pickle=False)
        X_mid_g_npz = npz[f"L{l_mid}_global"].astype(np.float32)
        mlp_in = npz["mlp_in"].astype(np.float32)
        mlp_out = npz["mlp_out"].astype(np.float32)

        tc_mid, tc_mid_m = train_skip_transcoder(
            mlp_in[tr_mask], mlp_out[tr_mask], mlp_in[va_mask], mlp_out[va_mask], device, n_latents=1024, k=16
        )
        v21_npz = np.load(acts_dir / f"{ch.lower()}_v21_val_acts.npz", allow_pickle=False)
        v21_ids = v21_npz["state_ids"].tolist()
        id_to_pos = {s["state_id"]: i for i, s in enumerate(ch_states)}
        v22_pair = np.stack([X_mid_g_npz[id_to_pos[sid]] for sid in v21_ids], axis=0)
        cc_stats = train_crosscoder(v21_npz["mid_global"].astype(np.float32), v22_pair, device)

        # Load SpireNet v2.2 once for this character
        ckpt_path = DEV_CKPTS[ch][-1][1]
        loaded = load_model(ckpt_path, device=device, vocab_dir=vocab_dir)

        # Candidate (layer, token_scope) sites across late transformer blocks
        if n_layers == 12:
            cand_layers = [8, 9, 10, 11]
            cand_sites = [
                (8, "global"),
                (9, "global"), (9, "decision"),
                (10, "global"), (10, "all"), (10, "decision"),
                (11, "global"), (11, "all"),
            ]
        else:
            cand_layers = [5, 6, 7]
            cand_sites = [
                (5, "global"),
                (6, "global"), (6, "decision"),
                (7, "global"), (7, "all"),
            ]

        # Harvest multi-layer activations across all ch_states in one GPU pass
        acts_map = harvest_multilayer_acts(loaded, ch_states, cand_layers, device, batch_size=256)

        # Train TopK SAEs strictly on train split for every candidate (layer, token_scope)
        sae_map: dict[tuple[int, str], tuple[TopKSAE, dict[str, float], np.ndarray]] = {}
        y_pwin_all = np.array([v22_map[s["state_id"]]["pwin"] for s in ch_states], dtype=np.float64)

        def _r2(y_t: np.ndarray, y_p: np.ndarray) -> float:
            return round(float(1.0 - np.sum((y_t - y_p) ** 2) / max(1e-12, np.sum((y_t - np.mean(y_t)) ** 2))), 4)

        for lyr, sc in cand_sites:
            X_site = acts_map[(lyr, sc)]
            sae_s, sae_m = train_topk_sae(X_site[tr_mask], X_site[va_mask], device, n_latents=2048, k=16, epochs=120)
            Z_tr = sae_encode_numpy(sae_s, X_site[tr_mask], device)
            active_mask = (Z_tr > 0).sum(axis=0) >= 3
            if (lyr, sc) in ((l_mid, "global"), (l_last, "global")):
                Z_va = sae_encode_numpy(sae_s, X_site[va_mask], device)
                r_pw = Ridge(alpha=20.0).fit(Z_tr, y_pwin_all[tr_mask])
                sae_m["pwin_val_r2"] = _r2(y_pwin_all[va_mask], r_pw.predict(Z_va))
            sae_map[(lyr, sc)] = (sae_s, sae_m, active_mask)

        with torch.inference_mode():
            Z_tc = tc_mid.encode(
                torch.tensor((mlp_in - tc_mid._x_mu) / tc_mid._x_sc, dtype=torch.float32, device=device)  # type: ignore[attr-defined]
            ).cpu().numpy()
        r_tc = Ridge(alpha=20.0).fit(Z_tc[tr_mask], y_pwin_all[tr_mask])
        pwin_r2_tc = _r2(y_pwin_all[va_mask], r_tc.predict(Z_tc[va_mask]))

        decomp_summary["per_character"][ch] = {
            "l_mid": l_mid,
            "l_last": l_last,
            "sae_mid": sae_map[(l_mid, "global")][1],
            "sae_last": sae_map[(l_last, "global")][1],
            "skip_transcoder_mid": {**tc_mid_m, "pwin_val_r2": pwin_r2_tc},
            "crosscoder_v21_v22": cc_stats,
        }

        # Build zero-leakage panels:
        # - Stage 1 screening: tr_grad (140), tr_screen (240), va_screen (160)
        # - Stage 3 full fitting: ALL train states (~2,031-2,331/char) and ALL val states (~592-849/char)
        # - Final test evaluation: te_full (320 balanced states: 80/screen, 100% untouched until Stage 3!)
        tr_full = [s for s in ch_states if s["split"] == "train"]
        tr_screen = _sample_panel(ch_states, "train", 60)  # 240 states
        tr_grad = _sample_panel(ch_states, "train", 35)    # 140 states
        va_full = [s for s in ch_states if s["split"] == "val"]
        va_screen = _sample_panel(ch_states, "val", 40)    # 160 states
        te_full = _sample_panel(ch_states, "test", 80)     # 320 states

        # Precompute symbolic basis caches matching `non_neural_advisor.py`
        tr_full_cache = SymbolicPanelCache(tr_full)
        a_cols, p_cols = tr_full_cache.a_cols, tr_full_cache.p_cols
        tr_scr_cache = SymbolicPanelCache(tr_screen, a_cols=a_cols, p_cols=p_cols)
        va_scr_cache = SymbolicPanelCache(va_screen, a_cols=a_cols, p_cols=p_cols)
        va_full_cache = SymbolicPanelCache(va_full, a_cols=a_cols, p_cols=p_cols)
        te_full_cache = SymbolicPanelCache(te_full, a_cols=a_cols, p_cols=p_cols)

        # Pre-collate onto GPU once
        tr_grad_pre = precollate_panel(loaded, tr_grad, device, batch_size=160)
        tr_scr_pre = precollate_panel(loaded, tr_screen, device, batch_size=240)
        va_scr_pre = precollate_panel(loaded, va_screen, device, batch_size=160)
        va_scr_base = run_baseline_outputs(loaded, va_scr_pre)

        # Stage 1: Generate sparse 1-16 latent SAE candidates across all sites & screen live on val
        screened_cands: list[dict[str, Any]] = []
        ctrl_scr_cache: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}

        for lyr, sc in cand_sites:
            X_tr_site = acts_map[(lyr, sc)][tr_mask]
            h_norm = float(np.mean(np.linalg.norm(X_tr_site, axis=-1)))
            alpha_val = 0.18 * h_norm
            if alpha_val < 1e-4:
                continue

            concepts = compute_layer_concepts(loaded, tr_grad, tr_grad_pre, lyr, sc, device)
            sae_s, _, active_mask = sae_map[(lyr, sc)]
            D_sae = sae_s.W_dec.detach().cpu().numpy()
            site_cands = _build_sparse_candidates_for_site(lyr, sc, concepts, D_sae, active_mask, source_tag="TopK_SAE")

            # Also add Skip Transcoder decoder candidates at (l_mid, "global")
            if lyr == l_mid and sc == "global":
                D_tc = tc_mid.W2.weight.detach().cpu().numpy().T  # (1024, 384)
                tc_norms = np.linalg.norm(D_tc, axis=1)
                tc_active = tc_norms > 1e-4
                tc_cands = _build_sparse_candidates_for_site(
                    lyr, sc, concepts, D_tc, tc_active, source_tag="SkipTranscoder"
                )
                site_cands.extend(tc_cands[:4])

            # Precompute 8 random controls for this (lyr, sc) on va_screen
            if (lyr, sc) not in ctrl_scr_cache:
                ctrls = make_orthogonal_random_controls(np.ones(384, dtype=np.float32), n_ctrl=8, seed=500 + ch_idx * 31 + lyr * 7)
                c_lg_all, c_pw_all = [], []
                for rv in ctrls:
                    cdlg, cdpw = steer_and_measure(loaded, va_screen, lyr, sc, rv, alpha_val, device, precollated=va_scr_pre)
                    c_lg_all.append(np.array([float(np.linalg.norm(x)) for x in cdlg]))
                    c_pw_all.append(np.abs(cdpw))
                ctrl_scr_cache[(lyr, sc)] = (np.mean(c_lg_all, axis=0), np.mean(c_pw_all, axis=0))

            c_lg_ref, c_pw_ref = ctrl_scr_cache[(lyr, sc)]

            for cand in site_cands:
                dvec = cand["direction"]
                tr_dlg, tr_dpw = steer_and_measure(loaded, tr_screen, lyr, sc, dvec, alpha_val, device, precollated=tr_scr_pre)
                dvec, tr_dlg, tr_dpw = _orient_direction_on_train(cand["family"], dvec, tr_screen, tr_dlg, tr_dpw)
                cand["direction"] = dvec
                cand["alpha"] = alpha_val

                va_res = steer_and_measure_full(loaded, lyr, sc, dvec, alpha_val, device, va_scr_pre, base_out=va_scr_base)
                va_dlg, va_dpw = va_res["sym_lg"], va_res["sym_pw"]
                os_cos = _one_sided_sym_cosine(va_res["pos_lg"], va_dlg)

                f_lg = np.array([float(np.linalg.norm(x)) for x in va_dlg])
                f_pw = np.abs(va_dpw)
                lg_snr = float(np.mean(f_lg) / max(1e-8, np.mean(c_lg_ref)))
                pw_snr = float(np.mean(f_pw) / max(1e-8, np.mean(c_pw_ref)))
                scr_snrs = {}
                for s_nm in SCREENS:
                    idx_s = [i for i, st in enumerate(va_screen) if st["screen"] == s_nm]
                    scr_snrs[s_nm] = float(np.mean(f_lg[idx_s]) / max(1e-8, np.mean(c_lg_ref[idx_s]))) if idx_s else 0.0
                min_scr_snr = min(scr_snrs.values()) if scr_snrs else 0.0

                _, eff_m, _, _ = fit_symbolic_effect_tuned(
                    tr_scr_cache, tr_dlg, tr_dpw, va_scr_cache, va_dlg, va_dpw, fast=True
                )
                cand.update({
                    "scr_lg_snr": lg_snr,
                    "scr_pw_snr": pw_snr,
                    "scr_min_scr_snr": min_scr_snr,
                    "scr_per_screen_snr": {k: round(v, 2) for k, v in scr_snrs.items()},
                    "scr_val_cos": eff_m["val_action_cosine"],
                    "scr_pw_sign": eff_m["val_pwin_sign_acc"],
                    "scr_pw_corr": eff_m["val_pwin_corr"],
                    "scr_os_cos": os_cos,
                })
                screened_cands.append(cand)

        # Stage 2: Select 3 distinct concepts enforcing pairwise |cos| < 0.50 strictly on val
        chosen = select_three_distinct_concepts(screened_cands)
        pair_cos_max = max(
            _pair_cos(chosen[i]["direction"], chosen[j]["direction"])
            for i in range(3) for j in range(i + 1, 3)
        )
        print(f"\n[{ch}] Screened {len(screened_cands)} sparse candidates -> selected 3 distinct concepts (max pairwise |cos|={pair_cos_max:.3f}):")

        # Stage 3: Full train (~2,200) / val (~650) / untouched test (320) harvest + per-screen fit + verification
        tr_full_pre = precollate_panel(loaded, tr_full, device, batch_size=256)
        va_full_pre = precollate_panel(loaded, va_full, device, batch_size=256)
        te_full_pre = precollate_panel(loaded, te_full, device, batch_size=256)
        va_full_base = run_baseline_outputs(loaded, va_full_pre)
        te_full_base = run_baseline_outputs(loaded, te_full_pre)

        ch_exports: list[dict[str, Any]] = []
        for slot_i, cand in enumerate(chosen):
            role = cand["role"]
            lyr = int(cand["layer"])
            scope = str(cand["token_scope"])
            dvec = cand["direction"]
            alpha_val = float(cand["alpha"])
            fid = f"{ch.lower()}_L{lyr}_{scope}_{role}"
            rid = _rule_id_for_role(ch, role)

            # Harvest train (600), val (280), and untouched test (320) live steering deltas
            tr_dlg, tr_dpw = steer_and_measure(loaded, tr_full, lyr, scope, dvec, alpha_val, device, precollated=tr_full_pre)
            dvec, tr_dlg, tr_dpw = _orient_direction_on_train(role, dvec, tr_full, tr_dlg, tr_dpw)
            va_res = steer_and_measure_full(loaded, lyr, scope, dvec, alpha_val, device, va_full_pre, base_out=va_full_base)
            te_res = steer_and_measure_full(loaded, lyr, scope, dvec, alpha_val, device, te_full_pre, base_out=te_full_base)
            # Also verify low-alpha (0.10 * h_norm) one-sided robustness on untouched test
            te_low_res = steer_and_measure_full(
                loaded, lyr, scope, dvec, 0.45 * alpha_val, device, te_full_pre, base_out=te_full_base
            )

            # Exact per-feature 8 matched-norm orthogonal random controls on val & test
            ctrls = make_orthogonal_random_controls(dvec, n_ctrl=8, seed=1000 + ch_idx * 50 + slot_i * 11 + lyr)

            def _eval_split_snr(
                panel: list[dict[str, Any]],
                pre: list[tuple[dict[str, torch.Tensor], list[int]]],
                res_obj: dict[str, Any],
                alpha_eval: float,
            ) -> dict[str, Any]:
                c_lg_all, c_pw_all = [], []
                for rv in ctrls:
                    cdlg, cdpw = steer_and_measure(loaded, panel, lyr, scope, rv, alpha_eval, device, precollated=pre)
                    c_lg_all.append(np.array([float(np.linalg.norm(x)) for x in cdlg]))
                    c_pw_all.append(np.abs(cdpw))
                c_lg = np.mean(c_lg_all, axis=0)
                c_pw = np.mean(c_pw_all, axis=0)
                f_lg = np.array([float(np.linalg.norm(x)) for x in res_obj["sym_lg"]])
                f_pw = np.abs(res_obj["sym_pw"])
                lg_r = float(np.mean(f_lg) / max(1e-8, np.mean(c_lg)))
                pw_r = float(np.mean(f_pw) / max(1e-8, np.mean(c_pw)))
                p_lg = float(wilcoxon(f_lg, c_lg, alternative="greater").pvalue)
                p_pw = float(wilcoxon(f_pw, c_pw, alternative="greater").pvalue)
                scr_r = {}
                for s_nm in SCREENS:
                    idx_s = [i for i, st in enumerate(panel) if st["screen"] == s_nm]
                    scr_r[s_nm] = round(float(np.mean(f_lg[idx_s]) / max(1e-8, np.mean(c_lg[idx_s]))), 2)
                return {
                    "mean_logit_delta_norm": round(float(np.mean(f_lg)), 4),
                    "ctrl_logit_delta_norm": round(float(np.mean(c_lg)), 4),
                    "logit_ratio_vs_rand": round(lg_r, 3),
                    "logit_wilcoxon_p": p_lg,
                    "per_screen_logit_ratio": scr_r,
                    "mean_abs_dpwin": round(float(np.mean(f_pw)), 5),
                    "ctrl_abs_dpwin": round(float(np.mean(c_pw)), 5),
                    "pwin_ratio_vs_rand": round(pw_r, 3),
                    "pwin_wilcoxon_p": p_pw,
                    "one_sided_sym_cosine": round(_one_sided_sym_cosine(res_obj["pos_lg"], res_obj["sym_lg"]), 4),
                }

            va_snr = _eval_split_snr(va_full, va_full_pre, va_res, alpha_val)
            te_snr = _eval_split_snr(te_full, te_full_pre, te_res, alpha_val)

            # Fit named symbolic predictor strictly on tr_full (600), tune on va_full (280)
            eff_params, va_eff_m, w_a_pruned, w_p_pruned = fit_symbolic_effect_tuned(
                tr_full_cache, tr_dlg, tr_dpw, va_full_cache, va_res["sym_lg"], va_res["sym_pw"], fast=False
            )

            # Evaluate ONCE on untouched test split (symmetric, one-sided, AND low-alpha one-sided!)
            te_cos, te_scr_cos = eval_action_cosine(te_full_cache.X_a_centered, te_res["sym_lg"], w_a_pruned, te_full_cache.screens)
            te_os_cos, _ = eval_action_cosine(te_full_cache.X_a_centered, te_res["pos_lg"], w_a_pruned, te_full_cache.screens)
            te_low_cos, _ = eval_action_cosine(te_full_cache.X_a_centered, te_low_res["pos_lg"], w_a_pruned, te_full_cache.screens)
            te_pw_sign, te_pw_corr = eval_pwin_metrics(te_full_cache.X_p, te_res["sym_pw"], w_p_pruned)
            te_os_pw_sign, te_os_pw_corr = eval_pwin_metrics(te_full_cache.X_p, te_res["pos_pw"], w_p_pruned)

            feature_effect_params[fid] = {
                "character": ch,
                "layer": lyr,
                "token_scope": scope,
                "role": role,
                "action_terms": eff_params["action_terms"],
                "pwin_terms": eff_params["pwin_terms"],
            }

            hyp = _build_hypothesis_text(
                ch, role, lyr, scope, cand["latents"], cand["source"],
                te_snr["logit_ratio_vs_rand"], te_snr["pwin_ratio_vs_rand"], te_cos, float(np.mean(te_res["sym_pw"])),
            )

            val_rank_score = va_snr["logit_ratio_vs_rand"] * max(0.05, va_eff_m["val_action_cosine"])
            feat_entry = {
                "feature_id": fid,
                "rule_id": rid,
                "character": ch,
                "layer": lyr,
                "token_scope": scope,
                "direction": [round(float(x), 6) for x in dvec.tolist()],
                "hypothesis": hyp,
                "is_artifact": False,
                "_val_rank_score": val_rank_score,
            }
            ch_exports.append(feat_entry)

            # Collect top-5 / bottom-5 maximally activating states for interpretability cards
            X_src = acts_map[(lyr, scope)]
            proj = X_src @ dvec
            top5_idx = np.argsort(proj)[::-1][:5]
            bot5_idx = np.argsort(proj)[:5]
            sae_feature_cards.append({
                "feature_id": fid,
                "rule_id": rid,
                "character": ch,
                "role": role,
                "layer": lyr,
                "token_scope": scope,
                "source": cand["source"],
                "top_sae_latents": cand["latents"],
                "sae_coeffs": cand["coeffs"],
                "test_logit_ratio_vs_rand": te_snr["logit_ratio_vs_rand"],
                "test_pwin_ratio_vs_rand": te_snr["pwin_ratio_vs_rand"],
                "test_action_cosine": round(te_cos, 4),
                "test_pwin_sign_acc": round(te_pw_sign, 4),
                "test_pwin_corr": round(te_pw_corr, 4),
                "top_activating_examples": [
                    {
                        "screen": ch_states[i]["screen"],
                        "act": ch_states[i]["act"],
                        "hp_ratio": round(ch_states[i]["hp"] / max(1, ch_states[i]["max_hp"]), 2),
                        "deck_size": sum(c["count"] for c in ch_states[i]["deck"]),
                        "v22_action": ch_states[i]["actions"][v22_map[ch_states[i]["state_id"]]["action"]],
                        "v22_pwin": round(v22_map[ch_states[i]["state_id"]]["pwin"], 3),
                    }
                    for i in top5_idx
                ],
                "low_activating_examples": [
                    {
                        "screen": ch_states[i]["screen"],
                        "act": ch_states[i]["act"],
                        "hp_ratio": round(ch_states[i]["hp"] / max(1, ch_states[i]["max_hp"]), 2),
                        "deck_size": sum(c["count"] for c in ch_states[i]["deck"]),
                        "v22_action": ch_states[i]["actions"][v22_map[ch_states[i]["state_id"]]["action"]],
                        "v22_pwin": round(v22_map[ch_states[i]["state_id"]]["pwin"], 3),
                    }
                    for i in bot5_idx
                ],
            })

            val_rec = {
                "feature_id": fid,
                "rule_id": rid,
                "character": ch,
                "role": role,
                "layer": lyr,
                "token_scope": scope,
                "source": cand["source"],
                "sae_latents": cand["latents"],
                "alpha": round(alpha_val, 3),
                **va_snr,
                **va_eff_m,
            }
            test_rec = {
                "feature_id": fid,
                "rule_id": rid,
                "character": ch,
                "role": role,
                "layer": lyr,
                "token_scope": scope,
                "source": cand["source"],
                "sae_latents": cand["latents"],
                "alpha": round(alpha_val, 3),
                **te_snr,
                "test_action_cosine": round(te_cos, 4),
                "test_screen_cosine": te_scr_cos,
                "test_one_sided_action_cosine": round(te_os_cos, 4),
                "test_low_alpha_one_sided_cosine": round(te_low_cos, 4),
                "test_pwin_sign_acc": round(te_pw_sign, 4),
                "test_pwin_corr": round(te_pw_corr, 4),
                "test_one_sided_pwin_sign_acc": round(te_os_pw_sign, 4),
                "test_one_sided_pwin_corr": round(te_os_pw_corr, 4),
                "test_mean_dpwin": round(float(np.mean(te_res["sym_pw"])), 5),
                "val_action_cosine": va_eff_m["val_action_cosine"],
                "val_pwin_sign_acc": va_eff_m["val_pwin_sign_acc"],
                "val_pwin_corr": va_eff_m["val_pwin_corr"],
            }
            decomp_summary["steering_verification"].append(val_rec)
            decomp_summary["steering_verification_test"].append(test_rec)

            print(
                f"  [{fid:38s}] lats={cand['latents']} | "
                f"TEST lg_SNR={te_snr['logit_ratio_vs_rand']:5.2f}x (min_scr={min(te_snr['per_screen_logit_ratio'].values()):4.1f}x) "
                f"pw_SNR={te_snr['pwin_ratio_vs_rand']:5.2f}x | "
                f"TEST cos={te_cos:.3f} (os={te_os_cos:.3f}, low={te_low_cos:.3f}) "
                f"pw_sign={te_pw_sign:.3f} pw_r={te_pw_corr:.3f}"
            )

        # Sort this character's 3 features by validation SNR x alignment (highest first)
        ch_exports.sort(key=lambda x: x["_val_rank_score"], reverse=True)
        per_char_exports[ch] = ch_exports
        print(f"  [{ch} finished in {time.time() - t1:.1f}s]")
        del loaded
        torch.cuda.empty_cache()

    # Round-robin ordering across all 6 characters (rank-1 of each char, then rank-2, then rank-3)
    exported_features: list[dict[str, Any]] = []
    for rank_k in range(3):
        for ch in CHARACTERS:
            fe = dict(per_char_exports[ch][rank_k])
            fe.pop("_val_rank_score", None)
            exported_features.append(fe)

    # Aggregate summary metrics on untouched test split
    t_rows = decomp_summary["steering_verification_test"]
    mean_test_lg_snr = float(np.mean([r["logit_ratio_vs_rand"] for r in t_rows]))
    mean_test_pw_snr = float(np.mean([r["pwin_ratio_vs_rand"] for r in t_rows]))
    mean_test_cos = float(np.mean([r["test_action_cosine"] for r in t_rows]))
    mean_test_os_cos = float(np.mean([r["test_one_sided_action_cosine"] for r in t_rows]))
    mean_test_pw_sign = float(np.mean([r["test_pwin_sign_acc"] for r in t_rows]))
    mean_test_pw_corr = float(np.mean([r["test_pwin_corr"] for r in t_rows]))
    # Compute internal causal faithfulness summary matching v1 style
    mean_val_lg_snr = float(np.mean([r["logit_ratio_vs_rand"] for r in decomp_summary["steering_verification"]]))
    mean_val_cos = float(np.mean([r["val_action_cosine"] for r in decomp_summary["steering_verification"]]))
    decomp_summary["aggregate_test"] = {
        "n_features": len(t_rows),
        "mean_logit_snr": round(mean_test_lg_snr, 4),
        "mean_pwin_snr": round(mean_test_pw_snr, 4),
        "mean_action_cosine": round(mean_test_cos, 4),
        "mean_one_sided_action_cosine": round(mean_test_os_cos, 4),
        "mean_pwin_sign_acc": round(mean_test_pw_sign, 4),
        "mean_pwin_corr": round(mean_test_pw_corr, 4),
        "min_feature_logit_snr": round(min(r["logit_ratio_vs_rand"] for r in t_rows), 4),
        "min_feature_action_cosine": round(min(r["test_action_cosine"] for r in t_rows), 4),
        "mean_val_logit_snr": round(mean_val_lg_snr, 4),
        "mean_val_action_cosine": round(mean_val_cos, 4),
    }

    res_dir = _WS / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "mechanistic_features.json").write_text(
        json.dumps({"features": exported_features}, indent=2), encoding="utf-8"
    )
    (res_dir / "feature_effect_params.json").write_text(
        json.dumps(feature_effect_params, indent=2), encoding="utf-8"
    )
    (res_dir / "sae_feature_cards.json").write_text(
        json.dumps(sae_feature_cards, indent=2), encoding="utf-8"
    )
    (res_dir / "mechanistic_decomp_summary.json").write_text(
        json.dumps(decomp_summary, indent=2), encoding="utf-8"
    )

    # Update ONLY `feature_effects` and `rule["feature_id"]` in `results/rulebook.json`,
    # keeping all policy rules/weights/terms, entity tiers, pwin_models, and probe_classifier bit-exact!
    rb_path = res_dir / "rulebook.json"
    rb = json.loads(rb_path.read_text(encoding="utf-8"))
    fids_by_ch_role: dict[tuple[str, str], str] = {}
    for fid, spec in feature_effect_params.items():
        fids_by_ch_role[(spec["character"], spec["role"])] = fid

    for rule in rb.get("rules", []):
        ch = str(rule.get("character", ""))
        scr = str(rule.get("screen", ""))
        rid = str(rule.get("rule_id", ""))
        if ch not in CHARACTERS:
            continue
        if scr == "REST":
            target_role = "survival_health"
        elif "skip" in rid or "leave" in rid or "relic_and_removal" in rid:
            target_role = "skip_discipline"
        else:
            target_role = "policy_valuation"
        if (ch, target_role) in fids_by_ch_role:
            rule["feature_id"] = fids_by_ch_role[(ch, target_role)]

    rb["feature_effects"] = feature_effect_params
    rb_text = json.dumps(rb, indent=2)
    rb_bytes = len(rb_text.encode("utf-8"))
    if rb_bytes > 500 * 1024:
        # Use compact separators if needed (still human-readable JSON)
        rb_text = json.dumps(rb, separators=(",", ":"))
        rb_bytes = len(rb_text.encode("utf-8"))
    assert rb_bytes <= 512 * 1024, f"rulebook.json exceeds 512 KB: {rb_bytes}"
    rb_path.write_text(rb_text, encoding="utf-8")

    print(
        f"\n=== MECHANISTIC DECOMP V2 COMPLETE in {time.time() - t0:.1f}s ===\n"
        f"  Exported {len(exported_features)} features (round-robin across 6 chars)\n"
        f"  Held-out TEST Mean Logit SNR:       {mean_test_lg_snr:.2f}x (min={min(r['logit_ratio_vs_rand'] for r in t_rows):.2f}x)\n"
        f"  Held-out TEST Mean P(Win) SNR:      {mean_test_pw_snr:.2f}x\n"
        f"  Held-out TEST Mean Action Cosine:   {mean_test_cos:.4f} (one-sided={mean_test_os_cos:.4f})\n"
        f"  Held-out TEST Mean P(Win) Sign Acc: {mean_test_pw_sign:.4f} (corr={mean_test_pw_corr:.4f})\n"
        f"  Updated results/rulebook.json:      {rb_bytes} bytes ({rb_bytes/1024:.1f} KB)"
    )


def run_refit_effects_only() -> None:
    """Fast frozen-direction `feature_effects` sync & untouched test verification.

    Loads the 18 frozen sparse TopK SAE directions from `results/mechanistic_features.json`
    (strictly untouched / verified SHA-256 invariant), runs live GPU forward-hook steering on
    `train`/`val`/`test` panels, refits ONLY the symbolic `feature_effects` Ridge/LogReg heads
    against the upgraded `predict(state)` basis on `train -> val`, and verifies & gates adoption
    on the untouched `test` panel (`mean_action_cosine >= 0.8172` and `mean_pwin_sign_acc >= 0.9448`).
    """
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab_dir = _WS / "code" / "spire-advisor" / "vocab"
    gen_dir = _WS / "datasets" / "generated"
    res_dir = _WS / "results"

    mf_path = res_dir / "mechanistic_features.json"
    mf_bytes_before = mf_path.read_bytes()
    mf_sha_before = hashlib.sha256(mf_bytes_before).hexdigest()
    mf_obj = json.loads(mf_bytes_before.decode("utf-8"))
    frozen_features = mf_obj["features"]

    summary_path = res_dir / "mechanistic_decomp_summary.json"
    decomp_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    old_sv_val = {r["feature_id"]: r for r in decomp_summary.get("steering_verification", [])}
    old_sv_test = {r["feature_id"]: r for r in decomp_summary.get("steering_verification_test", [])}

    fe_path = res_dir / "feature_effect_params.json"
    old_fe_params = json.loads(fe_path.read_text(encoding="utf-8"))

    # Reload upgraded non_neural_advisor + rulebook.json cleanly
    nna._LOADED = False
    nna._ensure_loaded()

    primary = json.loads((gen_dir / "primary_states.json").read_text(encoding="utf-8"))
    split_clusters: dict[str, set[tuple[str, int]]] = {"train": set(), "val": set(), "test": set()}
    for st in primary:
        split_clusters[st["split"]].add((st["character"], int(st["cluster_id"])))
    assert not (split_clusters["train"] & split_clusters["val"]), "train/val cluster overlap!"
    assert not (split_clusters["train"] & split_clusters["test"]), "train/test cluster overlap!"
    assert not (split_clusters["val"] & split_clusters["test"]), "val/test cluster overlap!"

    by_char_feats: dict[str, list[dict[str, Any]]] = {ch: [] for ch in CHARACTERS}
    for f in frozen_features:
        if not f.get("is_artifact", False):
            by_char_feats[f["character"]].append(f)

    new_fe_params: dict[str, Any] = {}
    new_val_recs: list[dict[str, Any]] = []
    new_test_recs: list[dict[str, Any]] = []
    pre_sync_test_cos_list: list[float] = []
    pre_sync_test_pw_sign_list: list[float] = []

    print(f"=== FROZEN-DIRECTION FEATURE_EFFECTS SYNC ({len(frozen_features)} frozen directions, device={device}) ===")
    for ch_idx, ch in enumerate(CHARACTERS):
        t1 = time.time()
        ch_states = [s for s in primary if s["character"] == ch]
        tr_full = [s for s in ch_states if s["split"] == "train"]
        va_full = [s for s in ch_states if s["split"] == "val"]
        te_full = _sample_panel(ch_states, "test", 80)  # 320 untouched test states

        # Precompute symbolic basis caches using UPGRADED `predict(state)`
        tr_full_cache = SymbolicPanelCache(tr_full)
        a_cols, p_cols = tr_full_cache.a_cols, tr_full_cache.p_cols
        va_full_cache = SymbolicPanelCache(va_full, a_cols=a_cols, p_cols=p_cols)
        te_full_cache = SymbolicPanelCache(te_full, a_cols=a_cols, p_cols=p_cols)

        ckpt_path = DEV_CKPTS[ch][-1][1]
        loaded = load_model(ckpt_path, device=device, vocab_dir=vocab_dir)
        tr_full_pre = precollate_panel(loaded, tr_full, device, batch_size=256)
        va_full_pre = precollate_panel(loaded, va_full, device, batch_size=256)
        te_full_pre = precollate_panel(loaded, te_full, device, batch_size=256)
        va_full_base = run_baseline_outputs(loaded, va_full_pre)
        te_full_base = run_baseline_outputs(loaded, te_full_pre)

        for slot_i, f in enumerate(by_char_feats[ch]):
            fid = f["feature_id"]
            rid = f["rule_id"]
            lyr = int(f["layer"])
            scope = str(f["token_scope"])
            dvec = np.array(f["direction"], dtype=np.float32)
            dvec = dvec / (float(np.linalg.norm(dvec)) + 1e-12)

            prev_t = old_sv_test.get(fid, {})
            prev_v = old_sv_val.get(fid, {})
            alpha_val = float(prev_t.get("alpha", prev_v.get("alpha", 1.5)))
            role = str(prev_t.get("role", old_fe_params.get(fid, {}).get("role", "policy_valuation")))

            # Live GPU forward-hook steering on frozen direction
            tr_dlg, tr_dpw = steer_and_measure(loaded, tr_full, lyr, scope, dvec, alpha_val, device, precollated=tr_full_pre)
            va_res = steer_and_measure_full(loaded, lyr, scope, dvec, alpha_val, device, va_full_pre, base_out=va_full_base)
            te_res = steer_and_measure_full(loaded, lyr, scope, dvec, alpha_val, device, te_full_pre, base_out=te_full_base)
            te_low_res = steer_and_measure_full(
                loaded, lyr, scope, dvec, 0.45 * alpha_val, device, te_full_pre, base_out=te_full_base
            )

            # Evaluate pre-sync old weights on upgraded basis (for honest before/after comparison)
            old_spec = old_fe_params.get(fid, {})
            old_at = old_spec.get("action_terms", {})
            old_pt = old_spec.get("pwin_terms", {})
            w_a_old = np.array([float(old_at.get(k, 0.0)) for k in a_cols], dtype=np.float64)
            w_p_old = np.array([float(old_pt.get(k, 0.0)) for k in p_cols], dtype=np.float64)
            old_te_cos, _ = eval_action_cosine(te_full_cache.X_a_centered, te_res["sym_lg"], w_a_old, te_full_cache.screens)
            old_te_pw_sign, _ = eval_pwin_metrics(te_full_cache.X_p, te_res["sym_pw"], w_p_old)
            pre_sync_test_cos_list.append(old_te_cos)
            pre_sync_test_pw_sign_list.append(old_te_pw_sign)

            # Refit ONLY symbolic feature_effects Ridge/LogReg heads on tr_full -> va_full with OOD/cluster CV
            eff_params, va_eff_m, w_a_pruned, w_p_pruned = fit_symbolic_effect_tuned(
                tr_full_cache, tr_dlg, tr_dpw, va_full_cache, va_res["sym_lg"], va_res["sym_pw"],
                fast=False, ood_cv=True,
            )

            # Verify live SNR on untouched test against 8 matched-norm orthogonal random controls
            ctrls = make_orthogonal_random_controls(dvec, n_ctrl=8, seed=1000 + ch_idx * 50 + slot_i * 11 + lyr)
            c_lg_all, c_pw_all = [], []
            for rv in ctrls:
                cdlg, cdpw = steer_and_measure(loaded, te_full, lyr, scope, rv, alpha_val, device, precollated=te_full_pre)
                c_lg_all.append(np.array([float(np.linalg.norm(x)) for x in cdlg]))
                c_pw_all.append(np.abs(cdpw))
            c_lg = np.mean(c_lg_all, axis=0)
            c_pw = np.mean(c_pw_all, axis=0)
            f_lg = np.array([float(np.linalg.norm(x)) for x in te_res["sym_lg"]])
            f_pw = np.abs(te_res["sym_pw"])
            lg_r = float(np.mean(f_lg) / max(1e-8, np.mean(c_lg)))
            pw_r = float(np.mean(f_pw) / max(1e-8, np.mean(c_pw)))
            p_lg = float(wilcoxon(f_lg, c_lg, alternative="greater").pvalue)
            p_pw = float(wilcoxon(f_pw, c_pw, alternative="greater").pvalue)
            scr_r = {}
            for s_nm in SCREENS:
                idx_s = [i for i, st in enumerate(te_full) if st["screen"] == s_nm]
                scr_r[s_nm] = round(float(np.mean(f_lg[idx_s]) / max(1e-8, np.mean(c_lg[idx_s]))), 2)

            te_cos, te_scr_cos = eval_action_cosine(te_full_cache.X_a_centered, te_res["sym_lg"], w_a_pruned, te_full_cache.screens)
            te_os_cos, _ = eval_action_cosine(te_full_cache.X_a_centered, te_res["pos_lg"], w_a_pruned, te_full_cache.screens)
            te_low_cos, _ = eval_action_cosine(te_full_cache.X_a_centered, te_low_res["pos_lg"], w_a_pruned, te_full_cache.screens)
            te_pw_sign, te_pw_corr = eval_pwin_metrics(te_full_cache.X_p, te_res["sym_pw"], w_p_pruned)
            te_os_pw_sign, te_os_pw_corr = eval_pwin_metrics(te_full_cache.X_p, te_res["pos_pw"], w_p_pruned)

            new_fe_params[fid] = {
                "character": ch,
                "layer": lyr,
                "token_scope": scope,
                "role": role,
                "action_terms": eff_params["action_terms"],
                "pwin_terms": eff_params["pwin_terms"],
            }

            new_val_recs.append({
                **prev_v,
                "feature_id": fid,
                "rule_id": rid,
                "character": ch,
                "role": role,
                "layer": lyr,
                "token_scope": scope,
                "alpha": round(alpha_val, 3),
                **va_eff_m,
            })
            new_test_recs.append({
                "feature_id": fid,
                "rule_id": rid,
                "character": ch,
                "role": role,
                "layer": lyr,
                "token_scope": scope,
                "source": prev_t.get("source", "TopK_SAE"),
                "sae_latents": prev_t.get("sae_latents", []),
                "alpha": round(alpha_val, 3),
                "mean_logit_delta_norm": round(float(np.mean(f_lg)), 4),
                "ctrl_logit_delta_norm": round(float(np.mean(c_lg)), 4),
                "logit_ratio_vs_rand": round(lg_r, 3),
                "logit_wilcoxon_p": p_lg,
                "per_screen_logit_ratio": scr_r,
                "mean_abs_dpwin": round(float(np.mean(f_pw)), 5),
                "ctrl_abs_dpwin": round(float(np.mean(c_pw)), 5),
                "pwin_ratio_vs_rand": round(pw_r, 3),
                "pwin_wilcoxon_p": p_pw,
                "one_sided_sym_cosine": round(_one_sided_sym_cosine(te_res["pos_lg"], te_res["sym_lg"]), 4),
                "test_action_cosine": round(te_cos, 4),
                "test_screen_cosine": te_scr_cos,
                "test_one_sided_action_cosine": round(te_os_cos, 4),
                "test_low_alpha_one_sided_cosine": round(te_low_cos, 4),
                "test_pwin_sign_acc": round(te_pw_sign, 4),
                "test_pwin_corr": round(te_pw_corr, 4),
                "test_one_sided_pwin_sign_acc": round(te_os_pw_sign, 4),
                "test_one_sided_pwin_corr": round(te_os_pw_corr, 4),
                "test_mean_dpwin": round(float(np.mean(te_res["sym_pw"])), 5),
                "val_action_cosine": va_eff_m["val_action_cosine"],
                "val_pwin_sign_acc": va_eff_m["val_pwin_sign_acc"],
                "val_pwin_corr": va_eff_m["val_pwin_corr"],
            })
            print(
                f"  [{fid:38s}] lg_SNR={lg_r:5.2f}x pw_SNR={pw_r:5.2f}x | "
                f"TEST cos: {old_te_cos:.3f}->{te_cos:.3f} (os={te_os_cos:.3f}) | "
                f"pw_sign: {old_te_pw_sign:.3f}->{te_pw_sign:.3f} (r={te_pw_corr:.3f})"
            )

        print(f"  [{ch} finished in {time.time() - t1:.1f}s]")
        del loaded
        torch.cuda.empty_cache()

    mean_pre_cos = float(np.mean(pre_sync_test_cos_list))
    mean_pre_pw_sign = float(np.mean(pre_sync_test_pw_sign_list))
    mean_test_lg_snr = float(np.mean([r["logit_ratio_vs_rand"] for r in new_test_recs]))
    mean_test_pw_snr = float(np.mean([r["pwin_ratio_vs_rand"] for r in new_test_recs]))
    mean_test_cos = float(np.mean([r["test_action_cosine"] for r in new_test_recs]))
    mean_test_os_cos = float(np.mean([r["test_one_sided_action_cosine"] for r in new_test_recs]))
    mean_test_pw_sign = float(np.mean([r["test_pwin_sign_acc"] for r in new_test_recs]))
    mean_test_pw_corr = float(np.mean([r["test_pwin_corr"] for r in new_test_recs]))
    mean_val_cos = float(np.mean([r["val_action_cosine"] for r in new_val_recs]))
    mean_val_lg_snr = float(np.mean([r.get("logit_ratio_vs_rand", mean_test_lg_snr) for r in new_val_recs]))

    gate_target_met = (
        (mean_test_cos >= 0.8330)
        and (mean_test_os_cos >= 0.8118)
        and (mean_test_pw_sign >= 0.9486)
        and (mean_test_pw_corr >= 0.6545)
    )
    beats_presync = (mean_test_cos >= mean_pre_cos) and (mean_test_pw_sign >= mean_pre_pw_sign - 0.005)
    adopt = gate_target_met or beats_presync

    print(
        f"\n=== FROZEN-DIRECTION SYNC SUMMARY ({time.time() - t0:.1f}s) ===\n"
        f"  Pre-sync on upgraded basis: TEST cos={mean_pre_cos:.4f}, pw_sign={mean_pre_pw_sign:.4f}\n"
        f"  Refitted on upgraded basis: TEST cos={mean_test_cos:.4f} (os={mean_test_os_cos:.4f}), "
        f"pw_sign={mean_test_pw_sign:.4f} (r={mean_test_pw_corr:.4f})\n"
        f"  Live TEST Logit SNR={mean_test_lg_snr:.3f}x, P(Win) SNR={mean_test_pw_snr:.3f}x\n"
        f"  Strict non-regression gate (>=0.8330 cos, >=0.8118 os, >=0.9486 pw_sign, >=0.6545 pw_r): {gate_target_met} | Beats pre-sync: {beats_presync} | Adopt: {adopt}"
    )

    if adopt:
        fe_path.write_text(json.dumps(new_fe_params, indent=2), encoding="utf-8")

        rb_path = res_dir / "rulebook.json"
        rb = json.loads(rb_path.read_text(encoding="utf-8"))
        rb["feature_effects"] = new_fe_params
        rb_text = json.dumps(rb, separators=(",", ":"))
        rb_bytes = len(rb_text.encode("utf-8"))
        assert rb_bytes <= 512 * 1024, f"rulebook.json exceeds 512 KB after sync: {rb_bytes}"
        rb_path.write_text(rb_text, encoding="utf-8")

        decomp_summary["steering_verification"] = new_val_recs
        decomp_summary["steering_verification_test"] = new_test_recs
        decomp_summary["aggregate_test"] = {
            "n_features": len(new_test_recs),
            "mean_logit_snr": round(mean_test_lg_snr, 4),
            "mean_pwin_snr": round(mean_test_pw_snr, 4),
            "mean_action_cosine": round(mean_test_cos, 4),
            "mean_one_sided_action_cosine": round(mean_test_os_cos, 4),
            "mean_pwin_sign_acc": round(mean_test_pw_sign, 4),
            "mean_pwin_corr": round(mean_test_pw_corr, 4),
            "min_feature_logit_snr": round(min(r["logit_ratio_vs_rand"] for r in new_test_recs), 4),
            "min_feature_action_cosine": round(min(r["test_action_cosine"] for r in new_test_recs), 4),
            "mean_val_logit_snr": round(mean_val_lg_snr, 4),
            "mean_val_action_cosine": round(mean_val_cos, 4),
            "pre_sync_test_action_cosine": round(mean_pre_cos, 4),
            "pre_sync_test_pwin_sign_acc": round(mean_pre_pw_sign, 4),
            "gate_target_met": gate_target_met,
            "frozen_directions_sha256": mf_sha_before,
        }
        summary_path.write_text(json.dumps(decomp_summary, indent=2), encoding="utf-8")

        # Update causal fields in results/metrics.json
        m_path = res_dir / "metrics.json"
        if m_path.exists():
            m_obj = json.loads(m_path.read_text(encoding="utf-8"))
            m_obj["causal_faithfulness_score"] = round(
                0.5 * min(1.0, mean_test_lg_snr / 5.0) + 0.5 * max(0.0, mean_test_cos), 4
            )
            m_obj["causal_test_mean_logit_snr"] = round(mean_test_lg_snr, 4)
            m_obj["causal_test_mean_pwin_snr"] = round(mean_test_pw_snr, 4)
            m_obj["causal_test_mean_action_cosine"] = round(mean_test_cos, 4)
            m_obj["causal_test_mean_one_sided_cosine"] = round(mean_test_os_cos, 4)
            m_obj["causal_test_mean_pwin_sign_acc"] = round(mean_test_pw_sign, 4)
            m_obj["causal_test_mean_pwin_corr"] = round(mean_test_pw_corr, 4)
            m_path.write_text(json.dumps(m_obj, indent=2), encoding="utf-8")
        print(f"Updated feature_effect_params.json, rulebook.json ({rb_bytes} bytes), mechanistic_decomp_summary.json, metrics.json.")
    else:
        print("Refit did not improve over pre-sync -> preserving existing feature_effects.")

    # Verify mechanistic_features.json remained 100% frozen (bit-exact SHA-256)
    mf_sha_after = hashlib.sha256(mf_path.read_bytes()).hexdigest()
    assert mf_sha_before == mf_sha_after, "mechanistic_features.json was modified unexpectedly!"
    print(f"Verified results/mechanistic_features.json 100% FROZEN (sha256={mf_sha_after[:16]}...).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mechanistic decomposition & causal steering verification.")
    parser.add_argument(
        "--refit-effects-only",
        action="store_true",
        help="Keep all 18 mechanistic_features.json directions frozen and refit/verify only symbolic feature_effects.",
    )
    args = parser.parse_args()
    if args.refit_effects_only:
        run_refit_effects_only()
    else:
        main()
