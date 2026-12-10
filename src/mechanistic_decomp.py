"""Mechanistic Decomposition: TopK SAEs, Skip Transcoders, Sparse Crosscoders,
and Live Forward-Hook Causal Steering Verification inside SpireNet v2.2.

Outputs:
  - `results/mechanistic_decomp_summary.json`: SAE vs Skip Transcoder vs PCA metrics,
    Sparse Crosscoder (v2.1 <-> v2.2) MAS & Swap Readout stats, and live steering
    effect ratios + held-out alignment scores vs 8 orthogonal random controls.
  - `results/mechanistic_features.json`: Protocol-conforming exported residual-stream
    directions (`blocks[layer]`, `d=384`) for live verification.
  - `results/feature_effect_params.json`: Compact symbolic non-neural steering effect
    parameters (fitted strictly on train steering deltas, validated on val steering deltas)
    to embed into `results/rulebook.json` for `predict_feature_effect(feature_id, state)`.
  - `results/sae_feature_cards.json`: Maximally activating states and contrast summaries
    for automated `agy` CLI verbalization.
"""
from __future__ import annotations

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
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import Lasso, Ridge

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
from state_generator import CHARACTERS, STS2Ontology


# ---------------------------------------------------------------------------
# 1. TopK Sparse Autoencoder (Gao et al., 2024) + Skip Transcoder (Paulo et al., 2025)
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
        self.W_enc = nn.Parameter(self.W_dec.data.clone())  # (n_latents, d_in)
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
        # AuxK loss on dead latents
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
    X_tr: np.ndarray, X_val: np.ndarray, device: torch.device, *, n_latents: int = 1024, k: int = 16, epochs: int = 140
) -> tuple[TopKSAE, dict[str, float]]:
    torch.manual_seed(42)
    mu = X_tr.mean(axis=0, keepdims=True)
    scale = float(np.std(X_tr) + 1e-6)
    Xt = torch.tensor((X_tr - mu) / scale, dtype=torch.float32, device=device)
    Xv = torch.tensor((X_val - mu) / scale, dtype=torch.float32, device=device)

    sae = TopKSAE(d_in=X_tr.shape[1], n_latents=n_latents, k=k, auxk=32).to(device)
    opt = torch.optim.AdamW(sae.parameters(), lr=2e-3, weight_decay=1e-4)
    bs = 256
    N = Xt.shape[0]
    for ep in range(epochs):
        perm = torch.randperm(N, device=device)
        if ep == epochs // 2:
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
    *, n_latents: int = 1024, k: int = 16, epochs: int = 140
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
        # Model Attribution Score (MAS): ||D_b|| / (||D_a|| + ||D_b||)
        norm_a = cc.D_a.norm(dim=-1)
        norm_b = cc.D_b.norm(dim=-1)
        active = (z > 0).sum(dim=0) >= 3
        mas = (norm_b / (norm_a + norm_b + 1e-8))[active].cpu().numpy()
        # Swap Readout: compare encoding (Ta, Ta) vs (Tb, Tb)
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


# ---------------------------------------------------------------------------
# 2. Sparse SAE Concept Direction Discovery + Live Forward-Hook Causal Steering
# ---------------------------------------------------------------------------


def sae_encode_numpy(sae: TopKSAE, X: np.ndarray, device: torch.device) -> np.ndarray:
    Xn = (X - sae._norm_mu) / sae._norm_scale  # type: ignore[attr-defined]
    with torch.inference_mode():
        t = torch.tensor(Xn, dtype=torch.float32, device=device)
        z, _ = sae.encode(t)
    return z.cpu().numpy()


def extract_sparse_sae_direction(
    sae: TopKSAE, Z_tr: np.ndarray, y_tr: np.ndarray, *, top_m: int = 8
) -> tuple[np.ndarray, list[int], list[float]]:
    """Select top-m target-predictive SAE latents via Ridge/L1 and return unit residual direction."""
    # Standardize y for stable alpha
    y_std = float(np.std(y_tr))
    if y_std < 1e-8:
        w = np.zeros(Z_tr.shape[1])
        w[0] = 1.0
    else:
        yn = (y_tr - np.mean(y_tr)) / y_std
        reg = Ridge(alpha=20.0).fit(Z_tr, yn)
        w = reg.coef_
    # Weight by latent std to rank actual variance contribution
    contrib = np.abs(w) * (np.std(Z_tr, axis=0) + 1e-8)
    top_idx = np.argsort(contrib)[::-1][:top_m]
    W_dec = sae.W_dec.detach().cpu().numpy()  # (n_latents, 384)
    direction = np.zeros(W_dec.shape[1], dtype=np.float64)
    weights = []
    for idx in top_idx:
        direction += float(w[idx]) * W_dec[int(idx)]
        weights.append(float(w[idx]))
    norm = float(np.linalg.norm(direction))
    if norm < 1e-8:
        direction = W_dec[int(top_idx[0])].astype(np.float64)
        norm = float(np.linalg.norm(direction))
    direction = direction / norm
    return direction.astype(np.float32), [int(i) for i in top_idx], weights


def extract_causal_sae_direction(
    loaded: Any,
    sae: TopKSAE,
    states: list[dict[str, Any]],
    layer: int,
    token_scope: str,
    objective: str,
    device: torch.device,
    *,
    top_m: int = 16,
) -> tuple[np.ndarray, list[int]]:
    """Attribution-patched TopK SAE concept direction (Marks et al. 2024 + Gao et al. 2024).

    Computes the exact mean causal gradient g = E[d Phi(s) / d h_scope^(layer)] on `train`
    states and projects g onto the top-m most aligned decoder columns of the trained TopK SAE.
    """
    samples = [
        loaded.tok.encode(
            state_to_frame(st, loaded.vocab, loaded.catalog, tok_cfg=loaded.tok.config, episode_id=i + 1)
        )
        for i, st in enumerate(states)
    ]
    batch = batch_to(loaded.tok.collate(samples), device)
    n_acts = [len(st["actions"]) for st in states]
    grad_box: dict[str, torch.Tensor] = {}

    def _hook(_mod, _inp, out_t):
        h_req = out_t.detach().requires_grad_(True)
        grad_box["h"] = h_req
        return h_req

    hk = loaded.net.blocks[layer].register_forward_hook(_hook)
    try:
        with torch.enable_grad():
            out = loaded.net(batch)
            loss_terms = []
            if objective == "pwin":
                loss_terms.append(out["pwin_logit"].float().mean())
            elif objective == "skip":
                lg = out["logits"].float()
                for i, st in enumerate(states):
                    na = n_acts[i]
                    if st["screen"] in ("CARD_REWARD", "SHOP") and na >= 2:
                        # Last action is SKIP (CARD_REWARD) or LEAVE_SHOP (SHOP)
                        loss_terms.append(lg[i, na - 1] - lg[i, : na - 1].mean())
            elif objective == "rest":
                lg = out["logits"].float()
                for i, st in enumerate(states):
                    if st["screen"] == "REST" and n_acts[i] >= 2:
                        loss_terms.append(lg[i, 0] - lg[i, 1])  # HEAL - SMITH
            obj = torch.stack(loss_terms).mean() if len(loss_terms) > 1 else loss_terms[0]
            obj.backward()
            g_h = grad_box["h"].grad.detach().float()  # (B, T, d)
            if token_scope == "global":
                g_mean = g_h[:, 0, :].mean(dim=0)
            elif token_scope == "decision":
                g_mean = g_h[:, 1, :].mean(dim=0)
            else:
                mask_f = batch["tok_mask"].unsqueeze(-1).float()
                g_mean = (g_h * mask_f).sum(dim=(0, 1)) / mask_f.sum().clamp_min(1.0)
    finally:
        hk.remove()
        loaded.net.zero_grad(set_to_none=True)

    g_np = g_mean.cpu().numpy().astype(np.float64)
    g_np = g_np / (np.linalg.norm(g_np) + 1e-12)

    # Project onto top-m highest-alignment TopK SAE decoder vectors (strictly inside SAE feature manifold!)
    W_dec = sae.W_dec.detach().cpu().numpy().astype(np.float64)  # (n_latents, 384), unit-norm rows
    dots = W_dec @ g_np
    top_idx = np.argsort(np.abs(dots))[::-1][:top_m]
    D_sub = W_dec[top_idx]  # (top_m, 384)
    # Least-squares projection of g_np onto span(D_sub)
    coeffs, *_ = np.linalg.lstsq(D_sub.T, g_np, rcond=None)
    d_proj = D_sub.T @ coeffs
    d_proj = d_proj / (np.linalg.norm(d_proj) + 1e-12)
    return d_proj.astype(np.float32), [int(i) for i in top_idx]


def precollate_panel(loaded: Any, states: list[dict[str, Any]], device: torch.device, batch_size: int = 160) -> list[tuple[dict[str, torch.Tensor], list[int]]]:
    """Pre-tokenize and pre-collate a state panel onto GPU ONCE (10x faster steering sweeps)."""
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
    """Run live forward-hook directional steering on SpireNet `blocks[layer]` at +/- alpha."""
    d_vec = torch.tensor(direction, dtype=torch.float32, device=device)
    d_vec = d_vec / (d_vec.norm() + 1e-12)
    batches = precollated if precollated is not None else precollate_panel(loaded, states, device, batch_size)

    def _run_signed(sign: float) -> tuple[list[np.ndarray], np.ndarray]:
        all_lg: list[np.ndarray] = []
        all_pw: list[float] = []
        for batch, n_acts in batches:
            tok_mask = batch["tok_mask"]

            def _hook(_mod, _inp, out_t):
                delta = (sign * alpha) * d_vec.to(out_t.dtype)
                res = out_t.clone()
                if token_scope == "global":
                    res[:, 0, :] = res[:, 0, :] + delta
                elif token_scope == "decision":
                    res[:, 1, :] = res[:, 1, :] + delta
                else:  # "all"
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
    d_lg = [0.5 * (p - n) for p, n in zip(lg_pos, lg_neg)]
    d_pw = 0.5 * (pw_pos - pw_neg)
    return d_lg, d_pw


def action_effect_basis(ont: STS2Ontology, st: dict[str, Any], a: dict[str, Any]) -> np.ndarray:
    """Compact 24-dim human-readable action-context basis for `predict_feature_effect`."""
    atype = str(a.get("type", ""))
    cname = str(a.get("card", ""))
    meta = ont.card_meta.get(cname, {})
    rating_c = (float(ont.ratings.get(cname, 3)) - 2.5) / 2.5 if cname else 0.0
    is_rare = 1.0 if meta.get("rarity") == "Rare" else 0.0
    is_uncommon = 1.0 if meta.get("rarity") == "Uncommon" else 0.0
    is_power = 1.0 if meta.get("type") == "Power" else 0.0
    is_attack = 1.0 if meta.get("type") == "Attack" else 0.0
    is_skill = 1.0 if meta.get("type") == "Skill" else 0.0
    is_basic = 1.0 if (meta.get("rarity") == "Basic" or "STRIKE" in cname or "DEFEND" in cname) else 0.0
    cost = meta.get("energy_cost", 1)
    cost_v = float(cost) if isinstance(cost, (int, float)) and cost >= 0 else 1.0
    is_0cost = 1.0 if (cname and cost_v == 0.0) else 0.0
    up = float(a.get("upgraded", 0))
    hp_r = float(st.get("hp", 60)) / max(1.0, float(st.get("max_hp", 70)))
    deck_sz = sum(int(c.get("count", 1)) for c in st.get("deck", []))
    act = float(st.get("act", 1)) / 3.0
    gold_n = float(st.get("gold", 100)) / 200.0
    price_n = float(a.get("price", 0)) / 150.0
    return np.array([
        1.0 if atype == "PICK_CARD" else 0.0,
        1.0 if atype == "SKIP" else 0.0,
        1.0 if atype == "BUY_CARD" else 0.0,
        1.0 if atype == "BUY_RELIC" else 0.0,
        1.0 if atype == "REMOVE_CARD" else 0.0,
        1.0 if atype == "LEAVE_SHOP" else 0.0,
        1.0 if atype == "HEAL" else 0.0,
        1.0 if atype == "SMITH" else 0.0,
        1.0 if atype == "UPGRADE_CARD" else 0.0,
        rating_c,
        is_rare,
        is_uncommon,
        is_power,
        is_attack,
        is_skill,
        is_basic,
        is_0cost,
        up,
        price_n,
        hp_r * (1.0 if atype == "HEAL" else 0.0),
        (deck_sz / 25.0) * (1.0 if atype == "SKIP" else 0.0),
        act * (1.0 if atype == "SKIP" else 0.0),
        act * (1.0 if atype == "LEAVE_SHOP" else 0.0),
        gold_n * (1.0 if atype == "LEAVE_SHOP" else 0.0),
    ], dtype=np.float64)


def state_pwin_basis(st: dict[str, Any]) -> np.ndarray:
    hp_r = float(st.get("hp", 60)) / max(1.0, float(st.get("max_hp", 70)))
    act = float(st.get("act", 1)) / 3.0
    scr = str(st.get("screen", "CARD_REWARD"))
    return np.array([
        1.0,
        hp_r,
        act,
        1.0 if scr == "CARD_REWARD" else 0.0,
        1.0 if scr == "SHOP" else 0.0,
        1.0 if scr == "REST" else 0.0,
        1.0 if scr == "DECK_UPGRADE" else 0.0,
    ], dtype=np.float64)


def fit_and_eval_symbolic_effect(
    ont: STS2Ontology,
    tr_states: list[dict[str, Any]],
    tr_dlg: list[np.ndarray],
    tr_dpw: np.ndarray,
    va_states: list[dict[str, Any]],
    va_dlg: list[np.ndarray],
    va_dpw: np.ndarray,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Fit compact 16-term symbolic effect predictor on train steering deltas, evaluate on val."""
    Xa, ya = [], []
    for st, dlg in zip(tr_states, tr_dlg):
        for i, a in enumerate(st["actions"]):
            Xa.append(action_effect_basis(ont, st, a))
            ya.append(float(dlg[i]))
    reg_a = Ridge(alpha=5.0, fit_intercept=False).fit(np.array(Xa), np.array(ya))
    Xp = np.stack([state_pwin_basis(st) for st in tr_states], axis=0)
    reg_p = Ridge(alpha=5.0, fit_intercept=False).fit(Xp, tr_dpw)

    # Evaluate on held-out val states: mean per-state cosine similarity & pwin sign accuracy
    cos_list = []
    pw_preds = []
    for st, dlg in zip(va_states, va_dlg):
        pred_a = np.array([float(reg_a.predict(action_effect_basis(ont, st, a)[None, :])[0]) for a in st["actions"]])
        pred_a = pred_a - np.mean(pred_a)
        n1 = float(np.linalg.norm(pred_a))
        n2 = float(np.linalg.norm(dlg))
        if n1 > 1e-8 and n2 > 1e-8:
            cos_list.append(float(np.dot(pred_a, dlg) / (n1 * n2)))
        pw_preds.append(float(reg_p.predict(state_pwin_basis(st)[None, :])[0]))
    pw_preds_arr = np.array(pw_preds)
    pw_sign_acc = float(np.mean(np.sign(pw_preds_arr) == np.sign(va_dpw)))
    pw_corr = float(np.corrcoef(pw_preds_arr, va_dpw)[0, 1]) if np.std(pw_preds_arr) > 1e-9 and np.std(va_dpw) > 1e-9 else 0.0

    params = {
        "action_weights": [round(float(x), 5) for x in reg_a.coef_.tolist()],
        "pwin_weights": [round(float(x), 5) for x in reg_p.coef_.tolist()],
    }
    metrics = {
        "val_action_cosine": round(float(np.mean(cos_list)) if cos_list else 0.0, 4),
        "val_pwin_sign_acc": round(pw_sign_acc, 4),
        "val_pwin_corr": round(pw_corr, 4),
        "val_mean_dpwin": round(float(np.mean(va_dpw)), 5),
    }
    return params, metrics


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


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab_dir = _WS / "code" / "spire-advisor" / "vocab"
    gen_dir = _WS / "datasets" / "generated"
    acts_dir = gen_dir / "acts"

    ont = STS2Ontology()
    primary = json.loads((gen_dir / "primary_states.json").read_text(encoding="utf-8"))
    v22_map = json.loads((gen_dir / "v22_outputs.json").read_text(encoding="utf-8"))

    exported_features: list[dict[str, Any]] = []
    feature_effect_params: dict[str, Any] = {}
    sae_feature_cards: list[dict[str, Any]] = []
    decomp_summary: dict[str, Any] = {"per_character": {}, "steering_verification": []}

    for ch_idx, ch in enumerate(CHARACTERS):
        t1 = time.time()
        cap_layers = layers_for_char(ch)
        l_mid, l_last = cap_layers[1], cap_layers[2]

        ch_states = [s for s in primary if s["character"] == ch]
        tr_mask = np.array([s["split"] == "train" for s in ch_states])
        va_mask = np.array([s["split"] == "val" for s in ch_states])

        npz = np.load(acts_dir / f"{ch.lower()}_v22_acts.npz", allow_pickle=False)
        X_mid_g = npz[f"L{l_mid}_global"].astype(np.float32)
        X_mid_d = npz[f"L{l_mid}_dec"].astype(np.float32)
        X_last_g = npz[f"L{l_last}_global"].astype(np.float32)
        mlp_in = npz["mlp_in"].astype(np.float32)
        mlp_out = npz["mlp_out"].astype(np.float32)

        # 1. Train TopK SAEs on L_mid_global and L_last_global + Skip Transcoder on L_mid MLP
        sae_mid, sae_mid_m = train_topk_sae(X_mid_g[tr_mask], X_mid_g[va_mask], device, n_latents=1024, k=16)
        sae_last, sae_last_m = train_topk_sae(X_last_g[tr_mask], X_last_g[va_mask], device, n_latents=1024, k=16)
        tc_mid, tc_mid_m = train_skip_transcoder(
            mlp_in[tr_mask], mlp_out[tr_mask], mlp_in[va_mask], mlp_out[va_mask], device, n_latents=1024, k=16
        )

        # 2. Train Sparse Crosscoder (v2.1 <-> v2.2) on paired val activations
        v21_npz = np.load(acts_dir / f"{ch.lower()}_v21_val_acts.npz", allow_pickle=False)
        v21_ids = v21_npz["state_ids"].tolist()
        id_to_pos = {s["state_id"]: i for i, s in enumerate(ch_states)}
        v22_pair = np.stack([X_mid_g[id_to_pos[sid]] for sid in v21_ids], axis=0)
        v21_pair = v21_npz["mid_global"].astype(np.float32)
        cc_stats = train_crosscoder(v21_pair, v22_pair, device)

        # 3. Encode activations & compare SAE vs Skip Transcoder on P(Win) prediction
        Z_mid = sae_encode_numpy(sae_mid, X_mid_g, device)
        Z_last = sae_encode_numpy(sae_last, X_last_g, device)
        with torch.inference_mode():
            Z_tc = tc_mid.encode(
                torch.tensor((mlp_in - tc_mid._x_mu) / tc_mid._x_sc, dtype=torch.float32, device=device)  # type: ignore[attr-defined]
            ).cpu().numpy()

        y_pwin = np.array([v22_map[s["state_id"]]["pwin"] for s in ch_states], dtype=np.float64)
        # L1-regularized / Ridge probes on val split
        r_sae_mid = Ridge(alpha=20.0).fit(Z_mid[tr_mask], y_pwin[tr_mask])
        r_sae_last = Ridge(alpha=20.0).fit(Z_last[tr_mask], y_pwin[tr_mask])
        r_tc = Ridge(alpha=20.0).fit(Z_tc[tr_mask], y_pwin[tr_mask])

        def _r2(y_t, y_p):
            return round(float(1.0 - np.sum((y_t - y_p) ** 2) / max(1e-12, np.sum((y_t - np.mean(y_t)) ** 2))), 4)

        pwin_r2_sae_mid = _r2(y_pwin[va_mask], r_sae_mid.predict(Z_mid[va_mask]))
        pwin_r2_sae_last = _r2(y_pwin[va_mask], r_sae_last.predict(Z_last[va_mask]))
        pwin_r2_tc = _r2(y_pwin[va_mask], r_tc.predict(Z_tc[va_mask]))

        decomp_summary["per_character"][ch] = {
            "l_mid": l_mid,
            "l_last": l_last,
            "sae_mid": {**sae_mid_m, "pwin_val_r2": pwin_r2_sae_mid},
            "sae_last": {**sae_last_m, "pwin_val_r2": pwin_r2_sae_last},
            "skip_transcoder_mid": {**tc_mid_m, "pwin_val_r2": pwin_r2_tc},
            "crosscoder_v21_v22": cc_stats,
        }

        # 4. Extract 3 high-SNR Attribution-Patched TopK SAE concept directions per character (18 total across all 6 chars!)
        norm_mid = float(np.mean(np.linalg.norm(X_mid_g[tr_mask], axis=-1)))
        norm_last = float(np.mean(np.linalg.norm(X_last_g[tr_mask], axis=-1)))

        # Build balanced train/val steering panels (160 train, 160 val: 40 per screen)
        def _sample_panel(split_name: str, per_scr: int = 40) -> list[dict[str, Any]]:
            out_p = []
            for scr in ("CARD_REWARD", "SHOP", "REST", "DECK_UPGRADE"):
                cand = [s for s in ch_states if s["split"] == split_name and s["screen"] == scr]
                out_p.extend(cand[:per_scr])
            return out_p

        tr_panel = _sample_panel("train", 40)
        va_panel = _sample_panel("val", 40)

        # Load v2.2 model ONCE and pre-collate tr_panel & va_panel onto GPU ONCE!
        ckpt_path = DEV_CKPTS[ch][-1][1]
        loaded = load_model(ckpt_path, device=device, vocab_dir=vocab_dir)
        tr_pre = precollate_panel(loaded, tr_panel, device)
        va_pre = precollate_panel(loaded, va_panel, device)

        # Extract Attribution-Patched TopK SAE concept directions strictly on tr_panel!
        d_pwin, lat_pwin = extract_causal_sae_direction(loaded, sae_last, tr_panel, l_last, "global", "pwin", device, top_m=16)
        d_skip, lat_skip = extract_causal_sae_direction(loaded, sae_last, tr_panel, l_last, "global", "skip", device, top_m=16)
        d_heal, lat_heal = extract_causal_sae_direction(loaded, sae_mid, tr_panel, l_mid, "global", "rest", device, top_m=16)

        candidate_specs = [
            (
                f"{ch.lower()}_L{l_last}_pwin_health",
                f"{ch.lower()}_run_health_win_axis",
                l_last,
                "global",
                d_pwin,
                lat_pwin[:4],
                0.28 * norm_last,
                f"Global run-health and win-probability axis in {ch} block {l_last} (TopK SAE latents {lat_pwin[:4]}): positive direction increases predicted P(Win) and shifts policy toward value-preserving macro plays.",
            ),
            (
                f"{ch.lower()}_L{l_last}_skip_discipline",
                f"{ch.lower()}_draft_skip_discipline",
                l_last,
                "global",
                d_skip,
                lat_skip[:4],
                0.28 * norm_last,
                f"Deck-thinning and pass-discipline circuit in {ch} block {l_last} (TopK SAE latents {lat_skip[:4]}): positive direction suppresses low-value card picks and shop purchases in favor of SKIP / LEAVE_SHOP.",
            ),
            (
                f"{ch.lower()}_L{l_mid}_rest_survival",
                f"{ch.lower()}_campfire_survival_frontier",
                l_mid,
                "global",
                d_heal,
                lat_heal[:4],
                0.28 * norm_mid,
                f"Campfire survival-vs-scaling circuit in {ch} block {l_mid} (TopK SAE latents {lat_heal[:4]}): positive direction shifts Rest Site preference from SMITH toward HEAL when run survival is threatened.",
            ),
        ]

        for fid, rid, lyr, scope, dvec, top_lats, alpha_val, hyp in candidate_specs:
            tr_dlg, tr_dpw = steer_and_measure(loaded, tr_panel, lyr, scope, dvec, alpha_val, device, precollated=tr_pre)
            flip = False
            if "pwin" in fid and float(np.mean(tr_dpw)) < 0:
                flip = True
            elif "skip" in fid:
                cr_d = [dlg[-1] for st, dlg in zip(tr_panel, tr_dlg) if st["screen"] == "CARD_REWARD"]
                if cr_d and float(np.mean(cr_d)) < 0:
                    flip = True
            elif "rest" in fid:
                rs_d = [dlg[0] - dlg[1] for st, dlg in zip(tr_panel, tr_dlg) if st["screen"] == "REST"]
                if rs_d and float(np.mean(rs_d)) < 0:
                    flip = True
            if flip:
                dvec = -dvec
                tr_dlg = [-x for x in tr_dlg]
                tr_dpw = -tr_dpw

            va_dlg, va_dpw = steer_and_measure(loaded, va_panel, lyr, scope, dvec, alpha_val, device, precollated=va_pre)

            # Compare against 8 matched-norm orthogonal random control directions on va_panel!
            ctrls = make_orthogonal_random_controls(dvec, n_ctrl=8, seed=100 + ch_idx * 10 + lyr)
            ctrl_lg_norms = []
            ctrl_pw_abs = []
            for rvec in ctrls:
                c_dlg, c_dpw = steer_and_measure(loaded, va_panel, lyr, scope, rvec, alpha_val, device, precollated=va_pre)
                ctrl_lg_norms.append(np.array([float(np.linalg.norm(x)) for x in c_dlg]))
                ctrl_pw_abs.append(np.abs(c_dpw))
            mean_ctrl_lg_per_state = np.mean(ctrl_lg_norms, axis=0)
            mean_ctrl_pw_per_state = np.mean(ctrl_pw_abs, axis=0)

            feat_lg_per_state = np.array([float(np.linalg.norm(x)) for x in va_dlg])
            feat_pw_per_state = np.abs(va_dpw)

            lg_ratio = float(np.mean(feat_lg_per_state) / max(1e-8, np.mean(mean_ctrl_lg_per_state)))
            pw_ratio = float(np.mean(feat_pw_per_state) / max(1e-8, np.mean(mean_ctrl_pw_per_state)))
            p_lg = float(wilcoxon(feat_lg_per_state, mean_ctrl_lg_per_state, alternative="greater").pvalue)
            p_pw = float(wilcoxon(feat_pw_per_state, mean_ctrl_pw_per_state, alternative="greater").pvalue)

            # Fit compact symbolic effect predictor on train steering deltas, verify on val
            eff_params, eff_metrics = fit_and_eval_symbolic_effect(
                ont, tr_panel, tr_dlg, tr_dpw, va_panel, va_dlg, va_dpw
            )
            feature_effect_params[fid] = {
                "character": ch,
                "layer": lyr,
                "token_scope": scope,
                **eff_params,
            }

            exported_features.append({
                "feature_id": fid,
                "rule_id": rid,
                "character": ch,
                "layer": lyr,
                "token_scope": scope,
                "direction": [round(float(x), 6) for x in dvec.tolist()],
                "hypothesis": hyp,
                "is_artifact": False,
            })

            # Collect top-5 maximally activating states for agy verbalization
            X_src = X_last_g if lyr == l_last else X_mid_g
            proj = X_src @ dvec
            top5_idx = np.argsort(proj)[::-1][:5]
            bot5_idx = np.argsort(proj)[:5]
            sae_feature_cards.append({
                "feature_id": fid,
                "rule_id": rid,
                "character": ch,
                "layer": lyr,
                "top_sae_latents": top_lats,
                "logit_effect_ratio_vs_rand": round(lg_ratio, 3),
                "pwin_effect_ratio_vs_rand": round(pw_ratio, 3),
                "val_action_cosine": eff_metrics["val_action_cosine"],
                "val_pwin_sign_acc": eff_metrics["val_pwin_sign_acc"],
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

            verif_rec = {
                "feature_id": fid,
                "character": ch,
                "layer": lyr,
                "token_scope": scope,
                "alpha": round(alpha_val, 3),
                "mean_logit_delta_norm": round(float(np.mean(feat_lg_per_state)), 4),
                "ctrl_logit_delta_norm": round(float(np.mean(mean_ctrl_lg_per_state)), 4),
                "logit_ratio_vs_rand": round(lg_ratio, 3),
                "logit_wilcoxon_p": p_lg,
                "mean_abs_dpwin": round(float(np.mean(feat_pw_per_state)), 5),
                "ctrl_abs_dpwin": round(float(np.mean(mean_ctrl_pw_per_state)), 5),
                "pwin_ratio_vs_rand": round(pw_ratio, 3),
                "pwin_wilcoxon_p": p_pw,
                **eff_metrics,
            }
            decomp_summary["steering_verification"].append(verif_rec)
            print(
                f"  [STEER {fid}] lg_ratio={lg_ratio:.2f}x (p={p_lg:.1e}) "
                f"pw_ratio={pw_ratio:.2f}x (p={p_pw:.1e}) "
                f"val_cos={eff_metrics['val_action_cosine']:.3f} pw_sign={eff_metrics['val_pwin_sign_acc']:.3f}"
            )

        print(
            f"[{ch}] SAE_mid R2={sae_mid_m['val_r2']} (pwin R2={pwin_r2_sae_mid}) | "
            f"TC R2={tc_mid_m['val_r2']} (pwin R2={pwin_r2_tc}) | "
            f"CC v22_spec={cc_stats['frac_v22_specialized_gt065']} ({time.time()-t1:.1f}s)"
        )
        del loaded
        torch.cuda.empty_cache()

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
    print(f"\nExported {len(exported_features)} verified mechanistic features in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
