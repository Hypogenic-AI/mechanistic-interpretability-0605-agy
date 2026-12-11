"""Generate publication-grade scientific figures (dual vector PDF + 300 dpi PNG + JSON data).

Strictly adheres to `.agents/skills/scientific-figures/SKILL.md`:
  - Okabe-Ito colorblind-safe palette with grayscale-safe markers/linestyles/hatches
  - Large readable typography (17pt axis labels, 15pt ticks & legends, >=13pt annotations)
  - Full 4-sided box frames (#222222, lw=1.2), subtle dashed gridlines behind data
  - No in-figure titles (captions in REPORT.md explain each figure)
  - TrueType PDF embedding (`pdf.fonttype = 42`, `ps.fonttype = 42`) and 300 dpi PNG
  - Every figure's structured underlying data exported to `figures/data/<name>.json`
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_WS = Path(__file__).resolve().parent.parent
_RES = _WS / "results"
_GEN = _WS / "datasets" / "generated"
_FIG = _WS / "figures"
_DATA = _FIG / "data"

OKABE = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "orange": "#E69F00",
    "skyblue": "#56B4E9",
    "gray": "#4D4D4D",
}


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "axes.edgecolor": "#222222",
        "axes.linewidth": 1.2,
        "axes.labelcolor": "#111111",
        "axes.labelsize": 17,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "xtick.color": "#111111",
        "ytick.color": "#111111",
        "legend.fontsize": 14,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CCCCCC",
        "legend.framealpha": 0.92,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def style_ax(ax: plt.Axes, grid_axis: str = "both") -> None:
    for spine in ("top", "right", "bottom", "left"):
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color("#222222")
        ax.spines[spine].set_linewidth(1.2)
    ax.set_axisbelow(True)
    ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.7, alpha=0.35, color="#999999")


def save_dual(fig: plt.Figure, stem: str, payload: dict[str, Any]) -> None:
    _FIG.mkdir(parents=True, exist_ok=True)
    _DATA.mkdir(parents=True, exist_ok=True)
    (_DATA / f"{stem}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    fig.savefig(_FIG / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(_FIG / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved figures/{stem}.{{pdf,png}} and figures/data/{stem}.json")


def fig1_autoresearch_progression(harv: dict[str, Any], auto: dict[str, Any]) -> None:
    iters = auto["iterations"]
    xs = [x["iteration"] for x in iters]
    ci_acc = [100.0 * x["test"]["counterintuitive_top1_acc"] for x in iters]
    ov_acc = [100.0 * x["test"]["overall_top1_acc"] for x in iters]
    ci_kl = [x["test"]["counterintuitive_kl"] for x in iters]
    ov_kl = [x["test"]["overall_kl"] for x in iters]

    b_ci = harv["baselines_test_counterintuitive"]
    b_ov = harv["baselines_test_overall"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0))

    # Left panel: Top-1 Agreement (%)
    ax1.plot(xs, ov_acc, color=OKABE["green"], lw=2.6, ls="--", marker="s", ms=9.5, mec="white", mew=1.0, label="Non-Neural Advisor (Overall)")
    ax1.plot(xs, ci_acc, color=OKABE["blue"], lw=2.8, ls="-", marker="o", ms=9.5, mec="white", mew=1.0, label="Non-Neural Advisor (Counter-Intuitive)")
    ax1.axhline(100.0 * b_ci["handcrafted_additive_pr20"]["top1_acc"], color=OKABE["orange"], lw=2.0, ls="-.", label="Hand-Crafted Additive PR#20 (CI)")
    ax1.axhline(100.0 * b_ci["unconditional_prior"]["top1_acc"], color=OKABE["purple"], lw=2.0, ls=":", label="Unconditional Card Prior (CI)")
    ax1.axhline(100.0 * b_ov["static_heuristic"]["top1_acc"], color=OKABE["vermilion"], lw=1.8, ls="--", label="Static Human Heuristic (Overall)")
    ax1.set_xlabel("AutoResearch Iteration")
    ax1.set_ylabel("Held-Out Top-1 Agreement (%)")
    ax1.set_xticks(xs)
    ax1.set_ylim(0, 102)
    style_ax(ax1, "both")
    ax1.legend(loc="lower right")

    # Right panel: KL Divergence (nats)
    ax2.plot(xs, ci_kl, color=OKABE["blue"], lw=2.8, ls="-", marker="o", ms=9.5, mec="white", mew=1.0, label="Non-Neural Advisor (Counter-Intuitive)")
    ax2.plot(xs, ov_kl, color=OKABE["green"], lw=2.6, ls="--", marker="s", ms=9.5, mec="white", mew=1.0, label="Non-Neural Advisor (Overall)")
    ax2.axhline(b_ci["handcrafted_additive_pr20"]["kl"], color=OKABE["orange"], lw=2.0, ls="-.", label="Hand-Crafted Additive PR#20 (CI)")
    ax2.axhline(b_ci["unconditional_prior"]["kl"], color=OKABE["purple"], lw=2.0, ls=":", label="Unconditional Card Prior (CI)")
    ax2.axhline(b_ci["static_heuristic"]["kl"], color=OKABE["vermilion"], lw=1.8, ls="--", label="Static Human Heuristic (CI)")
    ax2.set_xlabel("AutoResearch Iteration")
    ax2.set_ylabel("Held-Out KL Divergence (nats)")
    ax2.set_xticks(xs)
    ax2.set_ylim(0, max(b_ci["static_heuristic"]["kl"] * 1.12, max(ci_kl) * 1.2))
    style_ax(ax2, "both")
    ax2.legend(loc="upper right")

    fig.tight_layout(w_pad=2.4)
    save_dual(fig, "fig1_autoresearch_progression", {
        "iterations": xs,
        "ci_top1_acc_pct": ci_acc,
        "overall_top1_acc_pct": ov_acc,
        "ci_kl_nats": ci_kl,
        "overall_kl_nats": ov_kl,
        "baselines_ci": b_ci,
        "baselines_overall": b_ov,
    })


def fig2_causal_steering_faithfulness(mech: dict[str, Any]) -> None:
    sv = mech.get("steering_verification_test") or mech["steering_verification"]
    cos_key = "test_action_cosine" if sv and "test_action_cosine" in sv[0] else "val_action_cosine"
    chars = ["SILENT", "IRONCLAD", "DEFECT", "REGENT", "NECROBINDER", "FOOL"]
    short = ["Silent", "Ironclad", "Defect", "Regent", "Necro", "Fool"]

    feat_norm = []
    ctrl_norm = []
    val_cos = []
    ratios = []
    for ch in chars:
        rows = [r for r in sv if r["character"] == ch]
        feat_norm.append(float(np.mean([r["mean_logit_delta_norm"] for r in rows])))
        ctrl_norm.append(float(np.mean([r["ctrl_logit_delta_norm"] for r in rows])))
        val_cos.append(float(np.mean([r[cos_key] for r in rows])))
        ratios.append(float(np.mean([r["logit_ratio_vs_rand"] for r in rows])))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2))
    x = np.arange(len(chars))
    w = 0.36

    ax1.bar(x - w / 2, feat_norm, width=w, color=OKABE["blue"], edgecolor="#222222", lw=1.1, hatch="///", label="Extracted Sparse SAE Concept")
    ax1.bar(x + w / 2, ctrl_norm, width=w, color=OKABE["vermilion"], edgecolor="#222222", lw=1.1, hatch="...", label="Orthogonal Random Control (8x)")
    for i, r in enumerate(ratios):
        ax1.text(x[i] - w / 2, feat_norm[i] + 0.03 * max(feat_norm), f"{r:.1f}x", ha="center", va="bottom", fontsize=13, fontweight="bold", color="#111111")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short)
    ax1.set_ylabel(r"Mean Steering Effect $\|\Delta \mathrm{logits}\|_2$")
    ax1.set_xlabel("SpireNet v2.2 Character Checkpoint")
    ax1.set_ylim(0, max(feat_norm) * 1.32)
    style_ax(ax1, "y")
    ax1.legend(loc="upper left")

    # Right panel: Held-out test directional alignment (cosine similarity) by concept role across characters
    has_v2_roles = any(r.get("role") == "policy_valuation" for r in sv)
    if has_v2_roles:
        ftypes = [
            ("policy_valuation", "Policy Valuation", OKABE["blue"], "///"),
            ("skip_discipline", "Draft / Shop Discipline", OKABE["green"], "\\\\\\"),
            ("survival_health", "Survival & Run-Health", OKABE["orange"], "..."),
        ]
    else:
        ftypes = [
            ("pwin_health", "Run-Health / P(Win)", OKABE["blue"], "///"),
            ("skip_discipline", "Draft / Shop Discipline", OKABE["green"], "\\\\\\"),
            ("rest_survival", "Campfire Survival", OKABE["orange"], "..."),
        ]
    w3 = 0.25
    for idx_t, (tag, lbl, col, ht) in enumerate(ftypes):
        vals = []
        for ch in chars:
            row = next((r for r in sv if r["character"] == ch and (r.get("role") == tag or tag in r["feature_id"])), None)
            vals.append(row[cos_key] if row else 0.0)
        ax2.bar(x + (idx_t - 1) * w3, vals, width=w3, color=col, edgecolor="#222222", lw=1.1, hatch=ht, label=lbl)
    ax2.axhline(0.0, color="#222222", lw=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short)
    ax2.set_ylabel("Held-Out Test Alignment (Cosine)")
    ax2.set_xlabel("SpireNet v2.2 Character Checkpoint")
    ax2.set_ylim(0.0, 1.24)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    style_ax(ax2, "y")
    ax2.legend(loc="upper center", ncol=2, fontsize=12.5)

    fig.tight_layout(w_pad=2.4)
    save_dual(fig, "fig2_causal_steering_faithfulness", {
        "characters": chars,
        "mean_feat_logit_delta_norm": feat_norm,
        "mean_ctrl_logit_delta_norm": ctrl_norm,
        "mean_effect_ratio": ratios,
        "mean_test_action_cosine": val_cos,
        "steering_verification": sv,
    })


def fig3_developmental_emergence(harv: dict[str, Any], auto: dict[str, Any]) -> None:
    dev = harv["dev_panel_summary"]
    probe_eval = auto["probe_classifier_test_eval"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0))

    # Left panel: A10 Win Rate vs Policy Agreement with v2.2 across generations (4 multi-gen chars)
    specs = [
        ("SILENT", "Silent (v1.1-v2.2)", OKABE["blue"], "-", "o"),
        ("IRONCLAD", "Ironclad (4M->v2.2)", OKABE["vermilion"], "--", "s"),
        ("DEFECT", "Defect (4M->12L)", OKABE["green"], "-.", "^"),
        ("FOOL", "Fool (v1.1-v2.2)", OKABE["purple"], ":", "D"),
    ]
    curve_data = {}
    for ch, lbl, col, ls, mk in specs:
        rows = dev[ch]
        wrs = [100.0 * r["a10_wr"] for r in rows]
        ags = [100.0 * r["agree_v22"] for r in rows]
        ax1.plot(wrs, ags, color=col, lw=2.6, ls=ls, marker=mk, ms=9.5, mec="white", mew=1.0, label=lbl)
        curve_data[ch] = {"a10_wr_pct": wrs, "agree_v22_pct": ags, "gens": [r["generation"] for r in rows]}
    ax1.set_xlabel("Checkpoint Ascension-10 Win Rate (%)")
    ax1.set_ylabel("Policy Agreement with v2.2 (%)")
    ax1.set_xlim(38, 99)
    ax1.set_ylim(55, 103)
    style_ax(ax1, "both")
    ax1.legend(loc="lower right")

    # Right panel: Screen-agnostic diagnostic probe generalization across all 8 screens (Test vs LOSO CV)
    test_by_scr = probe_eval["accuracy_by_screen"]
    loso_by_scr = probe_eval["loso_cv"]["accuracy_by_held_out_screen"]
    screen_order = [
        ("CARD_REWARD", "Card Reward"),
        ("SHOP", "Shop"),
        ("REST", "Rest Site"),
        ("DECK_UPGRADE", "Deck Upgrade"),
        ("DECK_REMOVAL", "Deck Removal"),
        ("DECK_TRANSFORM", "Deck Transform"),
        ("DOLLYS_MIRROR", "Dolly's Mirror"),
        ("DECK_ENCHANT", "Deck Enchant"),
    ]
    labels = [lbl for _, lbl in screen_order]
    vals_test = [100.0 * test_by_scr[k] for k, _ in screen_order]
    vals_loso = [100.0 * loso_by_scr[k] for k, _ in screen_order]
    y_pos = np.arange(len(screen_order))
    h_bar = 0.36
    ax2.barh(
        y_pos + h_bar / 2, vals_test, height=h_bar,
        color=OKABE["blue"], edgecolor="#222222", lw=1.1, hatch="///",
        label=f"Held-Out Test (F1={probe_eval['macro_f1']:.2f}, $\\rho$={probe_eval['emergence_spearman_rho']:.2f})",
    )
    ax2.barh(
        y_pos - h_bar / 2, vals_loso, height=h_bar,
        color=OKABE["orange"], edgecolor="#222222", lw=1.1, hatch="...",
        label=f"Leave-One-Screen-Out CV (F1={probe_eval['loso_cv']['macro_f1']:.2f})",
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=13)
    ax2.set_xlabel("Probe Classification Accuracy (%)")
    ax2.set_xlim(0, 118)
    ax2.set_ylim(-0.6, len(screen_order) + 0.9)
    for i, (vt, vl) in enumerate(zip(vals_test, vals_loso)):
        ax2.text(vt + 1.2, y_pos[i] + h_bar / 2, f"{vt:.0f}%", va="center", ha="left", fontsize=12, color="#111111")
        ax2.text(vl + 1.2, y_pos[i] - h_bar / 2, f"{vl:.0f}%", va="center", ha="left", fontsize=12, color="#4D4D4D")
    style_ax(ax2, "x")
    ax2.legend(loc="upper left", fontsize=12.5)

    fig.tight_layout(w_pad=2.6)
    save_dual(fig, "fig3_developmental_emergence", {
        "developmental_curves": curve_data,
        "probe_classifier_eval": probe_eval,
        "screen_order": [k for k, _ in screen_order],
        "test_acc_pct_by_screen": vals_test,
        "loso_acc_pct_by_screen": vals_loso,
    })


def fig4_embedding_and_attention_map(harv: dict[str, Any], rb: dict[str, Any]) -> None:
    # Left panel: Silent v2.2 card embedding 2D PCA map colored by SpireNet distilled tier
    vdata = json.loads((_WS / "code/spire-advisor/vocab/vocab.json").read_text(encoding="utf-8"))
    c_idx = {nm: i for i, nm in enumerate(vdata["categories"]["card"]["entries"])}
    emb = np.load(_GEN / "embeddings" / "silent_v22_embs.npz")["card"]
    s_tiers = rb["card_tiers"]["SILENT"]
    cnames = [c for c in s_tiers if c in c_idx]
    X = np.stack([emb[c_idx[c]] for c in cnames], axis=0).astype(np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    Z = Xc @ Vt[:2].T
    vals = np.array([s_tiers[c] for c in cnames], dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2))
    sc = ax1.scatter(Z[:, 0], Z[:, 1], c=vals, cmap="coolwarm", s=75, edgecolors="#222222", linewidths=0.7, vmin=-2.0, vmax=2.0)
    cb = fig.colorbar(sc, ax=ax1, pad=0.02)
    cb.set_label("SpireNet Card Tier Residual (log-odds)", fontsize=14)
    cb.ax.tick_params(labelsize=13)

    # Annotate top-3 highest, bottom-3 lowest, and ACCURACY if present
    order = np.argsort(vals)
    picks = list(order[:3]) + list(order[-3:])
    if "ACCURACY" in cnames and cnames.index("ACCURACY") not in picks:
        picks.append(cnames.index("ACCURACY"))
    for idx in picks:
        ax1.annotate(
            cnames[idx].replace("_", " ").title(),
            (Z[idx, 0], Z[idx, 1]),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=12,
            color="#111111",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#AAAAAA", alpha=0.85),
        )
    ax1.set_xlabel("Card Embedding PC1")
    ax1.set_ylabel("Card Embedding PC2")
    style_ax(ax1, "both")

    # Right panel: Cross-entity attention head focus (GLOBAL query -> entity buckets) in Silent block 5
    ap = harv["attn_profiles"]["SILENT"]
    mat = np.array(ap["query_global_and_decision"][0], dtype=np.float64)  # (8 heads, 6 buckets)
    buckets = ap["entity_buckets"][:5]  # GLOBAL, DECISION, CARD, RELIC, OPTION
    mat5 = mat[:, :5]
    im = ax2.imshow(mat5, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=float(np.max(mat5)))
    ax2.set_xticks(np.arange(len(buckets)))
    ax2.set_xticklabels(buckets, fontsize=13)
    ax2.set_yticks(np.arange(mat5.shape[0]))
    ax2.set_yticklabels([f"Head {h}" for h in range(mat5.shape[0])], fontsize=13)
    ax2.set_xlabel("Key Entity Token Type")
    ax2.set_ylabel("Block 5 Attention Head (GLOBAL Query)")
    for r in range(mat5.shape[0]):
        for c in range(mat5.shape[1]):
            v = mat5[r, c]
            txt_col = "white" if v > 0.55 * float(np.max(mat5)) else "#111111"
            ax2.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=12, color=txt_col)
    cb2 = fig.colorbar(im, ax=ax2, pad=0.02)
    cb2.set_label("Mean Attention Weight", fontsize=14)
    cb2.ax.tick_params(labelsize=13)
    for spine in ("top", "right", "bottom", "left"):
        ax2.spines[spine].set_visible(True)
        ax2.spines[spine].set_color("#222222")
        ax2.spines[spine].set_linewidth(1.2)

    fig.tight_layout(w_pad=2.4)
    save_dual(fig, "fig4_embedding_and_attention_map", {
        "silent_cards": cnames,
        "pc1": [round(float(x), 4) for x in Z[:, 0]],
        "pc2": [round(float(x), 4) for x in Z[:, 1]],
        "spirenet_card_tier": [round(float(x), 4) for x in vals],
        "silent_block5_attn_global": mat5.tolist(),
        "entity_buckets": buckets,
    })


def fig5_case_study_patching(cases_obj: dict[str, Any]) -> None:
    # Refresh non_neural_scores on case studies using the current upgraded advisor if state_id matches
    if str(_WS / "src") not in sys.path:
        sys.path.insert(0, str(_WS / "src"))
    import non_neural_advisor as nna

    nna._LOADED = False
    nna._ensure_loaded()
    prim_path = _GEN / "primary_states.json"
    prim_by_id = (
        {s["state_id"]: s for s in json.loads(prim_path.read_text(encoding="utf-8"))}
        if prim_path.exists()
        else {}
    )
    cases = cases_obj["case_studies"]
    for cs in cases:
        st = prim_by_id.get(cs.get("state_id", ""))
        if st is not None:
            pred = nna.predict(st)
            cs["non_neural_scores"] = [round(float(x), 4) for x in pred["action_scores"]]
            cs["non_neural_pwin"] = round(float(pred["predicted_pwin"]), 4)
    # Pick 2 diverse cases where steering flipped action (or largest steering effect)
    picked = sorted(cases, key=lambda c: (c["mechanistic_feature"]["action_flipped_under_steering"], c["mechanistic_feature"]["effect_ratio_vs_ctrl"]), reverse=True)[:2]

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2))
    payload_cases = []
    for ax, cs in zip(axes, picked):
        acts = cs["actions"]
        labels = []
        for a in acts:
            t = a["type"]
            if "card" in a:
                labels.append(a["card"].replace("_", "\n")[:14])
            elif "relic" in a:
                labels.append(a["relic"].replace("_", "\n")[:14])
            else:
                labels.append(t.replace("_", "\n"))
        p_v22 = np.array(cs["v22_probs"]) * 100.0
        # Softmax of static & non-neural scores for probability comparison
        def _sm(sc):
            arr = np.array(sc, dtype=np.float64)
            ex = np.exp(arr - np.max(arr))
            return 100.0 * ex / np.sum(ex)
        p_stat = _sm(cs["static_scores"])
        p_nn = _sm(cs["non_neural_scores"])

        x = np.arange(len(labels))
        w = 0.26
        ax.bar(x - w, p_v22, width=w, color=OKABE["blue"], edgecolor="#222222", lw=1.1, hatch="///", label="SpireNet v2.2")
        ax.bar(x, p_nn, width=w, color=OKABE["green"], edgecolor="#222222", lw=1.1, hatch="\\\\\\", label="Non-Neural Advisor")
        ax.bar(x + w, p_stat, width=w, color=OKABE["vermilion"], edgecolor="#222222", lw=1.1, hatch="...", label="Static Human Heuristic")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10.5)
        ax.set_ylabel("Action Probability (%)")
        ax.set_xlabel(f"{cs['character']} {cs['screen']} (Act {cs['act']}, Fl {cs['floor']}, HP {cs['hp']}/{cs['max_hp']})")
        ax.set_ylim(0, 118)
        style_ax(ax, "y")
        mf = cs["mechanistic_feature"]
        is_right = (ax is axes[1])
        ax.text(
            0.97 if is_right else 0.03, 0.94,
            f"Steer {mf['feature_id'].split('_', 2)[-1]}: {mf['effect_ratio_vs_ctrl']:.1f}x ctrl",
            transform=ax.transAxes, fontsize=13, va="top", ha="right" if is_right else "left",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#BBBBBB", alpha=0.92),
        )
        payload_cases.append({
            "case_id": cs["case_id"],
            "labels": labels,
            "v22_probs_pct": [round(float(v), 2) for v in p_v22],
            "non_neural_probs_pct": [round(float(v), 2) for v in p_nn],
            "static_probs_pct": [round(float(v), 2) for v in p_stat],
            "effect_ratio_vs_ctrl": mf["effect_ratio_vs_ctrl"],
        })
    axes[0].legend(loc="upper right")
    fig.tight_layout(w_pad=2.4)
    save_dual(fig, "fig5_case_study_patching", {"cases": payload_cases})


def main() -> None:
    setup_style()
    harv = json.loads((_RES / "harvest_and_baselines.json").read_text(encoding="utf-8"))
    mech = json.loads((_RES / "mechanistic_decomp_summary.json").read_text(encoding="utf-8"))
    auto = json.loads((_RES / "autoresearch_iterations.json").read_text(encoding="utf-8"))
    rb = json.loads((_RES / "rulebook.json").read_text(encoding="utf-8"))
    cases = json.loads((_RES / "concrete_case_studies.json").read_text(encoding="utf-8"))

    fig1_autoresearch_progression(harv, auto)
    fig2_causal_steering_faithfulness(mech)
    fig3_developmental_emergence(harv, auto)
    fig4_embedding_and_attention_map(harv, rb)
    fig5_case_study_patching(cases)
    print("All 5 publication-grade figures generated successfully!")


if __name__ == "__main__":
    main()
