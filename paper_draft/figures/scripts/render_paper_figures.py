#!/usr/bin/env python3
"""Render all publication-ready scientific figures for the paper from JSON data.

Strictly follows .agents/skills/scientific-figures/SKILL.md:
- Reads exclusively from paper_draft/figures/data/*.json
- Okabe-Ito colorblind-safe palette with grayscale-safe markers/linestyles/hatches
- Full 4-sided box frames (#222222, lw=1.2), subtle dashed gridlines behind data
- Large readable sans-serif typography (16-17 pt labels, 14 pt ticks, 13-14 pt legend)
- Zero in-figure titles (captions explain each figure and panel)
- Dual export: vector PDF (fonttype 42) + 300 dpi PNG
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUT_DIR = Path(__file__).resolve().parent.parent

# Okabe-Ito palette
C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_AMBER = "#E69F00"
C_SKY = "#56B4E9"
C_DARK = "#4D4D4D"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "text.color": "#111111",
        "axes.labelcolor": "#111111",
        "xtick.color": "#111111",
        "ytick.color": "#111111",
        "axes.edgecolor": "#222222",
        "axes.linewidth": 1.2,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "axes.labelsize": 16.5,
        "xtick.labelsize": 14.0,
        "ytick.labelsize": 14.0,
        "legend.fontsize": 13.0,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CCCCCC",
        "legend.framealpha": 0.94,
    }
)


def style_axes(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.set_axisbelow(True)
    ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.7, alpha=0.35, color="#999999")
    for spine in ("top", "right", "bottom", "left"):
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color("#222222")
        ax.spines[spine].set_linewidth(1.2)
    ax.tick_params(direction="out", length=4.5, width=1.1)


def save_fig(fig: plt.Figure, stem: str) -> None:
    for ext in ("pdf", "png"):
        out = OUT_DIR / f"{stem}.{ext}"
        kwargs = {"bbox_inches": "tight", "pad_inches": 0.08}
        if ext == "png":
            kwargs["dpi"] = 300
        fig.savefig(out, **kwargs)
    plt.close(fig)
    print(f"Rendered {stem}.pdf and {stem}.png")


def render_fig1() -> None:
    d = json.loads((DATA_DIR / "fig1_autoresearch_progression.json").read_text())
    iters = np.array(d["iterations"])
    ci_acc = np.array(d["ci_top1_acc_pct"])
    ov_acc = np.array(d["overall_top1_acc_pct"])
    ci_kl = np.array(d["ci_kl_nats"])
    ov_kl = np.array(d["overall_kl_nats"])

    b_ci = d["baselines_ci"]
    b_ov = d["baselines_overall"]

    # Panel (a): Top-1 Agreement
    fig, ax = plt.subplots(figsize=(5.4, 4.1))
    ax.plot(
        iters, ci_acc, color=C_BLUE, linestyle="-", linewidth=2.6,
        marker="o", markersize=9.5, markeredgecolor="white", markeredgewidth=1.0,
        label="Ours (CI Subset)",
    )
    ax.plot(
        iters, ov_acc, color=C_GREEN, linestyle="--", linewidth=2.6,
        marker="s", markersize=9.0, markeredgecolor="white", markeredgewidth=1.0,
        label="Ours (Overall)",
    )
    ax.axhline(
        b_ci["unconditional_prior"]["top1_acc"] * 100.0,
        color=C_AMBER, linestyle="-.", linewidth=2.0,
        label=f"Card Prior (CI: {b_ci['unconditional_prior']['top1_acc']*100:.1f}%)",
    )
    ax.axhline(
        b_ci["handcrafted_additive_pr20"]["top1_acc"] * 100.0,
        color=C_VERM, linestyle=":", linewidth=2.2,
        label=f"Additive Reg. (CI: {b_ci['handcrafted_additive_pr20']['top1_acc']*100:.1f}%)",
    )
    ax.axhline(
        b_ov["static_heuristic"]["top1_acc"] * 100.0,
        color=C_DARK, linestyle=(0, (5, 2, 1, 2)), linewidth=1.8,
        label=f"Static Heur. (All: {b_ov['static_heuristic']['top1_acc']*100:.1f}%)",
    )
    ax.set_xlabel("AutoResearch Iteration")
    ax.set_ylabel("Top-1 Agreement (%)")
    ax.set_xticks(iters)
    ax.set_xlim(0.8, 5.25)
    ax.set_ylim(0, 88)
    style_axes(ax, "both")
    ax.legend(loc="lower right", handlelength=2.2, borderpad=0.45, labelspacing=0.3)
    save_fig(fig, "fig1a_top1_acc")

    # Panel (b): KL Divergence
    fig, ax = plt.subplots(figsize=(5.4, 4.1))
    ax.plot(
        iters, ci_kl, color=C_BLUE, linestyle="-", linewidth=2.6,
        marker="o", markersize=9.5, markeredgecolor="white", markeredgewidth=1.0,
        label="Ours (CI Subset)",
    )
    ax.plot(
        iters, ov_kl, color=C_GREEN, linestyle="--", linewidth=2.6,
        marker="s", markersize=9.0, markeredgecolor="white", markeredgewidth=1.0,
        label="Ours (Overall)",
    )
    ax.axhline(
        b_ci["static_heuristic"]["kl"],
        color=C_DARK, linestyle=(0, (5, 2, 1, 2)), linewidth=1.9,
        label=f"Static Heur. (CI: {b_ci['static_heuristic']['kl']:.2f})",
    )
    ax.axhline(
        b_ci["handcrafted_additive_pr20"]["kl"],
        color=C_VERM, linestyle=":", linewidth=2.2,
        label=f"Additive Reg. (CI: {b_ci['handcrafted_additive_pr20']['kl']:.2f})",
    )
    ax.axhline(
        b_ci["unconditional_prior"]["kl"],
        color=C_AMBER, linestyle="-.", linewidth=2.0,
        label=f"Card Prior (CI: {b_ci['unconditional_prior']['kl']:.2f})",
    )
    ax.set_xlabel("AutoResearch Iteration")
    ax.set_ylabel("Policy KL Divergence (nats)")
    ax.set_xticks(iters)
    ax.set_xlim(0.8, 5.25)
    ax.set_ylim(0.20, 1.72)
    style_axes(ax, "both")
    ax.legend(loc="upper right", handlelength=2.2, borderpad=0.45, labelspacing=0.3)
    save_fig(fig, "fig1b_kl_div")


def render_fig2() -> None:
    d = json.loads((DATA_DIR / "fig2_causal_steering_faithfulness.json").read_text())
    chars = d["characters"]
    short = {"SILENT": "SIL", "IRONCLAD": "IC", "DEFECT": "DEF", "REGENT": "REG", "NECROBINDER": "NEC", "FOOL": "FOOL"}
    xlabels = [short[c] for c in chars]
    x = np.arange(len(chars))

    feat_norm = np.array(d["mean_feat_logit_delta_norm"])
    ctrl_norm = np.array(d["mean_ctrl_logit_delta_norm"])
    ratios = np.array(d["mean_effect_ratio"])

    # Panel (a): Live Steering Effect Norm vs Orthogonal Controls
    fig, ax = plt.subplots(figsize=(5.4, 4.1))
    w = 0.37
    ax.bar(
        x - w / 2, feat_norm, width=w, color=C_BLUE, edgecolor="#222222",
        linewidth=1.1, hatch="///", label="Extracted SAE Concept",
    )
    ax.bar(
        x + w / 2, ctrl_norm, width=w, color=C_VERM, edgecolor="#222222",
        linewidth=1.1, hatch="...", label="8x Ortho. Random Ctrl",
    )
    for i, (fn, r) in enumerate(zip(feat_norm, ratios)):
        ax.text(
            x[i] - w / 2, fn + 0.035, f"{r:.1f}x",
            ha="center", va="bottom", fontsize=12.5, fontweight="bold", color="#111111",
        )
    ax.set_xlabel("Character")
    ax.set_ylabel(r"Mean Logit Shift $\|\Delta \mathbf{z}\|_2$")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylim(0, 1.80)
    style_axes(ax, "y")
    ax.legend(loc="upper center", ncol=1, borderpad=0.4, labelspacing=0.3)
    save_fig(fig, "fig2a_steering_snr")

    # Panel (b): Held-Out Test Action-Delta Cosine Alignment by Concept Family
    sv = d["steering_verification"]
    roles = ["policy_valuation", "skip_discipline", "survival_health"]
    role_labels = ["Policy Val.", "Skip/Shop Disc.", "Survival/Health"]
    role_colors = [C_BLUE, C_GREEN, C_AMBER]
    role_hatches = ["", "///", "..."]

    vals = {r: [] for r in roles}
    for ch in chars:
        for r in roles:
            matches = [item["test_action_cosine"] for item in sv if item["character"] == ch and item["role"] == r]
            vals[r].append(matches[0])

    all_cos = [item["test_action_cosine"] for item in sv]
    mean_cos = float(np.mean(all_cos))

    fig, ax = plt.subplots(figsize=(5.4, 4.1))
    w = 0.25
    offsets = [-w, 0.0, w]
    for r, lbl, col, h, off in zip(roles, role_labels, role_colors, role_hatches, offsets):
        ax.bar(
            x + off, vals[r], width=w, color=col, edgecolor="#222222",
            linewidth=1.1, hatch=h, label=lbl,
        )
    ax.axhline(
        mean_cos, color=C_DARK, linestyle="--", linewidth=2.0,
        label=f"Mean ({mean_cos:.3f})",
    )
    ax.set_xlabel("Character")
    ax.set_ylabel("Test Action-Delta Cosine")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylim(0.0, 1.24)
    style_axes(ax, "y")
    ax.legend(loc="upper center", ncol=2, columnspacing=0.9, handlelength=1.6, borderpad=0.35, fontsize=11.8)
    save_fig(fig, "fig2b_steering_cosine")


def render_fig3() -> None:
    d = json.loads((DATA_DIR / "fig3_developmental_emergence.json").read_text())
    dev = d["developmental_curves"]

    # Panel (a): Developmental Emergence Trajectories
    fig, ax = plt.subplots(figsize=(5.4, 4.1))
    styles = [
        ("SILENT", "Silent", C_BLUE, "-", "o"),
        ("IRONCLAD", "Ironclad", C_VERM, "--", "s"),
        ("DEFECT", "Defect", C_GREEN, "-.", "^"),
        ("FOOL", "Fool", C_PURPLE, ":", "D"),
    ]
    for key, label, col, ls, mk in styles:
        ax.plot(
            dev[key]["a10_wr_pct"], dev[key]["agree_v22_pct"],
            color=col, linestyle=ls, linewidth=2.6,
            marker=mk, markersize=9.5, markeredgecolor="white", markeredgewidth=1.0,
            label=label,
        )
    ax.set_xlabel("Checkpoint Ascension-10 Win Rate (%)")
    ax.set_ylabel("Policy Agreement with v2.2 (%)")
    ax.set_xlim(38, 100)
    ax.set_ylim(55, 104)
    style_axes(ax, "both")
    ax.legend(loc="lower right", handlelength=2.2, borderpad=0.45)
    save_fig(fig, "fig3a_dev_emergence")

    # Panel (b): Screen-Agnostic Probe Accuracy (Test vs LOSO CV) across 8 screens (horizontal bars)
    screens = d["screen_order"]
    nice_names = {
        "CARD_REWARD": "Card Reward",
        "SHOP": "Shop",
        "REST": "Rest",
        "DECK_UPGRADE": "Deck Upgrade",
        "DECK_REMOVAL": "Deck Removal",
        "DECK_TRANSFORM": "Transform",
        "DOLLYS_MIRROR": "Dolly's Mirror",
        "DECK_ENCHANT": "Deck Enchant",
    }
    ylabels = [nice_names[s] for s in screens]
    test_acc = np.array(d["test_acc_pct_by_screen"])
    loso_acc = np.array(d["loso_acc_pct_by_screen"])
    y = np.arange(len(screens))[::-1]

    fig, ax = plt.subplots(figsize=(5.4, 4.1))
    h = 0.37
    ax.barh(
        y + h / 2, test_acc, height=h, color=C_BLUE, edgecolor="#222222",
        linewidth=1.1, label="Held-Out Test (n=288)",
    )
    ax.barh(
        y - h / 2, loso_acc, height=h, color=C_AMBER, edgecolor="#222222",
        linewidth=1.1, hatch="///", label="LOSO CV (Unseen Screen)",
    )
    ax.set_xlabel("Probe Classification Accuracy (%)")
    ax.set_yticks(y)
    ax.set_yticklabels(ylabels, fontsize=13.0)
    ax.set_xlim(0, 108)
    style_axes(ax, "x")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, columnspacing=0.8, handlelength=1.5, borderpad=0.35, fontsize=11.5)
    save_fig(fig, "fig3b_probe_screens")


def render_fig4() -> None:
    d = json.loads((DATA_DIR / "fig4_embedding_and_attention_map.json").read_text())
    cards = d["silent_cards"]
    pc1 = np.array(d["pc1"])
    pc2 = np.array(d["pc2"])
    tiers = np.array(d["spirenet_card_tier"])

    # Panel (a): Silent 96-d Embedding PCA colored by KL-distilled SpireNet tier
    cmap = LinearSegmentedColormap.from_list("okabe_div", [C_VERM, "#F2F2F2", C_BLUE])
    vmin, vmax = -2.2, 2.2

    fig, ax = plt.subplots(figsize=(5.5, 4.1))
    pos_mask = tiers >= 0.8
    neg_mask = tiers <= -0.8
    mid_mask = ~(pos_mask | neg_mask)

    sc_mid = ax.scatter(
        pc1[mid_mask], pc2[mid_mask], c=tiers[mid_mask], cmap=cmap, vmin=vmin, vmax=vmax,
        marker="o", s=46, edgecolors="#333333", linewidths=0.6, alpha=0.88, label="Mid Tier",
    )
    ax.scatter(
        pc1[pos_mask], pc2[pos_mask], c=tiers[pos_mask], cmap=cmap, vmin=vmin, vmax=vmax,
        marker="^", s=78, edgecolors="#111111", linewidths=0.85, label="Top Tier (>= +0.8)",
    )
    ax.scatter(
        pc1[neg_mask], pc2[neg_mask], c=tiers[neg_mask], cmap=cmap, vmin=vmin, vmax=vmax,
        marker="v", s=78, edgecolors="#111111", linewidths=0.85, label="Avoided (<= -0.8)",
    )

    # Carefully placed non-overlapping annotations in open margins
    card_idx = {c: i for i, c in enumerate(cards)}
    annots = [
        ("ACCURACY", "Accuracy (-2.05)", (-0.82, 0.78)),
        ("FAN_OF_KNIVES", "Fan of Knives (-2.06)", (0.36, 0.78)),
        ("SNAKEBITE", "Snakebite (+2.19)", (0.45, -0.35)),
        ("MALAISE", "Malaise (+1.71)", (0.42, -0.74)),
    ]
    for cid, text, xy_text in annots:
        if cid in card_idx:
            idx = card_idx[cid]
            ax.annotate(
                text,
                xy=(pc1[idx], pc2[idx]),
                xytext=xy_text,
                textcoords="data",
                ha="center",
                va="center",
                fontsize=11.0,
                fontweight="bold",
                color="#111111",
                bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#666666", alpha=0.94, lw=0.8),
                arrowprops=dict(arrowstyle="->", color="#222222", lw=1.0, shrinkA=2, shrinkB=4),
            )

    cbar = fig.colorbar(sc_mid, ax=ax, pad=0.02, fraction=0.048)
    cbar.set_label("Distilled Card Tier", fontsize=14.0)
    cbar.ax.tick_params(labelsize=12.5)
    ax.set_xlabel("Card Embedding PC1")
    ax.set_ylabel("Card Embedding PC2")
    ax.set_xlim(-1.35, 1.05)
    ax.set_ylim(-0.92, 0.92)
    style_axes(ax, "both")
    ax.legend(loc="lower left", fontsize=10.8, borderpad=0.32, handletextpad=0.3)
    save_fig(fig, "fig4a_silent_embedding")

    # Panel (b): Silent Block 5 Cross-Entity Attention from GLOBAL across 8 Heads
    attn = np.array(d["silent_block5_attn_global"]) * 100.0  # shape (8, 5)
    buckets = d["entity_buckets"]  # ["GLOBAL", "DECISION", "CARD", "RELIC", "OPTION"]
    # Reorder so CARD is bottom, then RELIC, OPTION, GLOBAL, DECISION
    order = [2, 3, 4, 0, 1]
    b_labels = ["Card", "Relic", "Option", "Global", "Decision"]
    b_colors = [C_BLUE, C_AMBER, C_GREEN, C_PURPLE, C_SKY]
    b_hatches = ["", "///", "...", "xxx", "\\\\"]

    heads = np.arange(attn.shape[0])
    fig, ax = plt.subplots(figsize=(5.5, 4.1))
    bottom = np.zeros(attn.shape[0])
    for idx, lbl, col, h in zip(order, b_labels, b_colors, b_hatches):
        vals = attn[:, idx]
        ax.bar(
            heads, vals, bottom=bottom, width=0.68, color=col,
            edgecolor="#222222", linewidth=0.9, hatch=h, label=lbl,
        )
        bottom += vals

    ax.set_xlabel("Silent Block 5 Attention Head")
    ax.set_ylabel("Attention from GLOBAL (%)")
    ax.set_xticks(heads)
    ax.set_xticklabels([f"H{i}" for i in heads])
    ax.set_ylim(0, 132)
    style_axes(ax, "y")
    ax.legend(loc="upper center", ncol=3, columnspacing=0.8, handlelength=1.4, fontsize=11.5, borderpad=0.3)
    save_fig(fig, "fig4b_block5_attn")


def render_fig5() -> None:
    d = json.loads((DATA_DIR / "fig5_case_study_patching.json").read_text())
    c0, c1 = d["cases"][0], d["cases"][1]

    # Panel (a): Silent Rest (63.9% HP before Act 3 boss)
    fig, ax = plt.subplots(figsize=(5.4, 4.1))
    x = np.arange(len(c0["labels"]))
    w = 0.25
    ax.bar(x - w, c0["v22_probs_pct"], width=w, color=C_BLUE, edgecolor="#222222", linewidth=1.1, label="SpireNet v2.2")
    ax.bar(x, c0["non_neural_probs_pct"], width=w, color=C_GREEN, edgecolor="#222222", linewidth=1.1, hatch="///", label="Non-Neural (Ours)")
    ax.bar(x + w, c0["static_probs_pct"], width=w, color=C_VERM, edgecolor="#222222", linewidth=1.1, hatch="...", label="Static Heuristic")
    for xi, (v, n, s) in enumerate(zip(c0["v22_probs_pct"], c0["non_neural_probs_pct"], c0["static_probs_pct"])):
        ax.text(xi - w, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=12.0, fontweight="bold")
        ax.text(xi, n + 1.8, f"{n:.1f}%", ha="center", va="bottom", fontsize=12.0)
        ax.text(xi + w, s + 1.8, f"{s:.1f}%", ha="center", va="bottom", fontsize=12.0)
    ax.set_xlabel("Campfire Action (Silent, 63.9% HP, Act 3)")
    ax.set_ylabel("Action Probability (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(c0["labels"], fontsize=14.5)
    ax.set_ylim(0, 114)
    style_axes(ax, "y")
    ax.legend(loc="upper right", borderpad=0.4, fontsize=12.5)
    save_fig(fig, "fig5a_silent_rest")

    # Panel (b): Necrobinder Shop (ERADICATE vs REMOVE_CARD)
    fig, ax = plt.subplots(figsize=(5.4, 4.1))
    short_lbls = ["Erad-\nicate", "Time's\nUp", "Rean-\nimate", "Scream\nFlag", "Remove\nCard", "Leave\nShop"]
    x = np.arange(len(short_lbls))
    w = 0.26
    ax.bar(x - w, c1["v22_probs_pct"], width=w, color=C_BLUE, edgecolor="#222222", linewidth=1.1, label="SpireNet v2.2")
    ax.bar(x, c1["non_neural_probs_pct"], width=w, color=C_GREEN, edgecolor="#222222", linewidth=1.1, hatch="///", label="Non-Neural (Ours)")
    ax.bar(x + w, c1["static_probs_pct"], width=w, color=C_VERM, edgecolor="#222222", linewidth=1.1, hatch="...", label="Static Heuristic")
    ax.set_xlabel("Shop Action (Necrobinder, Act 1 Floor 12)")
    ax.set_ylabel("Action Probability (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbls, fontsize=11.0)
    ax.set_ylim(0, 114)
    style_axes(ax, "y")
    ax.legend(loc="upper right", borderpad=0.4, fontsize=12.5)
    save_fig(fig, "fig5b_necro_shop")


if __name__ == "__main__":
    render_fig1()
    render_fig2()
    render_fig3()
    render_fig4()
    render_fig5()
    print("All 10 paper figure panels rendered successfully.")
