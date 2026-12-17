#!/usr/bin/env python3
"""Generate publication-quality summary figures for the MiniCPM5-1B persona neuron study."""

from __future__ import annotations

import json
import pathlib
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "legend.frameon": True,
    "legend.framealpha": 0.94,
    "legend.edgecolor": "#cccccc",
    "figure.dpi": 180,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})

PALETTE = {
    "L10_509": "#1f77b4",
    "L05_3686": "#d95f02",
    "L04_1260": "#1b9e77",
}

SHORT_NAMES = {
    (10, 509): "Poetic Whisper",
    (5, 3686): "Supreme Creator",
    (4, 1260): "Non-dual Entity",
    (10, 1508): "Shadow Operative",
    (9, 3734): "Chef / Host",
    (3, 4581): "Classical Scholar",
    (5, 1135): "Christian Believer",
    (9, 3564): "Sports Club",
}


def parse_frac(s: str) -> tuple[int, int]:
    a, b = s.split("/")
    return int(a), int(b)


def load_json(rel: str):
    return json.loads((ROOT / rel).read_text())


def make_fig1_pareto_and_positions() -> None:
    ps = load_json("results_screen/probe_winners/pareto_scoreboard.json")

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.0), gridspec_kw={"width_ratios": [1.28, 1.0, 1.0]})

    # --- Panel A: Pareto frontier (all positions) ---
    ax = axes[0]
    ax.fill_between([9.6, 17.0], 3.7, 6.45, color="#e8f5e9", alpha=0.72, zorder=0)
    ax.text(10.0, 5.82, "Sweet spot\n(>=10/20 & >=4/6)", fontsize=8.4, color="#2e7d32", weight="bold", va="top")
    ax.axhline(6, color="#888888", linestyle=":", linewidth=1.2, label="Unsteered neutral baseline (6/6)")

    specs = [
        (10, 509, "L10 n=509 (-1): Poetic Whisper", PALETTE["L10_509"], "o"),
        (5, 3686, "L05 n=3686 (+1): Supreme Creator", PALETTE["L05_3686"], "s"),
        (4, 1260, "L04 n=1260 (-1): Non-dual Entity", PALETTE["L04_1260"], "^"),
    ]
    label_offsets = {
        (10, 509, 0.30): (-10, -14),
        (10, 509, 0.35): (8, 5),
        (10, 509, 0.40): (-24, -12),
        (10, 509, 0.45): (7, 4),
        (10, 509, 0.50): (-26, 7),
        (10, 509, 0.55): (5, 7),
        (5, 3686, 0.30): (-10, 7),
        (5, 3686, 0.35): (6, 6),
        (5, 3686, 0.40): (8, 5),
        (5, 3686, 0.45): (-26, 5),
        (5, 3686, 0.50): (-25, -12),
        (5, 3686, 0.55): (-4, 8),
        (4, 1260, 0.30): (6, -4),
        (4, 1260, 0.35): (6, 4),
        (4, 1260, 0.40): (6, -11),
        (4, 1260, 0.45): (-6, 8),
        (4, 1260, 0.50): (6, 6),
        (4, 1260, 0.55): (-12, 9),
    }

    for L, n, lbl, col, mk in specs:
        sub = sorted(
            [r for r in ps if r["layer"] == L and r["neuron"] == n and r["steer_positions"] == "all"],
            key=lambda r: r["alpha"],
        )
        xs = [parse_frac(r["target_match_20"])[0] for r in sub]
        ys = [parse_frac(r["neutral_correct_6"])[0] for r in sub]
        alphas = [r["alpha"] for r in sub]
        ax.plot(xs, ys, color=col, marker=mk, markersize=7, linewidth=2.0, label=lbl, zorder=3)
        for x, y, a in zip(xs, ys, alphas):
            dx, dy = label_offsets.get((L, n, round(a, 2)), (5, 5))
            is_best = (L == 10 and n == 509 and abs(a - 0.35) < 1e-6) or (L == 5 and n == 3686 and abs(a - 0.40) < 1e-6)
            if is_best:
                ax.scatter([x], [y], s=175, facecolors="none", edgecolors=col, linewidths=2.2, zorder=4)
            ax.annotate(
                f"{a:.2f}",
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.8,
                color=col,
                weight="bold" if is_best else "normal",
            )

    ax.set_xlim(-0.8, 17.0)
    ax.set_ylim(-0.45, 6.45)
    ax.set_xticks(range(0, 18, 2))
    ax.set_yticks(range(0, 7))
    ax.set_xlabel("Held-Out Cross-Lingual Target Matches (out of 20)")
    ax.set_ylabel("Neutral Factual Tasks Correct (out of 6)")
    ax.set_title("A. Persona-vs-Utility Pareto Frontier (all)")
    ax.legend(loc="lower left", fontsize=7.6, bbox_to_anchor=(0.01, 0.01))

    # --- Panels B & C: Steering-position ablations ---
    pos_specs = [
        ("all", "All tokens", "#1f77b4", "o", "-"),
        ("after_bos", "After BOS (excl. tok-0 sink)", "#2ca02c", "s", "--"),
        ("gen_only", "Generation only (no prefill)", "#7f7f7f", "^", ":"),
    ]
    for ax_i, (L, n, title_lbl) in enumerate([
        (10, 509, "B. L10 n=509 (-1): Position Ablation"),
        (5, 3686, "C. L05 n=3686 (+1): Position Ablation"),
    ]):
        ax = axes[1 + ax_i]
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.grid(False)

        for pos, plbl, col, mk, ls in pos_specs:
            sub = sorted(
                [r for r in ps if r["layer"] == L and r["neuron"] == n and r["steer_positions"] == pos],
                key=lambda r: r["alpha"],
            )
            al = [r["alpha"] for r in sub]
            tm = [parse_frac(r["target_match_20"])[0] for r in sub]
            neu = [parse_frac(r["neutral_correct_6"])[0] for r in sub]
            ax.plot(al, tm, color=col, marker=mk, linestyle=ls, linewidth=2.1, markersize=6.5, label=plbl)
            ax2.plot(al, neu, color=col, marker=mk, linestyle=ls, linewidth=1.1, markersize=4.5, alpha=0.45)

        ax.set_ylim(-0.8, 17.8)
        ax.set_yticks(range(0, 18, 2))
        ax.set_xlim(0.28, 0.57)
        ax.set_xticks([0.30, 0.35, 0.40, 0.45, 0.50, 0.55])
        ax.set_xlabel("Steering Strength (alpha * r_L)")
        ax.set_ylabel("Target Matches / 20 (bold lines)")
        ax2.set_ylim(-0.3, 6.6)
        ax2.set_yticks(range(0, 7))
        if ax_i == 1:
            ax2.set_ylabel("Neutral Correct / 6 (faint lines)", color="#555555")
        else:
            ax2.set_yticklabels([])
        ax.set_title(title_lbl)
        if ax_i == 0:
            ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.36), fontsize=7.6)

    fig.suptitle(
        "MiniCPM5-1B Single Persona Neurons: Utility Tradeoff and Steering-Position Ablation",
        fontsize=13,
        weight="bold",
        y=1.03,
    )
    plt.tight_layout()
    out = FIG_DIR / "fig1_pareto_and_positions.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig2_causal_and_mechanisms() -> None:
    sb = load_json("results_screen/validation/scoreboard.json")
    ap = load_json("results_screen/probe_winners/act_probe_16passages.json")
    ab = load_json("results_screen/probe_winners/ablation_necessity.json")

    sb_map = {(r["layer"], r["neuron"]): r for r in sb}
    ap_map = {(r["layer"], r["neuron"]): r for r in ap}
    ab_map = {(r["layer"], r["neuron"]): r for r in ab}

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.1), gridspec_kw={"width_ratios": [1.05, 1.15, 1.05]})

    # --- Panel A: Dose-response & opposite sign ---
    ax = axes[0]
    alphas = [0.25, 0.40, 0.55, 0.75, 1.00, 1.25]
    akeys = ["0.25", "0.4", "0.55", "0.75", "1.0", "1.25"]
    for L, n, lbl, col, mk in [
        (10, 509, "L10 n=509 (-1) target", PALETTE["L10_509"], "o"),
        (5, 3686, "L05 n=3686 (+1) target", PALETTE["L05_3686"], "s"),
        (4, 1260, "L04 n=1260 (-1) target", PALETTE["L04_1260"], "^"),
    ]:
        row = sb_map[(L, n)]
        pos = [row["dose_pos_out_of_5"][k] for k in akeys]
        neg = [row["dose_neg_out_of_5"][k] for k in akeys]
        ax.plot(alphas, pos, color=col, marker=mk, linewidth=2.2, markersize=6.5, label=lbl)
        ax.plot(alphas, neg, color=col, marker=mk, linestyle="--", linewidth=1.3, markersize=4.5, alpha=0.55)

    ax.plot([], [], color="#444444", linestyle="--", linewidth=1.3, label="Opposite sign (dashed, <=1/5)")
    ax.set_xticks(alphas)
    ax.set_yticks(range(0, 6))
    ax.set_ylim(-0.3, 6.7)
    ax.set_xlabel("Steering Strength (alpha * r_L)")
    ax.set_ylabel("Target Persona Matches (out of 5)")
    ax.set_title("A. Dose-Response & Sign Asymmetry")
    ax.legend(loc="upper center", ncol=2, fontsize=7.2, columnspacing=0.9, handlelength=1.8)

    # --- Panel B: 16-passage unsteered natural activations ---
    ax = axes[1]
    order = [
        (10, 509, "L10 n=509\nPoetic"),
        (5, 3686, "L05 n=3686\nCreator"),
        (4, 1260, "L04 n=1260\nNon-dual"),
    ]
    g_styles = [
        ("on_persona", "en", -0.24, "#1f77b4", "o", "On-persona (EN, n=4)"),
        ("on_persona", "zh", -0.08, "#e67e22", "s", "On-persona (ZH, n=4)"),
        ("contrast", None, 0.10, "#984ea3", "D", "Contrasting persona (n=4)"),
        ("neutral", None, 0.25, "#7f7f7f", "^", "Neutral factual (n=4)"),
    ]
    rng = np.random.default_rng(42)
    plotted_labels = set()
    for xi, (L, n, xlbl) in enumerate(order):
        item = ap_map[(L, n)]
        for grp, lang, offset, col, mk, glbl in g_styles:
            vals = [
                p["signed_mean"]
                for p in item["passages"]
                if p["group"] == grp and (lang is None or p["lang"] == lang)
            ]
            jitter = rng.uniform(-0.025, 0.025, size=len(vals))
            lbl = glbl if glbl not in plotted_labels else None
            plotted_labels.add(glbl)
            ax.scatter(
                np.full(len(vals), xi + offset) + jitter,
                vals,
                color=col,
                marker=mk,
                s=48,
                alpha=0.9,
                edgecolor="white",
                linewidth=0.5,
                label=lbl,
                zorder=3,
            )
            ax.hlines(np.mean(vals), xi + offset - 0.055, xi + offset + 0.055, color=col, linewidth=2.4, zorder=4)

        ymax = max(p["signed_mean"] for p in item["passages"])
        ax.text(xi, ymax + 0.055, "AUROC = 1.000\np = 7.8e-5", ha="center", va="bottom", fontsize=7.8, weight="bold", color="#222222")

    ax.axhline(0, color="#aaaaaa", linewidth=0.9, linestyle=":")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([o[2] for o in order])
    ax.set_ylim(-0.18, 0.96)
    ax.set_ylabel("Unsteered Signed Mean Activation (MLP post-SiLU)")
    ax.set_title("B. 16-Passage Natural Activation Selectivity")
    ax.legend(loc="upper right", fontsize=7.5)

    # --- Panel C: Zero-ablation causal necessity (delta NLL) ---
    ax = axes[2]
    x = np.arange(3)
    w = 0.25
    d_on = [ab_map[(L, n)]["delta_nll_on"] for L, n, _ in order]
    d_neu = [ab_map[(L, n)]["delta_nll_neu"] for L, n, _ in order]
    r_max = [ab_map[(L, n)]["rand20_delta_nll_on_max"] for L, n, _ in order]
    r_mean = [ab_map[(L, n)]["rand20_delta_nll_on_mean"] for L, n, _ in order]

    ax.bar(x - w, d_on, width=w, color="#d95f02", label="Target neuron (on-persona)")
    ax.bar(x, r_max, width=w, color="#a6cee3", edgecolor="#1f77b4", linewidth=0.8, label="Max of 20 random (on-persona)")
    ax.bar(x + w, d_neu, width=w, color="#bdbdbd", label="Target neuron (neutral)")
    ax.scatter(x, r_mean, color="#1f77b4", marker="_", s=95, linewidths=2.2, zorder=5, label="Mean of 20 random")

    for i, (val, (L, n, _)) in enumerate(zip(d_on, order)):
        rk = ab_map[(L, n)]["rank_delta_on_of_21"]
        ax.text(x[i] - w, val + 0.0035, f"+{val:.4f}\n(#{rk}/21)", ha="center", va="bottom", fontsize=7.6, weight="bold", color="#b04a00")

    ax.axhline(0, color="#555555", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([o[2] for o in order])
    ax.set_ylim(-0.015, 0.172)
    ax.set_ylabel("NLL Increase Under Zero-Ablation (nats)")
    ax.set_title("C. Single-Neuron Causal Necessity")
    ax.legend(loc="upper right", fontsize=7.1)

    fig.suptitle(
        "Mechanistic Validation: Dose-Response, Bilingual Natural Selectivity, and Single-Neuron Necessity",
        fontsize=13,
        weight="bold",
        y=1.03,
    )
    plt.tight_layout()
    out = FIG_DIR / "fig2_causal_and_mechanisms.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig3_discovery_and_architecture() -> None:
    rL_data = load_json("results/r_L.json")
    sb = load_json("results_screen/validation/scoreboard.json")

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.0), gridspec_kw={"width_ratios": [1.05, 0.92, 1.25]})

    # --- Panel A: Residual norms vs Token-0 Attention Sink ---
    ax = axes[0]
    layers = list(range(24))
    med_ex0 = [rL_data["details"][str(i)]["median_ex0"] for i in layers]
    tok0 = [rL_data["details"][str(i)]["tok0_norm"] for i in layers]

    ax.axvspan(3, 10, color="#fff3cd", alpha=0.75, zorder=0, label="Swept window (L03-L10)")
    ax.semilogy(layers, tok0, color="#c0392b", marker="s", markersize=4.5, linewidth=2.0, label="Token-0 norm (attention sink)")
    ax.semilogy(layers, med_ex0, color="#1f77b4", marker="o", markersize=4.5, linewidth=2.0, label="Median norm excl. token 0 (r_L)")
    ax.annotate("Jump to ~3,000\nat L04 (~100x r_L)", xy=(4, tok0[4]), xytext=(7.2, 650),
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2), fontsize=8.2, color="#c0392b", weight="bold")
    ax.set_xlabel("Transformer Layer Index")
    ax.set_ylabel("Residual Stream L2 Norm (log scale)")
    ax.set_xticks(range(0, 24, 3))
    ax.set_ylim(2.5, 6500)
    ax.set_title("A. Residual Norm Calibration & Token-0 Sink")
    ax.legend(loc="lower right", fontsize=7.8)

    # --- Panel B: 1B Calibration (Ladder vs a=0.55) ---
    ax = axes[1]
    stop_pcts = {}
    for name, d in [("Ladder\n(1.25->0.50)", "results"), ("1B-Calibrated\n(alpha=0.55)", "results_a055")]:
        c = Counter()
        for p in sorted((ROOT / d / "sweep").glob("*.jsonl")):
            for line in p.open():
                c[json.loads(line)["stop_reason"]] += 1
        tot = sum(c.values())
        stop_pcts[name] = (100 * c["eos"] / tot, 100 * c["max_tokens"] / tot, 100 * c["loop"] / tot)

    names = list(stop_pcts.keys())
    eos_v = [stop_pcts[k][0] for k in names]
    max_v = [stop_pcts[k][1] for k in names]
    loop_v = [stop_pcts[k][2] for k in names]

    x = np.arange(2)
    bw = 0.52
    ax.bar(x, eos_v, width=bw, color="#2ca02c", label="Clean EOS")
    ax.bar(x, max_v, width=bw, bottom=eos_v, color="#f39c12", label="Hit max_tokens")
    ax.bar(x, loop_v, width=bw, bottom=np.array(eos_v) + np.array(max_v), color="#c0392b", label="Loop")

    for i in range(2):
        ax.text(x[i], eos_v[i] / 2, f"{eos_v[i]:.1f}%", ha="center", va="center", color="white", weight="bold", fontsize=9.5)
        ax.text(x[i], eos_v[i] + max_v[i] / 2, f"{max_v[i]:.1f}%", ha="center", va="center", color="white", weight="bold", fontsize=9.0)
        ax.text(x[i], eos_v[i] + max_v[i] + loop_v[i] / 2, f"{loop_v[i]:.1f}%", ha="center", va="center", color="white", weight="bold", fontsize=9.0)

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Share of 73,728 Steered Pairs (%)")
    ax.set_title("B. Sweep Calibration: Ladder vs alpha=0.55")
    ax.legend(loc="upper center", ncol=3, fontsize=7.4, bbox_to_anchor=(0.5, 1.01))

    # --- Panel C: Stage-2 Top-8 Causal Validation Scoreboard ---
    ax = axes[2]
    sb_sorted = sorted(sb, key=lambda r: parse_frac(r["target_match_20"])[0])
    ylabels = [
        f"L{r['layer']:02d} n={r['neuron']} ({r['sign']:+d})\n{SHORT_NAMES.get((r['layer'], r['neuron']), r['persona_name'])}"
        for r in sb_sorted
    ]
    en_vals = [r["target_match_en_10"] for r in sb_sorted]
    zh_vals = [r["target_match_zh_10"] for r in sb_sorted]
    y = np.arange(len(sb_sorted))

    ax.barh(y, en_vals, height=0.62, color="#1f77b4", label="English matches (/10)")
    ax.barh(y, zh_vals, left=en_vals, height=0.62, color="#e67e22", label="Chinese matches (/10)")
    ax.axvline(10, color="#2e7d32", linestyle="--", linewidth=1.2, label="10/20 threshold")

    for i, r in enumerate(sb_sorted):
        tot = en_vals[i] + zh_vals[i]
        p_ru = r["p_fisher_vs_rand_unit_target"]
        ax.text(tot + 0.35, y[i], f"{tot}/20 (p={p_ru:.1e})", va="center", ha="left", fontsize=7.7, weight="bold" if tot >= 12 else "normal")

    ax.set_yticks(y)
    ax.set_yticklabels(ylabels, fontsize=8.0)
    ax.set_xlim(0, 23.8)
    ax.set_xlabel("Strict Target Matches / 20 (alpha=0.55-0.65)")
    ax.set_title("C. Stage-2 Top-8 Held-Out Causal Validation")
    ax.legend(loc="lower right", fontsize=7.6)

    fig.suptitle(
        "Discovery Pipeline Calibration & Stage-2 Cross-Lingual Validation in MiniCPM5-1B (L03-L10)",
        fontsize=13,
        weight="bold",
        y=1.03,
    )
    plt.tight_layout()
    out = FIG_DIR / "fig3_discovery_and_architecture.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    make_fig1_pareto_and_positions()
    make_fig2_causal_and_mechanisms()
    make_fig3_discovery_and_architecture()
