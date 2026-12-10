"""
Generate clean, blog-ready figures for nlp1-blog/assets/blog/2026/group3/.

Reads all numbers directly from part3/results and part4/results using the same
metrics as part4/compare.py so every plotted value matches report.md exactly.

Usage:
    part4/.venv/bin/python -m part4.blog_plots
    part4/.venv/bin/python -m part4.blog_plots --basal basal-2.0-mini basal-omni-pico
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

from part3 import analysis as a3
from . import compare as cmp4

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO_ROOT / "nlp1-blog" / "assets" / "blog" / "2026" / "group3"

# Cohesive palette across all blog figures
NAVY = "#1F4E79"
CORAL = "#C84B31"
TEAL = "#2A8C82"
AMBER = "#D9822B"
SLATE = "#64748B"
HIGHLIGHT_BG = "#FDF3EC"

BASAL_LABELS = {
    "basal-omni-pico": "basal-omni-pico (0.8B, 0-shot)",
    "basal-2.0-mini": "basal-2.0-mini (1.5B, 0-shot)",
    "basal-3.0-mini": "basal-3.0-mini (4.5B, 0-shot)",
    "basal-3.0-max": "basal-3.0-max (11B, 0-shot)",
}


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "xtick.color": "#334155",
        "ytick.color": "#1E293B",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 200,
    })


def mean_acc(system, set_name):
    return float(np.mean([a3.accuracy(f, set_name) for f in system.frames(set_name)]))


def load_systems(basal_names):
    previous = a3.main_systems()
    by_label = {s.label: s for s in previous}
    basal_systems = []
    for name in basal_names:
        variant, _ = cmp4.selected_variant(name)
        s = cmp4.basal_system(name, variant)
        s.short_name = name
        s.blog_label = BASAL_LABELS.get(name, s.label)
        basal_systems.append(s)
    return previous, by_label, basal_systems


def plot_hook_progression(by_label, basal_systems, out_path):
    """Compact hook chart: in-domain MultiNLI test vs. HANS shortcut stress test."""
    milestones = [
        ("P1 MLP (overlap)", by_label["P1 MLP (overlap features)"], False),
        ("P2 BiLSTM (GloVe)", by_label["P2 BiLSTM"], False),
        ("Qwen2.5-0.5B + LoRA", by_label["Qwen2.5-0.5B + LoRA"], False),
        ("Qwen2.5-1.5B (few-shot)", by_label["Qwen2.5-1.5B few-shot"], False),
    ]
    # Put omni-pico first if present, then the rest
    ordered_basal = sorted(basal_systems, key=lambda s: (0 if "pico" in s.short_name else 1, s.short_name))
    for s in ordered_basal:
        milestones.append((s.blog_label, s, True))

    n = len(milestones)
    y_pos = np.arange(n)[::-1]  # top to bottom

    fig, ax = plt.subplots(figsize=(8.6, 0.58 * n + 1.45))

    # Subtle divider between course systems and System One models
    split_y = y_pos[len(milestones) - len(ordered_basal) - 1] - 0.5
    ax.axhline(split_y, color="#CBD5E1", lw=1.0, ls="--", zorder=1)

    for y, (label, sys_obj, is_basal) in zip(y_pos, milestones):
        test_acc = 100.0 * mean_acc(sys_obj, "test_matched")
        hans_acc = 100.0 * mean_acc(sys_obj, "hans")

        if is_basal:
            ax.axhspan(y - 0.42, y + 0.42, color=HIGHLIGHT_BG, zorder=0)

        # Connecting gap bar
        ax.plot([hans_acc, test_acc], [y, y],
                color=CORAL if is_basal else "#94A3B8",
                lw=2.4 if is_basal else 1.8, alpha=0.65, zorder=2)

        # Points
        ax.scatter(hans_acc, y, marker="D", s=68, color=CORAL,
                   edgecolor="white", lw=0.8, zorder=4)
        ax.scatter(test_acc, y, marker="o", s=78, color=NAVY,
                   edgecolor="white", lw=0.8, zorder=4)

        # Direct value annotations (placed cleanly outside the dumbbell ends)
        lo, hi = (hans_acc, test_acc) if hans_acc <= test_acc else (test_acc, hans_acc)
        lo_col, hi_col = (CORAL, NAVY) if hans_acc <= test_acc else (NAVY, CORAL)
        ax.text(lo - 1.0, y, f"{lo:.1f}%", va="center", ha="right",
                fontsize=9, fontweight="bold" if is_basal else "normal", color=lo_col)
        ax.text(hi + 1.0, y, f"{hi:.1f}%", va="center", ha="left",
                fontsize=9, fontweight="bold" if is_basal else "normal", color=hi_col)

    # HANS chance reference line
    ax.axvline(50.0, color="#94A3B8", lw=1.0, ls=":", zorder=1)
    ax.text(50.4, y_pos[0] + 0.45, "HANS chance (50%)", fontsize=8, color="#64748B", va="bottom")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([m[0] for m in milestones], fontsize=9.5)
    for tick, (_, _, is_basal) in zip(ax.get_yticklabels(), milestones):
        if is_basal:
            tick.set_fontweight("bold")
            tick.set_color("#8C2D19")

    ax.set_xlim(42, 92)
    ax.set_ylim(-0.65, n - 0.25)
    ax.set_xlabel("Accuracy (%)")
    ax.set_title("In-domain accuracy climbs, shortcuts persist — until basal closes the gap",
                 loc="left", pad=28, fontsize=11)

    handles = [
        Line2D([], [], marker="o", color=NAVY, ls="", ms=7.5, label="MultiNLI test (in-domain)"),
        Line2D([], [], marker="D", color=CORAL, ls="", ms=6.8, label="HANS (lexical-overlap stress test)"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.01, 1.12),
              ncol=2, frameon=False, fontsize=9, handletextpad=0.4, columnspacing=1.4)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="#E2E8F0", lw=0.7, zorder=0)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_all_benchmarks(previous, basal_systems, out_path):
    """Cleaned-up full accuracy chart across all 8 evaluation sets (no clipped legend)."""
    systems = previous + basal_systems
    acc = cmp4.accuracy_table(systems) * 100.0
    cols = [c for c in acc.columns if acc[c].notna().any()]

    fig, ax = plt.subplots(figsize=(9.6, 0.46 * len(acc) + 2.0))
    markers = dict(zip(cols, "osD^v<>p"))
    colors = dict(zip(cols, [
        "#2563EB", "#F59E0B", "#059669", "#DC2626",
        "#7C3AED", "#9A3412", "#DB2777", "#475569",
    ]))

    labels = list(acc.index[::-1])
    for i, label in enumerate(labels):
        row = acc.loc[label]
        if label.startswith("basal"):
            ax.axhspan(i - 0.44, i + 0.44, color=HIGHLIGHT_BG, lw=0, zorder=0)
        for c in cols:
            if not np.isnan(row[c]):
                ax.scatter(row[c], i, marker=markers[c], s=48, color=colors[c],
                           alpha=0.92, edgecolor="white", lw=0.6, zorder=3)

    ax.set_yticks(range(len(labels)), labels, fontsize=9.2)
    for tick, label in zip(ax.get_yticklabels(), labels):
        if label.startswith("basal"):
            tick.set_fontweight("bold")
            tick.set_color("#8C2D19")

    ax.axvline(50.0, color="#94A3B8", lw=0.9, ls=":", zorder=1)
    ax.set_xlim(32, 92)
    ax.set_xlabel("Accuracy (%)  —  dotted line: chance on HANS (50%)")
    ax.set_title("Decision models (basal) vs. Projects 1–3 on the exact same pairs", loc="left", pad=10)

    handles = [Line2D([], [], marker=markers[c], color=colors[c], ls="", ms=6.8, label=c) for c in cols]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.11),
              fontsize=8.5, ncol=4, frameon=False, columnspacing=1.2)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="#E2E8F0", lw=0.7, zorder=0)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_calibration(by_label, basal_systems, out_path, set_name="devtest"):
    """Reliability diagram + selective prediction with ECE directly in the legend."""
    selected = [
        by_label["P2 BiLSTM"],
        by_label["Qwen2.5-1.5B 0-shot"],
        by_label["Qwen2.5-0.5B + LoRA"],
    ] + sorted(basal_systems, key=lambda s: (0 if "pico" in s.short_name else 1, s.short_name))

    palette = [SLATE, AMBER, TEAL, CORAL, NAVY, "#7C3AED"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4))

    for idx, s in enumerate(selected):
        if not s.available(set_name):
            continue
        res = s.results(set_name)
        ece_val = a3.ece(res, set_name)
        rel = a3.reliability(res, set_name)
        cov, acc = a3.risk_coverage(res, set_name)
        is_basal = s.kind == "basal"
        name = getattr(s, "blog_label", s.label)
        lbl = f"{name} (ECE {ece_val:.3f})"
        color = palette[idx % len(palette)]
        lw = 2.4 if is_basal else 1.5

        axes[0].plot(rel["confidence"], rel["accuracy"], marker="o", ms=3.8,
                     color=color, lw=lw, label=lbl, zorder=4 if is_basal else 3)
        axes[1].plot(cov, acc, color=color, lw=lw, label=lbl, zorder=4 if is_basal else 3)

    axes[0].plot([0, 1], [0, 1], color="#94A3B8", ls=":", lw=1.1, label="Perfect calibration")
    axes[0].set(xlim=(0.3, 1.02), ylim=(0.3, 1.02),
                xlabel="Confidence (top-label probability)",
                ylabel="Observed accuracy",
                title=f"Calibration reliability ({set_name})")
    axes[1].set(xlim=(0.0, 1.02), ylim=(0.70, 1.01),
                xlabel="Coverage (most confident pairs answered first)",
                ylabel="Accuracy on answered pairs",
                title=f"Selective prediction ({set_name})")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(color="#E2E8F0", lw=0.7)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02),
               ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_architecture_evolution(by_label, basal_systems, out_path):
    """4-stage horizontal pipeline diagram from Part 1 to Part 4 (System One)."""
    # Pick basal-omni-pico as the primary System One showcase (or first available basal)
    pico = next((s for s in basal_systems if "pico" in s.short_name), basal_systems[0])
    pico_short = "basal-omni-pico (0.8B)" if "pico" in pico.short_name else pico.short_name
    pico_ece = a3.ece(pico.results("devtest"), "devtest")

    stages = [
        {
            "tag": "PART 1",
            "title": "Overlap + MLP",
            "boxes": [
                ("Input", "Premise & Hypothesis\n(BPE tokens)"),
                ("Representation", "Handcrafted word overlap\n& negation statistics"),
                ("Decision", "1-layer MLP\n3-way softmax"),
            ],
            "metrics": f"Test {100*mean_acc(by_label['P1 MLP (overlap features)'], 'test_matched'):.1f}%  ·  "
                       f"HANS {100*mean_acc(by_label['P1 MLP (overlap features)'], 'hans'):.1f}%",
            "note": "No word order; fooled by overlap",
            "highlight": False,
        },
        {
            "tag": "PART 2",
            "title": "GloVe + BiLSTM",
            "boxes": [
                ("Input", "Token sequences\n(frozen GloVe 840B)"),
                ("Encoder", "BiLSTM-max (InferSent)\n[u, v, |u−v|, u⊙v]"),
                ("Decision", "MLP classifier\n3-way softmax"),
            ],
            "metrics": f"Test {100*mean_acc(by_label['P2 BiLSTM'], 'test_matched'):.1f}%  ·  "
                       f"HANS {100*mean_acc(by_label['P2 BiLSTM'], 'hans'):.1f}%",
            "note": "Reads order; HANS still at chance",
            "highlight": False,
        },
        {
            "tag": "PART 3",
            "title": "LLM + LoRA",
            "boxes": [
                ("Input", "Chat prompt with\n(A) / (B) / (C) options"),
                ("Backbone", "Qwen2.5-0.5B + LoRA\n(0.87% params trained)"),
                ("Workaround", "1-pass logit slicing\nover (A, (B, (C tokens"),
            ],
            "metrics": f"Test {100*mean_acc(by_label['Qwen2.5-0.5B + LoRA'], 'test_matched'):.1f}%  ·  "
                       f"HANS {100*mean_acc(by_label['Qwen2.5-0.5B + LoRA'], 'hans'):.1f}%",
            "note": "MNLI fine-tuning keeps shortcuts",
            "highlight": False,
        },
        {
            "tag": "PART 4 · SYSTEM ONE",
            "title": pico_short,
            "boxes": [
                ("Typed Input", "State {premise, hypothesis}\n+ choice schema"),
                ("Backbone", "Decision model (0-shot)\n1 forward pass, no generation"),
                ("Native Output", "Type-safe, calibrated\nlabel probabilities"),
            ],
            "metrics": f"Test {100*mean_acc(pico, 'test_matched'):.1f}%  ·  "
                       f"HANS {100*mean_acc(pico, 'hans'):.1f}%",
            "note": f"Zero-shot, calibrated (ECE {pico_ece:.3f})",
            "highlight": True,
        },
    ]

    fig, ax = plt.subplots(figsize=(12.4, 4.95), dpi=220)
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 4.95)
    ax.axis("off")

    # Overall title
    ax.text(0.15, 4.72, "From bag-of-words shortcuts to typed System One decisions",
            fontsize=13, fontweight="bold", color="#0F172A", va="top", ha="left")
    ax.text(0.15, 4.40, "How each stage transforms a premise–hypothesis pair into an NLI prediction",
            fontsize=9.3, color="#64748B", va="top", ha="left")

    card_w = 2.74
    gap = 0.36
    start_x = 0.16
    card_y = 0.14
    card_h = 3.94

    box_ys = [2.66, 1.75, 0.84]
    box_h = 0.68

    for idx, st in enumerate(stages):
        cx = start_x + idx * (card_w + gap)
        hi = st["highlight"]

        card_bg = HIGHLIGHT_BG if hi else "#F8FAFC"
        card_edge = CORAL if hi else "#CBD5E1"
        header_col = CORAL if hi else NAVY
        box_edge = "#E6A995" if hi else "#CBD5E1"
        sub_col = "#9A3412" if hi else "#475569"

        # Outer card
        ax.add_patch(FancyBboxPatch(
            (cx, card_y), card_w, card_h,
            boxstyle="round,pad=0.02,rounding_size=0.12",
            facecolor=card_bg, edgecolor=card_edge, lw=1.7 if hi else 1.0, zorder=1
        ))

        # Top pill tag + stage title
        ax.text(cx + 0.14, card_y + card_h - 0.16, st["tag"],
                fontsize=7.6, fontweight="bold", color=header_col, va="top", ha="left", zorder=3)
        ax.text(cx + 0.14, card_y + card_h - 0.36, st["title"],
                fontsize=10.8, fontweight="bold", color="#0F172A", va="top", ha="left", zorder=3)

        # Three stacked inner boxes + vertical arrows
        bx = cx + 0.13
        bw = card_w - 0.26
        for b_idx, ((kind, text), by) in enumerate(zip(st["boxes"], box_ys)):
            is_final_hi = hi and b_idx == 2
            ax.add_patch(FancyBboxPatch(
                (bx, by), bw, box_h,
                boxstyle="round,pad=0.01,rounding_size=0.07",
                facecolor="#FCE7DC" if is_final_hi else "white",
                edgecolor=CORAL if is_final_hi else box_edge,
                lw=1.1 if is_final_hi else 0.85, zorder=2
            ))
            ax.text(bx + 0.09, by + box_h - 0.07, kind.upper(),
                    fontsize=6.5, fontweight="bold", color=CORAL if hi else "#64748B",
                    va="top", ha="left", zorder=3)
            ax.text(bx + 0.09, by + 0.09, text,
                    fontsize=8.0, fontweight="bold" if is_final_hi else "normal",
                    color="#0F172A", va="bottom", ha="left", linespacing=1.22, zorder=3)

            if b_idx < 2:
                arr_x = cx + card_w / 2
                ax.add_patch(FancyArrowPatch(
                    (arr_x, by - 0.02), (arr_x, box_ys[b_idx + 1] + box_h + 0.02),
                    arrowstyle="-|>,head_length=4.5,head_width=2.8",
                    color=CORAL if hi else "#94A3B8", lw=1.1, zorder=3
                ))

        # Footer metrics + takeaway
        ax.text(cx + card_w / 2, card_y + 0.45, st["metrics"],
                fontsize=8.4, fontweight="bold", color=header_col, ha="center", va="center", zorder=3)
        ax.text(cx + card_w / 2, card_y + 0.18, st["note"],
                fontsize=7.4, style="italic", color=sub_col, ha="center", va="center", zorder=3)

        # Horizontal progression arrow to next card
        if idx < len(stages) - 1:
            ax.add_patch(FancyArrowPatch(
                (cx + card_w + 0.05, card_y + card_h * 0.52),
                (cx + card_w + gap - 0.05, card_y + card_h * 0.52),
                arrowstyle="-|>,head_length=5.5,head_width=3.5",
                color=CORAL if idx == len(stages) - 2 else "#94A3B8",
                lw=1.6 if idx == len(stages) - 2 else 1.3, zorder=3
            ))

    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--basal", nargs="+", default=["basal-2.0-mini", "basal-omni-pico"],
                    help="basal model folders under part4/results/")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory for PNGs")
    args = ap.parse_args()

    setup_style()
    args.out.mkdir(parents=True, exist_ok=True)
    previous, by_label, basal_systems = load_systems(args.basal)

    p1 = args.out / "hook_progression.png"
    p2 = args.out / "results_all_benchmarks.png"
    p3 = args.out / "calibration_and_coverage.png"
    p4 = args.out / "architecture_evolution.png"

    plot_hook_progression(by_label, basal_systems, p1)
    plot_all_benchmarks(previous, basal_systems, p2)
    plot_calibration(by_label, basal_systems, p3)
    plot_architecture_evolution(by_label, basal_systems, p4)
    print("Written:")
    for p in (p1, p2, p3, p4):
        print(" ", p)


if __name__ == "__main__":
    main()
