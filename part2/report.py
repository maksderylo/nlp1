"""
Tables and plots for project.ipynb, built from the result files of run_cv.py. Kept here so the notebook stays short.
Plots follow project 1's style: neutral greys for results, colour only for the three labels.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, MultipleLocator, PercentFormatter
import numpy as np
import pandas as pd

import part1.nli
from . import nli
from .run_cv import ALL_PREMISES, NUM_FOLDS, SEEDS, results_dir

INK, INK_2, MUTED, GRID = part1.nli.INK, part1.nli.INK_2, part1.nli.MUTED, part1.nli.GRID
LABEL_COLORS = {"entailment": "#2a78d6", "neutral": "#eb6834", "contradiction": "#1baf7a"}
FIG_DIR = Path(__file__).resolve().parent / "figures"


def folds_for(seeds):
    return [SEEDS.index(s) * NUM_FOLDS + k for s in seeds for k in range(NUM_FOLDS)]


def cv_accuracies(names, seeds=(0,), num_premises=ALL_PREMISES):
    """
    {system: accuracies on the folds of the given seeds} for the systems whose results exist; prints the command
    for the missing ones instead of failing, so the notebook runs at any stage of the project.
    """
    folds = folds_for(seeds)
    found = nli.accuracies(names, results_dir("cv", num_premises), folds, strict=False)
    missing = [n for n in names if n not in found]
    if missing:
        print(f"no results yet for {len(missing)} system(s) (train them on Snellius, see the introduction, or with the switches of the setup cell): "
              + ", ".join(missing))
    return found


def summary_table(accuracies):
    return pd.DataFrame({
        "mean accuracy": {k: np.mean(v) for k, v in accuracies.items()},
        "std over folds": {k: np.std(v) for k, v in accuracies.items()},
        "folds": {k: len(v) for k, v in accuracies.items()},
    }).sort_values("mean accuracy", ascending=False)


def compare(accuracies, pairs, rope, seeds=(0,)):
    """part1.nli.compare for the pairs whose systems both have results"""
    pairs = [(a, b) for a, b in pairs if a in accuracies and b in accuracies]
    if not pairs:
        return pd.DataFrame()
    return part1.nli.compare(accuracies, pairs, rope, runs=len(seeds))


def save_path(name):
    FIG_DIR.mkdir(exist_ok=True)
    return FIG_DIR / f"{name}.png"


# ---------------------------------------------------------------------------------------------------------------------
# Section 2: embeddings
# ---------------------------------------------------------------------------------------------------------------------

def plot_relation_similarities(similarities, title="Cosine similarity of WordNet word pairs", save_as=None):
    """one panel per embedding model: the distribution of cosine similarity for each relation"""
    relations = ["synonym", "antonym", "hypernym", "random"]
    names = list(dict.fromkeys(similarities["embeddings"]))
    fig, axes = plt.subplots(1, len(names), figsize=(2.6 * len(names), 3.2), sharey=True, squeeze=False)
    rng = np.random.default_rng(0)
    for ax, name in zip(axes[0], names):
        part = similarities[similarities["embeddings"] == name]
        for i, relation in enumerate(relations):
            values = part.loc[part["relation"] == relation, "cosine"].to_numpy()
            ax.scatter(i + rng.uniform(-0.2, 0.2, len(values)), values, s=4, color=MUTED, alpha=0.5, linewidths=0)
            ax.plot([i - 0.3, i + 0.3], [np.median(values)] * 2, color=INK, linewidth=2.5, solid_capstyle="round")
        ax.set_xticks(range(len(relations)), relations, rotation=30, ha="right")
        ax.set_title(name, fontsize=9)
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("cosine similarity (bar: median)")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    if save_as:
        fig.savefig(save_path(save_as), dpi=200, bbox_inches="tight")
    plt.show()


def plot_feature_by_label(frame, features, labels, title, save_as=None):
    """density of each feature, one line per gold label"""
    fig, axes = plt.subplots(1, len(features), figsize=(4 * len(features), 2.8), squeeze=False)
    bins = np.linspace(0, 1, 26)
    for ax, feature in zip(axes[0], features):
        for label, color in LABEL_COLORS.items():
            values = frame.loc[np.asarray(labels) == label, feature]
            hist, edges = np.histogram(values, bins=bins, density=True)
            ax.plot((edges[:-1] + edges[1:]) / 2, hist, color=color, linewidth=2, label=label)
        ax.set_title(feature, fontsize=10)
        ax.set_yticks([])
    axes[0][0].legend(fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    if save_as:
        fig.savefig(save_path(save_as), dpi=200, bbox_inches="tight")
    plt.show()


# ---------------------------------------------------------------------------------------------------------------------
# Sections 3-5: training behaviour, data size, variance
# ---------------------------------------------------------------------------------------------------------------------

def plot_training_curves(names, fold=0, num_premises=ALL_PREMISES, ncols=3, save_as=None):
    """
    training vs held-out loss per epoch (the held-out premises used for early stopping), one panel per system,
    ncols panels per row (e.g. one row per encoder family)
    """
    names = [n for n in names if fold in nli.load_results(n, results_dir("cv", num_premises))]
    if not names:
        print("no results yet")
        return
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 2.7 * nrows), squeeze=False, sharey=True)
    for ax, name in zip(axes.flat, names):
        result = nli.load_results(name, results_dir("cv", num_premises))[fold]
        history = pd.DataFrame(result["history"])
        ax.plot(history["epoch"], history["train_loss"], color=MUTED, linewidth=2, marker="o", markersize=3,
                label="training")
        ax.plot(history["epoch"], history["held_out_loss"], color=INK, linewidth=2, marker="o", markersize=3,
                label="held out")
        ax.axvline(result["best_epoch"], color=INK_2, linewidth=1, linestyle=":")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("epoch")
    for ax in list(axes.flat)[len(names):]:
        ax.set_visible(False)
    for row in axes:
        row[0].set_ylabel("loss (NLL per pair)")
    axes[0][0].legend(fontsize=8)
    fig.suptitle("Training curves, fold 0 (dotted: epoch kept by early stopping)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    if save_as:
        fig.savefig(save_path(save_as), dpi=200, bbox_inches="tight")
    plt.show()


def learning_curve(names, sizes, seeds=(0,)):
    """long table (system, premises, fold, accuracy) for every sample size that has results"""
    rows = []
    for size in sizes:
        for name, accs in nli.accuracies(names, results_dir("cv", size), folds_for(seeds), strict=False).items():
            rows += [dict(system=name, premises=size, fold=f, accuracy=a) for f, a in enumerate(accs)]
    return pd.DataFrame(rows)


def plot_learning_curve(curve, save_as=None):
    """mean accuracy per training size (band: min-max over folds), each line labelled at its right end"""
    if curve.empty:
        print("no results yet")
        return
    fig, ax = plt.subplots(figsize=(7.5, 4))
    styles = [dict(color=INK, linestyle="-"), dict(color=INK_2, linestyle="--"), dict(color=MUTED, linestyle="-"),
              dict(color=MUTED, linestyle=":")]
    order = curve.groupby("system")["accuracy"].mean().sort_values(ascending=False).index
    for name, style in zip(order, styles * 3):
        part = curve[curve["system"] == name]
        means = part.groupby("premises")["accuracy"].agg(["mean", "min", "max"])
        ax.plot(means.index, means["mean"], marker="o", linewidth=2.2, markersize=5, **style)
        ax.fill_between(means.index, means["min"], means["max"], color=style["color"], alpha=0.12, linewidth=0)
        ax.annotate(f"{name}  {means['mean'].iloc[-1]:.1%}", (means.index[-1], means["mean"].iloc[-1]),
                    xytext=(8, 0), textcoords="offset points", va="center", fontsize=9, color=style["color"])
    sizes = sorted(curve["premises"].unique())
    ax.set_xscale("log")
    ax.set_xticks(sizes, [f"{s / 1000:.0f}k" for s in sizes])
    ax.minorticks_off()
    ax.yaxis.set_major_locator(MultipleLocator(0.02))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("training premises (log scale; ~3 pairs each)")
    ax.set_ylabel("cross-validated accuracy (5 folds)")
    ax.set_title("How much data does each encoder need?")
    if save_as:
        fig.savefig(save_path(save_as), dpi=200, bbox_inches="tight")
    plt.show()


def variance_decomposition(base, seed_variants, num_premises=ALL_PREMISES):
    """
    Two sources of noise on the same 5 folds: which premises land in which fold (fold variance) and the random
    initialisation / shuffling of training (seed variance). Returns the accuracy grid (fold x init seed) and a summary.
    """
    grid = pd.DataFrame(nli.accuracies([base] + seed_variants, results_dir("cv", num_premises), range(NUM_FOLDS),
                                       strict=False))
    if grid.empty:
        return grid, pd.DataFrame()
    summary = pd.Series({
        "std over folds (same init seed), mean": grid.std(axis=0, ddof=1).mean(),
        "std over init seeds (same fold), mean": grid.std(axis=1, ddof=1).mean(),
        "range of fold means over init seeds": grid.mean(axis=0).max() - grid.mean(axis=0).min(),
    }).to_frame("accuracy")
    return grid, summary


# ---------------------------------------------------------------------------------------------------------------------
# Section 6: error analysis on devtest, HANS, word order
# ---------------------------------------------------------------------------------------------------------------------

def eval_logprobs(name, set_name, folds=range(NUM_FOLDS), num_premises=ALL_PREMISES):
    """array (folds, items, 3) of log-probabilities that each fold model assigns on an eval set"""
    results = nli.load_results(name, results_dir("cv", num_premises))
    return np.stack([results[f]["eval"][set_name] for f in folds if f in results])


def correctness_frame(names, labels, set_name="devtest", folds=range(NUM_FOLDS), num_premises=ALL_PREMISES):
    """long table: one row per (system, fold model, item) with the prediction and whether it is correct"""
    rows = []
    labels = np.asarray(labels)
    for name in names:
        logprobs = eval_logprobs(name, set_name, folds, num_premises)
        for f, lp in enumerate(logprobs):
            pred = lp.argmax(-1)
            rows.append(pd.DataFrame({"system": name, "fold": f, "item": np.arange(len(labels)),
                                      "pred": pred, "correct": (pred == labels).astype(int)}))
    return pd.concat(rows, ignore_index=True)


def accuracy_by(correctness, groups, group_name):
    """accuracy per system for each value of an item-level grouping (e.g. antonym pair yes/no)"""
    frame = correctness.assign(**{group_name: np.asarray(groups)[correctness["item"]]})
    return frame.pivot_table(index=group_name, columns="system", values="correct", aggfunc="mean")


def hans_table(names, hans, folds=range(NUM_FOLDS), num_premises=ALL_PREMISES):
    """
    HANS accuracy per heuristic and gold label (entailment / non-entailment), averaged over the fold models.
    A model that follows the overlap heuristic is near 100% on entailment and near 0% on non-entailment.
    """
    rows = []
    for name in names:
        logprobs = eval_logprobs(name, "hans", folds, num_premises)
        predicted_entailment = logprobs.argmax(-1) == 0
        correct = predicted_entailment == (hans["label_name"].to_numpy() == "entailment")
        frame = hans[["heuristic", "label_name"]].assign(correct=correct.mean(0))
        rows.append(frame.groupby(["heuristic", "label_name"])["correct"].mean().rename(name))
    return pd.concat(rows, axis=1)


def word_order_table(names, labels, folds=range(NUM_FOLDS), num_premises=ALL_PREMISES):
    """devtest accuracy with the original vs shuffled hypothesis word order (embed-and-pool cannot notice)"""
    rows = {}
    for name in names:
        original = eval_logprobs(name, "devtest", folds, num_premises).argmax(-1) == np.asarray(labels)
        shuffled = eval_logprobs(name, "devtest shuffled hypothesis", folds, num_premises).argmax(-1) == np.asarray(labels)
        rows[name] = {"original order": original.mean(), "shuffled hypothesis": shuffled.mean(),
                      "drop": original.mean() - shuffled.mean()}
    return pd.DataFrame(rows).T


def final_table(names, num_premises=ALL_PREMISES):
    import json
    rows = {}
    for name in names:
        path = nli.system_dir(name, results_dir("final", num_premises)).with_suffix(".npz")
        if path.exists():
            rows[name] = json.loads(str(np.load(path)["meta"]))["accuracy"]
        else:
            print(f"no final evaluation yet for {name} (run the experiment cell above)")
    return pd.DataFrame(rows).T


def plot_hans(table, title="HANS: accuracy per heuristic (dot: entailed pairs, ring: non-entailed pairs)", save_as=None):
    """
    The output of hans_table as a dot plot: one panel per heuristic, one row per system. A model that follows the
    overlap shortcut has its dot near 100% and its ring near 0%; a model without the shortcut has both near 100%.
    """
    heuristics = list(dict.fromkeys(table.index.get_level_values("heuristic")))
    names = list(table.columns)
    fig, axes = plt.subplots(1, len(heuristics), figsize=(3.4 * len(heuristics), 0.45 * len(names) + 1.4),
                             sharey=True, squeeze=False)
    for ax, heuristic in zip(axes[0], heuristics):
        for row, name in enumerate(names):
            entailed = table.loc[(heuristic, "entailment"), name]
            other = table.loc[(heuristic, "non-entailment"), name]
            ax.plot([other, entailed], [row, row], color=GRID, linewidth=3, zorder=1)
            ax.scatter(entailed, row, s=45, color=LABEL_COLORS["entailment"], zorder=2)
            ax.scatter(other, row, s=45, facecolors="white", edgecolors=LABEL_COLORS["neutral"], linewidths=1.8, zorder=2)
        ax.axvline(0.5, color=INK_2, linewidth=1, linestyle=":")
        ax.set_xlim(-0.04, 1.04)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_title(heuristic.replace("_", " "), fontsize=10)
        ax.grid(axis="y", visible=False)
    axes[0][0].set_yticks(range(len(names)), names)
    axes[0][0].set_ylim(len(names) - 0.5, -0.5)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    if save_as:
        fig.savefig(save_path(save_as), dpi=200, bbox_inches="tight")
    plt.show()


def plot_word_order(table, title="Devtest accuracy with the original vs shuffled hypothesis", save_as=None):
    """the output of word_order_table as a dumbbell plot: grey = shuffled hypothesis, black = original order"""
    table = table.sort_values("original order", ascending=False)
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(table) + 1.3))
    for row, (name, values) in enumerate(table.iterrows()):
        ax.plot([values["shuffled hypothesis"], values["original order"]], [row, row], color=GRID, linewidth=4, zorder=1)
        ax.scatter(values["shuffled hypothesis"], row, s=45, color=MUTED, zorder=2, label="shuffled hypothesis" if row == 0 else None)
        ax.scatter(values["original order"], row, s=45, color=INK, zorder=3, label="original order" if row == 0 else None)
        ax.text(1.01, row, f"{-round(100 * values['drop'], 1) + 0:+.1f} pp", transform=ax.get_yaxis_transform(), va="center",
                fontsize=9, color=INK_2)
    part1.nli._style_rows(ax, list(table.index))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("devtest accuracy (mean of the 5 fold models)", color=INK_2)
    ax.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    ax.set_title(title, pad=24)
    if save_as:
        fig.savefig(save_path(save_as), dpi=200, bbox_inches="tight")
    plt.show()
