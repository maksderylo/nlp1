"""
Does basal beat our previous models? basal next to projects 1-3 on exactly the same pairs.

Every system is read in part 3's results format and scored with part 3's own metrics (part3/analysis.py): accuracy
on every set, the Bayesian correlated t-test on the 5 cv folds (Benavoli et al., 2017; ROPE +-1 point, as part 3),
a paired bootstrap on the untouched test set, calibration (ECE), selective prediction (accuracy of the most confident
half, AURC) and, for basal, how often its answer changes with the order of the options.

    python -m part4.compare --name basal-2.0-mini           # tables and figures to part4/results/<name>/
    python -m part4.compare --name basal-2.0-mini basal-3.0-mini basal-3.0-max --finetuned basal-2.0-mini-lora
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from part3 import analysis as a3

from . import data
from .run_basal import LP, RESULTS_DIR, VARIANTS

SETS = ["devtest", "test_matched", "mismatched", "snli", "hans", "devtest_overlap_distractor",
        "devtest_negation_distractor"]
SET_LABELS = {"cv": "cv (5 folds)", "devtest": "devtest", "test_matched": "test", "mismatched": "unseen genres",
              "snli": "SNLI", "hans": "HANS", "devtest_overlap_distractor": "+ true is true",
              "devtest_negation_distractor": "+ false is not true"}
ROPE = 0.01


def basal_system(name, variant):
    return a3.System(f"{name} ({variant})", RESULTS_DIR / name / variant, "basal")


def finetuned_system(name, variant="definitions"):
    """basal fine-tuned per fold (snellius/finetune.job): fold k is scored on cv{k}, the 5 adapters on the rest"""
    dirs = [RESULTS_DIR / name / f"fold-{k}" / variant for k in range(data.NUM_FOLDS)]
    if not all(d.exists() for d in dirs):
        return None
    return a3.System(f"{name} ({variant})", dirs, "basal")


def selected_variant(name):
    """the variant with the best accuracy on the tuning set (as part 3 chose its prompts)"""
    tune = {v: a3.accuracy(a3.read(RESULTS_DIR / name / v / "tune.parquet"), "tune")
            for v in VARIANTS if (RESULTS_DIR / name / v / "tune.parquet").exists()}
    return max(tune, key=tune.get), tune


def bayes_cv(acc_a, acc_b, rope=ROPE):
    """as part3.analysis.bayes_cv, with baycomp directly (no project 2 repository needed)"""
    import baycomp
    from scipy import stats as st
    t = baycomp.CorrelatedTTest(np.array(acc_a), np.array(acc_b), rope=0.0, runs=1)
    mean, std, df = t.mean, np.sqrt(t.var), t.df
    dist = st.t(df, loc=mean, scale=std)
    low, high = dist.interval(0.95)
    return dict(diff=mean, low=low, high=high, p_a=dist.cdf(-rope), p_tie=dist.cdf(rope) - dist.cdf(-rope),
                p_b=1 - dist.cdf(rope))


def accuracy_table(systems):
    rows = {}
    for s in systems:
        row = {"cv": np.mean(s.cv()) if s.cv() is not None else np.nan}
        for k in SETS:
            row[k] = np.mean([a3.accuracy(f, k) for f in s.frames(k)]) if s.available(k) else np.nan
        rows[s.label] = row
    return pd.DataFrame(rows).T.rename(columns=SET_LABELS)


def comparisons(basal, references):
    rows = []
    for ref in references:
        row = {"basal vs": ref.label}
        if basal.cv() is not None and ref.cv() is not None:
            r = bayes_cv(ref.cv(), basal.cv())
            row.update({"cv diff": r["diff"], "cv 95% HDI": f"[{r['low']:+.3f}, {r['high']:+.3f}]",
                        "P(basal better)": r["p_b"], "P(tie)": r["p_tie"], "P(basal worse)": r["p_a"]})
        if basal.available("test_matched") and ref.available("test_matched"):
            d, lo, hi = a3.paired(ref, basal, "test_matched")
            row.update({"test diff": d, "test 95% CI": f"[{lo:+.3f}, {hi:+.3f}]"})
        rows.append(row)
    return pd.DataFrame(rows)


def calibration_table(systems, sets=("devtest", "snli", "hans", "devtest_negation_distractor")):
    rows = {}
    for s in systems:
        row = {}
        for k in sets:
            if s.available(k):
                res = s.results(k)
                row[f"ECE {SET_LABELS[k]}"] = a3.ece(res, k)
                row[f"top-50% acc {SET_LABELS[k]}"] = a3.selective_accuracy(res, k, 0.5)
        rows[s.label] = row
    return pd.DataFrame(rows).T


def hans_table(systems):
    """HANS accuracy per heuristic and gold label (McCoy et al., 2019), and how often each system says entailment"""
    hans = data.load("hans")
    rows = {}
    for s in systems:
        if not s.available("hans"):
            continue
        p = a3.probabilities(s.results("hans"), "hans")
        says = p[:, 0] > p[:, 1]
        gold = hans["label"].to_numpy() == 0
        row = {"says entailment": says.mean()}
        for heur in sorted(hans["heuristic"].unique()):
            for g, gname in [(True, "ent"), (False, "non-ent")]:
                m = (hans["heuristic"].to_numpy() == heur) & (gold == g)
                row[f"{heur} {gname}"] = (says[m] == g).mean()
        rows[s.label] = row
    return pd.DataFrame(rows).T


def order_table(name, sets=("devtest", "test_matched")):
    """basal's guidelines question in all 6 option orders: accuracy per order, flip rate, neutral share"""
    out = {}
    base = RESULTS_DIR / name / "orders"
    for k in sets:
        dirs = sorted(d for d in base.glob("*") if (d / f"{k}.parquet").exists()) if base.exists() else []
        if len(dirs) < 2:
            continue
        frames = {d.name: a3.read(d / f"{k}.parquet") for d in dirs}
        preds = np.stack([f[LP].to_numpy().argmax(1) for f in frames.values()])
        gold = next(iter(frames.values()))["label"].to_numpy()
        accs = (preds == gold).mean(1)
        mean_p = np.mean([np.exp(f[LP].to_numpy()) for f in frames.values()], 0)
        out[k] = {"orders": len(frames), "accuracy min": accs.min(), "accuracy max": accs.max(),
                  "pairs whose answer changes": float((preds != preds[0]).any(0).mean()),
                  "neutral share min": float((preds == 1).mean(1).min()),
                  "neutral share max": float((preds == 1).mean(1).max()),
                  "order-averaged accuracy": float((mean_p.argmax(1) == gold).mean())}
    return pd.DataFrame(out).T


def plot_accuracies(acc, path, highlight):
    from matplotlib.lines import Line2D
    cols = [c for c in acc.columns if acc[c].notna().any()]
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(acc) + 1.8))
    markers = dict(zip(cols, "osD^v<>p"))
    colors = dict(zip(cols, plt.get_cmap("tab10").colors))
    for i, (label, row) in enumerate(acc.iloc[::-1].iterrows()):
        if label.startswith(highlight):
            ax.axhspan(i - 0.45, i + 0.45, color="#B4501C", alpha=0.10, lw=0)
        for c in cols:
            if not np.isnan(row[c]):
                ax.scatter(row[c], i, marker=markers[c], s=40, color=colors[c], alpha=0.9, edgecolor="white", lw=0.5)
    ax.set_yticks(range(len(acc)), acc.index[::-1])
    ax.axvline(0.5, color="grey", lw=0.8, ls=":")
    ax.set_xlabel("accuracy (dotted line: chance on HANS)")
    handles = [Line2D([], [], marker=markers[c], color=colors[c], ls="", ms=7, label=c) for c in cols]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.09), fontsize=8, ncol=len(cols),
              frameon=False)
    ax.set_title("basal next to projects 1-3 on the same pairs")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_reliability_and_coverage(systems, path, set_name="devtest"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for s in systems:
        if not s.available(set_name):
            continue
        res = s.results(set_name)
        rel = a3.reliability(res, set_name)
        axes[0].plot(rel["confidence"], rel["accuracy"], marker="o", ms=3, label=s.label,
                     lw=2.2 if s.kind == "basal" else 1.2)
        cov, acc = a3.risk_coverage(res, set_name)
        axes[1].plot(cov, acc, label=s.label, lw=2.2 if s.kind == "basal" else 1.2)
    axes[0].plot([0, 1], [0, 1], color="grey", ls=":", lw=1)
    axes[0].set(xlabel="confidence (top-label probability)", ylabel="accuracy", title=f"reliability ({set_name})")
    axes[1].set(xlabel="coverage (share of pairs answered, most confident first)", ylabel="accuracy",
                title=f"selective prediction ({set_name})")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", nargs="+", default=["basal-2.0-mini"])
    ap.add_argument("--finetuned", nargs="*", default=[], help="e.g. basal-2.0-mini-lora (5 fold folders)")
    args = ap.parse_args()

    previous = a3.main_systems()
    by_label = {s.label: s for s in previous}
    references = [by_label[k] for k in ["P2 BiLSTM", "Qwen2.5-0.5B 0-shot", "Qwen2.5-1.5B 0-shot",
                                        "Qwen2.5-1.5B few-shot", "Qwen2.5-0.5B + LoRA"] if k in by_label]
    basal_systems, report = [], {}
    for name in args.name:
        variant, tune = selected_variant(name)
        report[name] = {"tune accuracy per variant": tune, "selected": variant}
        basal_systems.append(basal_system(name, variant))
    for name in args.finetuned:
        ft = finetuned_system(name)
        if ft is None:
            print(f"{name}: not all 5 folds are there yet, left out")
        else:
            basal_systems.append(ft)
    systems = previous + basal_systems

    names = args.name + args.finetuned
    out = RESULTS_DIR / ("-vs-".join(names) if len(names) > 1 else names[0])
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    acc = accuracy_table(systems)
    cal = calibration_table(systems)
    tables = {"accuracy": acc, "calibration": cal, "HANS by heuristic": hans_table(systems)}
    for b in basal_systems:
        tables[f"comparison {b.label}"] = comparisons(b, references)
    for name in args.name:
        orders = order_table(name)
        if len(orders):
            tables[f"option orders {name}"] = orders
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    md = []
    for title, t in tables.items():
        print(f"\n== {title}\n{t.round(3).to_string()}")
        md.append(f"## {title}\n\n{t.round(3).to_markdown()}\n")
    (out / "report.md").write_text(f"# {', '.join(args.name)} vs projects 1-3\n\n```json\n"
                                   f"{json.dumps(report, indent=2)}\n```\n\n" + "\n".join(md))
    plot_accuracies(acc, figs / "accuracy.png", highlight="basal")
    plot_reliability_and_coverage(
        [by_label[k] for k in ["P2 BiLSTM", "Qwen2.5-1.5B 0-shot", "Qwen2.5-0.5B + LoRA"] if k in by_label]
        + basal_systems, figs / "reliability_coverage.png")
    print("\nwritten:", out / "report.md", figs)


if __name__ == "__main__":
    main()
