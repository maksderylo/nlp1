"""
Everything part3/project.ipynb computes from the result files: metrics, comparisons with uncertainty, calibration,
selective prediction, paraphrase consistency, resources, and the plots. No model is loaded here.

Result files (part3/results/...): one parquet per (system, evaluation set), one row per pair, with the log-probability
of each label (lp_entailment, lp_neutral, lp_contradiction), the gold label, and for prompted/fine-tuned models the
probability mass the model put on the answer tokens (label_mass) and the run's metadata in a .json next to it.
"""
import json
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as st

from . import prepare, prior

RESULTS = prepare.RESULTS_DIR
LABELS = prepare.LABELS
LP = [f"lp_{l}" for l in LABELS]
CV_SETS = [f"cv{k}" for k in range(prepare.NUM_FOLDS)]
A100_SBU_PER_HOUR = 128  # Snellius: one A100 (a quarter node with 18 cores)

# colours: one per kind of system, the same in every plot
COLORS = {"prior": "#7A7F8A", "prompt": "#1F5AA6", "fewshot": "#5B8FD1", "lora": "#B4501C", "full": "#7A2E0E",
          "other": "#2E7D5B"}


# ---------------------------------------------------------------------------------------------------------------------
# Systems and their result files
# ---------------------------------------------------------------------------------------------------------------------

class System:
    """
    A classifier with results on (some) evaluation sets. folds: for LoRA, one directory per fold (fold k's adapter is
    scored on cv{k}; on the other sets, the 5 adapters give 5 accuracies, and their averaged probabilities give one
    prediction per pair). label: the name in tables and plots.
    """

    def __init__(self, label, dirs, kind):
        self.label, self.kind = label, kind
        self.dirs = [Path(d) for d in (dirs if isinstance(dirs, (list, tuple)) else [dirs])]

    def __repr__(self):
        return f"System({self.label!r})"

    def available(self, set_name):
        if set_name in CV_SETS and len(self.dirs) > 1:
            return (self.dirs[int(set_name[2:])] / f"{set_name}.parquet").exists()
        return all((d / f"{set_name}.parquet").exists() for d in self.dirs)

    def frames(self, set_name):
        if set_name in CV_SETS and len(self.dirs) > 1:
            return [read(self.dirs[int(set_name[2:])] / f"{set_name}.parquet")]
        return [read(d / f"{set_name}.parquet") for d in self.dirs]

    def results(self, set_name):
        """one frame per pair; with several adapters, the average of their probabilities"""
        frames = self.frames(set_name)
        if len(frames) == 1:
            return frames[0]
        out = frames[0].copy()
        probs = np.mean([np.exp(f[LP].to_numpy()) for f in frames], axis=0)
        out[LP] = np.log(np.clip(probs, 1e-12, None))
        return out

    def meta(self, set_name):
        metas = []
        for d in self.dirs:
            path = d / f"{set_name}.json"
            if path.exists():
                metas.append(json.loads(path.read_text()))
        return metas

    def accuracies(self, set_name):
        """one accuracy per adapter/run (a single number for prompted and project 1/2 systems)"""
        return [accuracy(f, set_name) for f in self.frames(set_name)]

    def cv(self):
        return [accuracy(self.frames(s)[0], s) for s in CV_SETS] if all(self.available(s) for s in CV_SETS) else None


@lru_cache(maxsize=4096)
def _read(path, mtime):
    return pd.read_parquet(path)


def read(path):
    path = Path(path)
    return _read(str(path), path.stat().st_mtime)


def prior_system(name):
    return System(prior.PRIOR_SYSTEMS[name], RESULTS / "prior" / name.replace("/", "__").replace(" ", "_"), "prior")


def prompt_run(model, run_name, label=None, kind="prompt"):
    return System(label or f"{model} {run_name}", RESULTS / "prompting" / model / run_name, kind)


def selection(model):
    path = RESULTS / "prompting" / model / "selected.json"
    return json.loads(path.read_text()) if path.exists() else None


def lora_final():
    path = RESULTS / "lora" / "selected.json"
    if not path.exists():
        return None
    name = json.loads(path.read_text())["name"]
    dirs = [RESULTS / "lora" / "final" / name / f"fold-{k}" for k in range(prepare.NUM_FOLDS)]
    return System("Qwen2.5-0.5B + LoRA", dirs, "lora") if all(d.exists() for d in dirs) else None


MODEL_LABELS = {"qwen2.5-0.5b": "Qwen2.5-0.5B", "smollm2-360m": "SmolLM2-360M", "qwen2.5-1.5b": "Qwen2.5-1.5B"}


def main_systems():
    """the systems of the comparison: projects 1/2, the selected prompts of each LLM, the fine-tuned model"""
    systems = [prior_system(n) for n in prior.PRIOR_SYSTEMS]
    for model, label in MODEL_LABELS.items():
        sel = selection(model)
        if sel is None:
            continue
        systems.append(prompt_run(model, sel["names"]["zero_shot"], f"{label} 0-shot", "prompt"))
        systems.append(prompt_run(model, sel["names"]["few_shot"], f"{label} few-shot", "fewshot"))
    lora = lora_final()
    if lora is not None:
        systems.append(lora)
    return systems


# ---------------------------------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------------------------------

def predictions(results):
    if "pred" in results:
        return results["pred"].to_numpy()
    return results[LP].to_numpy().argmax(1)


def correct(results, set_name):
    pred, gold = predictions(results), results["label"].to_numpy()
    if set_name.startswith("hans"):
        return (pred == 0) == (gold == 0)
    return pred == gold


def accuracy(results, set_name):
    return float(correct(results, set_name).mean())


def macro_f1(results, set_name):
    from sklearn.metrics import f1_score
    pred, gold = predictions(results), results["label"].to_numpy()
    if set_name.startswith("hans"):
        return float(f1_score(gold == 0, pred == 0, average="macro"))
    return float(f1_score(gold, pred, average="macro", labels=[0, 1, 2]))


def probabilities(results, set_name=None):
    p = np.exp(results[LP].to_numpy())
    p = p / p.sum(1, keepdims=True)
    if set_name is not None and set_name.startswith("hans"):  # 2-way: entailment vs the rest
        p = np.stack([p[:, 0], p[:, 1:].sum(1)], 1)
    return p


def gold(results, set_name):
    y = results["label"].to_numpy()
    return (y != 0).astype(int) if set_name.startswith("hans") else y


def table(systems, sets, metric=accuracy):
    """systems x sets; NaN where a result is missing"""
    rows = {}
    for s in systems:
        rows[s.label] = {k: (np.mean([metric(f, k) for f in s.frames(k)]) if s.available(k) else np.nan) for k in sets}
    return pd.DataFrame(rows).T[sets]


# ---------------------------------------------------------------------------------------------------------------------
# Uncertainty
# ---------------------------------------------------------------------------------------------------------------------

def bayes_cv(a, b, rope=0.01):
    """Bayesian correlated t-test (Benavoli et al., 2017) on the 5 fold accuracies, as in projects 1/2"""
    analysis = prior.load("part1.analysis")
    posterior = analysis.BenavoliCorrelatedT(a, b, runs=1)
    p_a, p_tie, p_b = posterior.probs(rope)
    low, high = st.t(posterior.df, loc=posterior.mean_diff, scale=posterior.std).interval(0.95)
    return dict(diff=posterior.mean_diff, low=low, high=high, p_a=p_a, p_tie=p_tie, p_b=p_b)


def compare_cv(systems, pairs, rope=0.01):
    by_label = {s.label: s for s in systems}
    rows = []
    for a, b in pairs:
        if by_label[a].cv() is None or by_label[b].cv() is None:
            continue
        r = bayes_cv(by_label[a].cv(), by_label[b].cv(), rope)
        rows.append({"A": a, "B": b, "mean diff (B-A)": r["diff"], "95% HDI low": r["low"], "95% HDI high": r["high"],
                     "P(A better)": r["p_a"], "P(tie)": r["p_tie"], "P(B better)": r["p_b"]})
    return pd.DataFrame(rows)


def bootstrap_interval(correct_a, correct_b=None, n=10_000, seed=0):
    """95% interval of an accuracy (or of the paired difference b - a) by resampling pairs"""
    rng = np.random.default_rng(seed)
    x = correct_a.astype(float) if correct_b is None else correct_b.astype(float) - correct_a.astype(float)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    samples = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def accuracy_interval(system, set_name):
    return bootstrap_interval(correct(system.results(set_name), set_name))


def paired(system_a, system_b, set_name):
    return bootstrap_interval(correct(system_a.results(set_name), set_name), correct(system_b.results(set_name), set_name))


# ---------------------------------------------------------------------------------------------------------------------
# Calibration and selective prediction
# ---------------------------------------------------------------------------------------------------------------------

def ece(results, set_name, bins=15):
    """expected calibration error of the top-label confidence"""
    p, y = probabilities(results, set_name), gold(results, set_name)
    confidence, pred = p.max(1), p.argmax(1)
    hit = pred == y
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        inside = (confidence > lo) & (confidence <= hi)
        if inside.any():
            total += inside.mean() * abs(hit[inside].mean() - confidence[inside].mean())
    return float(total)


def reliability(results, set_name, bins=10):
    p, y = probabilities(results, set_name), gold(results, set_name)
    confidence, hit = p.max(1), p.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        inside = (confidence > lo) & (confidence <= hi)
        if inside.sum() >= 10:
            rows.append(dict(confidence=confidence[inside].mean(), accuracy=hit[inside].mean(), n=int(inside.sum())))
    return pd.DataFrame(rows)


def risk_coverage(results, set_name):
    """accuracy on the c% most confident pairs, for every coverage c (selective prediction)"""
    p, y = probabilities(results, set_name), gold(results, set_name)
    order = np.argsort(-p.max(1), kind="stable")
    hit = (p.argmax(1) == y)[order]
    coverage = np.arange(1, len(hit) + 1) / len(hit)
    return coverage, np.cumsum(hit) / np.arange(1, len(hit) + 1)


def selective_accuracy(results, set_name, coverage):
    cov, acc = risk_coverage(results, set_name)
    return float(acc[min(len(acc) - 1, int(np.ceil(coverage * len(acc))) - 1)])


def aurc(results, set_name):
    """area under the risk-coverage curve (lower is better)"""
    cov, acc = risk_coverage(results, set_name)
    return float(np.mean(1 - acc))


def contextual_calibration(system, set_name):
    """Zhao et al. (2021): divide by the label distribution of content-free inputs, renormalise"""
    results = system.results(set_name)
    metas = system.meta(set_name)
    if not metas or "content_free_logprobs" not in metas[0]:
        return None
    cf = np.exp(np.array(metas[0]["content_free_logprobs"])).mean(0)
    p = np.exp(results[LP].to_numpy()) / cf
    out = results.copy()
    out[LP] = np.log(p / p.sum(1, keepdims=True))
    return out


def ensemble(systems, set_name):
    """average of the label probabilities of several prompts (a prompt ensemble)"""
    frames = [s.results(set_name) for s in systems]
    out = frames[0].copy()
    out[LP] = np.log(np.mean([probabilities(f) for f in frames], axis=0))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Paraphrases
# ---------------------------------------------------------------------------------------------------------------------

def paraphrase_table(method):
    path = RESULTS / "paraphrases" / f"{method}.parquet"
    if not path.exists():
        return None
    t = pd.read_parquet(path)
    t["changed"] = t["text"].str.strip().str.lower() != t["paraphrase"].str.strip().str.lower()
    t["word_change"] = [1 - jaccard(a, b) for a, b in zip(t["text"], t["paraphrase"])]
    t["mutual_entailment"] = np.minimum(t["entail_forward"], t["entail_backward"])
    t["verified"] = t["mutual_entailment"] > 0.5
    return t


def jaccard(a, b):
    import re
    wa, wb = set(re.findall(r"\w+", a.lower())), set(re.findall(r"\w+", b.lower()))
    return len(wa & wb) / max(1, len(wa | wb))


def paraphrase_effect(system, method, side, verified_only=False):
    """consistency (same prediction as on the original pair) and accuracy, original vs paraphrased"""
    para_set = f"devtest_para_{method}_{side}"
    if not (system.available(para_set) and system.available("devtest")):
        return None
    original, para = system.results("devtest"), system.results(para_set)
    keep = np.ones(len(para), dtype=bool)
    table_ = paraphrase_table(method)
    if table_ is not None:
        info = table_[table_["side"] == side].set_index("text")
        texts = prepare.load_eval("devtest")[side] if (prepare.EVAL_DIR / "devtest.parquet").exists() else None
        if texts is not None:
            changed = info.loc[texts, "changed"].to_numpy()
            verified = info.loc[texts, "verified"].to_numpy()
            keep = changed & (verified if verified_only else True)
    same = predictions(original)[keep] == predictions(para)[keep]
    return dict(pairs=int(keep.sum()), consistency=float(same.mean()),
                accuracy_original=float(correct(original, "devtest")[keep].mean()),
                accuracy_paraphrased=float(correct(para, para_set)[keep].mean()))


# ---------------------------------------------------------------------------------------------------------------------
# Resources
# ---------------------------------------------------------------------------------------------------------------------

def inference_cost(system, set_name="devtest"):
    """seconds per 1,000 pairs on one A100 (from the run's metadata)"""
    metas = system.meta(set_name)
    if not metas or "stats" not in metas[0]:
        return None
    s = metas[0]["stats"]
    return dict(seconds_per_1k=1000 * s["seconds"] / s["prompts"], mean_prompt_tokens=s.get("mean_prompt_tokens"),
                peak_memory_gb=s.get("peak_memory_gb"))


def lora_runs(kind="sweep"):
    rows = []
    for meta_path in sorted((RESULTS / "lora" / kind).glob("**/meta.json")):
        meta = json.loads(meta_path.read_text())
        d = meta_path.parent
        row = dict(run=meta["name"], dir=str(d), **meta["run"], trainable=meta["trainable_parameters"],
                   total=meta["total_parameters"], train_minutes=meta["train_seconds"] / 60,
                   peak_memory_gb=meta["train_peak_memory_gb"], pairs_per_second=meta["pairs_per_second"],
                   fold=meta["fold"])
        for s in ["tune", "cv0"] + ([f"cv{meta['fold']}"] if kind == "final" else []):
            if (d / f"{s}.parquet").exists():
                row[f"{s} accuracy"] = accuracy(read(d / f"{s}.parquet"), s)
        rows.append(row)
    return pd.DataFrame(rows)


def sbu(seconds):
    return seconds / 3600 * A100_SBU_PER_HOUR


# ---------------------------------------------------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------------------------------------------------

def style(ax, grid="x"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid, color="#DDDDDD", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_intervals(rows, title, xlabel="accuracy", reference=None, ax=None, xlim=None):
    """rows: list of (label, mean, low, high, color); one row each, first on top"""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 0.42 * len(rows) + 1.2))
    for i, (label, mean, low, high, color) in enumerate(rows):
        ax.plot([low, high], [i, i], color=color, linewidth=2.5, alpha=0.6)
        ax.plot(mean, i, "o", color=color, markersize=7)
        ax.annotate(f"{mean:.1%}", (high, i), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    if reference is not None:
        ax.axvline(reference, color="#999999", linestyle="--", linewidth=1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    if xlim:
        ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontsize=11)
    style(ax)
    return ax


def plot_heatmap(frame, title, fmt="{:.1%}", cmap="Blues", ax=None, vmin=None, vmax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(1.15 * frame.shape[1] + 2.5, 0.45 * frame.shape[0] + 1.3))
    values = frame.to_numpy(dtype=float)
    im = ax.imshow(values, cmap=cmap, aspect="auto", vmin=vmin if vmin is not None else np.nanmin(values),
                   vmax=vmax if vmax is not None else np.nanmax(values))
    ax.set_xticks(range(frame.shape[1]), frame.columns, rotation=30, ha="right")
    ax.set_yticks(range(frame.shape[0]), frame.index)
    mid = np.nanmean(values)
    for i in range(frame.shape[0]):
        for j in range(frame.shape[1]):
            if not np.isnan(values[i, j]):
                ax.text(j, i, fmt.format(values[i, j]), ha="center", va="center", fontsize=8.5,
                        color="white" if values[i, j] > mid and cmap in ("Blues", "Oranges", "Greens") else "#172033")
    ax.set_title(title, loc="left", fontsize=11)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    return ax


def color_of(system):
    return COLORS.get(system.kind, COLORS["other"])
