"""
Build every data set part 3 uses (no model is trained here). Run once from the repository root:

    python -m part3.prepare                 # writes part3/data/ (~60 MB, git-ignored; rsync it to Snellius)
    python -m part3.prepare --export-prior  # also: predictions of our project 1/2 models on our evaluation samples

All MNLI rows, folds and dev splits come from projects 1/2 (part3.prior), so every number in part 3 can be paired with
the systems of projects 1 and 2 on exactly the same examples:

- the 5 grouped folds of seed 0 (part1.nli.grouped_splits over all 392,702 training pairs, as in projects 1/2).
  LLM inference on 78k pairs per fold is affordable, but LoRA training on 314k pairs per fold is not, so every
  system is evaluated on a fixed random sample of CV_EVAL_SIZE validation pairs per fold ("cv0".."cv4").
- "tune": TUNE_SIZE training pairs (one per premise, premises outside every cv sample) on which we choose prompts and
  LoRA hyperparameters. It is never used for a reported number, and LoRA never trains on its premises.
- devtest / test_matched: project 2's premise-grouped split of dev matched (part2.nli.split_dev); test_matched is the
  untouched part, used once for the final comparison.
- domain shift: dev mismatched (5 genres MNLI never trains on) and SNLI test (image captions, a different corpus).
- stress tests: HANS (McCoy et al., 2019), devtest with shuffled hypothesis words (project 2's probe, same seed),
  and two label-preserving distractors of Naik et al. (2018) appended to the hypothesis:
  "and true is true" (word overlap) and "and false is not true" (negation).
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import prior

DATA_DIR = prior.PART3_DIR / "data"
EVAL_DIR = DATA_DIR / "eval"
RESULTS_DIR = Path(os.environ.get("PART3_RESULTS_DIR", prior.PART3_DIR / "results"))
LABELS = ["entailment", "neutral", "contradiction"]

NUM_FOLDS = 5
CV_EVAL_SIZE = 2000
TUNE_SIZE = 1500
HANS_PER_SUBCASE = 200  # of 1,000: 6,000 of the 30,000 HANS pairs (inference cost), every subcase kept
SEED = 0

# few-shot demonstrations come from training pairs with short sentences (so 12 demonstrations still fit easily)
DEMO_MAX_PREMISE_WORDS = 30
DEMO_MAX_HYPOTHESIS_WORDS = 15

DISTRACTORS = {
    "devtest_overlap_distractor": "and true is true",
    "devtest_negation_distractor": "and false is not true",
}

# what each evaluation set is for (used by the notebook and the job scripts)
EVAL_SETS = {
    **{f"cv{k}": "in-distribution (fold validation sample)" for k in range(NUM_FOLDS)},
    "devtest": "in-distribution (dev matched, analysis part)",
    "test_matched": "in-distribution (dev matched, untouched test part)",
    "mismatched": "domain shift: unseen MNLI genres",
    "snli": "domain shift: SNLI (image captions)",
    "hans": "stress test: syntactic heuristics (HANS, 2-way)",
    "devtest_shuffled": "stress test: shuffled hypothesis words",
    "devtest_overlap_distractor": "stress test: + 'and true is true'",
    "devtest_negation_distractor": "stress test: + 'and false is not true'",
}


def append_to_hypothesis(hypothesis, phrase):
    """Naik et al. (2018): 'The man sleeps.' -> 'The man sleeps and true is true.'"""
    text = hypothesis.rstrip()
    end = ""
    if text and text[-1] in ".!?":
        text, end = text[:-1].rstrip(), text[-1]
    return f"{text} {phrase}{end or '.'}"


def _frame(df, **extra):
    out = pd.DataFrame({
        "id": np.arange(len(df)),
        "premise": df["premise"].to_numpy(),
        "hypothesis": df["hypothesis"].to_numpy(),
        "label": df["label"].to_numpy().astype(int),
    })
    for k, v in extra.items():
        out[k] = np.asarray(v)
    return out


def build():
    nli = prior.load("part2.nli")
    p1 = prior.load("part1.nli")
    probes = prior.load("part2.probes")
    prepare2 = prior.load("part2.prepare")

    mnli, hans = prepare2.load_tokenized()  # project 2's MNLI frame (same rows, same order) and HANS, tokenized
    train = mnli[mnli["split"] == "train"].reset_index(drop=True)
    assert len(train) == 392_702, len(train)
    groups = train["promptID"].to_numpy()
    splits = p1.grouped_splits(groups, NUM_FOLDS, seeds=(0,))  # the first 5 folds of projects 1/2

    rng = np.random.default_rng(SEED)
    fold_of = np.full(len(train), -1)
    cv_rows = {}
    for k, (_, validation_ids) in enumerate(splits):
        fold_of[validation_ids] = k
        cv_rows[k] = np.sort(rng.choice(validation_ids, size=CV_EVAL_SIZE, replace=False))
    assert (fold_of >= 0).all()

    # tuning pairs: one random hypothesis of TUNE_SIZE premises that are not in any cv sample
    cv_premises = set(groups[np.concatenate(list(cv_rows.values()))])
    candidates = np.array(sorted(set(groups) - cv_premises))
    tune_premises = rng.choice(candidates, size=TUNE_SIZE, replace=False)
    first_row = pd.Series(np.arange(len(train))).groupby(groups).apply(lambda s: s.sample(1, random_state=SEED).iloc[0])
    tune_rows = np.sort(first_row.loc[tune_premises].to_numpy())

    in_cv = np.isin(groups, list(cv_premises))
    in_tune = np.isin(groups, tune_premises)
    words = lambda s: s.str.split().str.len()
    demo_ok = (~in_cv & ~in_tune & (words(train["premise"]) <= DEMO_MAX_PREMISE_WORDS)
               & (words(train["hypothesis"]) <= DEMO_MAX_HYPOTHESIS_WORDS))

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    # training pool for LoRA (+ few-shot demonstrations): every training pair with its fold and flags
    pool = train[["promptID", "premise", "hypothesis", "label", "genre"]].copy()
    pool.insert(0, "row", np.arange(len(train)))
    pool["fold"], pool["tune_premise"], pool["cv_premise"], pool["demo_ok"] = fold_of, in_tune, in_cv, demo_ok
    pool.to_parquet(DATA_DIR / "train.parquet")

    sets = {}
    for k, rows in cv_rows.items():
        sets[f"cv{k}"] = _frame(train.iloc[rows], row=rows, genre=train["genre"].iloc[rows])
    sets["tune"] = _frame(train.iloc[tune_rows], row=tune_rows, genre=train["genre"].iloc[tune_rows])

    dev = mnli[mnli["split"] == "dev matched"]
    devtest, test_matched = nli.split_dev(dev, num_premises=1000, seed=0)  # as project 2
    sets["devtest"] = _frame(devtest, genre=devtest["genre"])
    sets["test_matched"] = _frame(test_matched, genre=test_matched["genre"])
    mismatched = mnli[mnli["split"] == "dev mismatched"]
    sets["mismatched"] = _frame(mismatched, genre=mismatched["genre"])

    from datasets import load_dataset
    snli = load_dataset("stanfordnlp/snli", split="test").to_pandas()
    snli = snli[snli["label"] != -1]
    sets["snli"] = _frame(snli)

    # HANS: label 0 = entailment, 1 = non-entailment (as part2.nli.load_hans); 3-way predictions are mapped to 2-way.
    # HANS_PER_SUBCASE pairs of each of its 30 subcases (every heuristic, both labels), row = position in full HANS
    hans_rows = np.sort(np.concatenate([
        rng.choice(np.flatnonzero(hans["subcase"].to_numpy() == subcase), size=HANS_PER_SUBCASE, replace=False)
        for subcase in sorted(hans["subcase"].unique())]))
    part = hans.iloc[hans_rows]
    sets["hans"] = _frame(part, row=hans_rows, heuristic=part["heuristic"], subcase=part["subcase"],
                          gold=part["label_name"])

    # project 2's word-order probe: the same shuffled tokens (seed 0), joined with spaces for the LLMs
    shuffled = probes.shuffle_tokens(devtest, "hypothesis_tokens", seed=0)
    sets["devtest_shuffled"] = _frame(shuffled.assign(hypothesis=[" ".join(t) for t in shuffled["hypothesis_tokens"]]),
                                      genre=shuffled["genre"])
    for name, phrase in DISTRACTORS.items():
        sets[name] = sets["devtest"].assign(hypothesis=[append_to_hypothesis(h, phrase) for h in sets["devtest"]["hypothesis"]])

    for name, frame in sets.items():
        frame.to_parquet(EVAL_DIR / f"{name}.parquet")
    summary = {name: {"pairs": len(f), "labels": f["label"].value_counts().sort_index().to_dict()} for name, f in sets.items()}
    summary["train pool"] = {"pairs": len(pool), "demo candidates": int(demo_ok.sum()),
                             "tune premises excluded from training": int(in_tune.sum())}
    (DATA_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=int))
    for name, s in summary.items():
        print(f"{name:30s} {s}")
    return sets


# ---------------------------------------------------------------------------------------------------------------------
# Predictions of projects 1/2 on our evaluation sets, in part 3's results format
# ---------------------------------------------------------------------------------------------------------------------

FINAL_SETS = {  # our set name -> name in project 2's final .npz files
    "devtest": "devtest", "test_matched": "test matched", "mismatched": "dev mismatched", "hans": "hans",
    "devtest_shuffled": "devtest shuffled hypothesis",
}


def results_frame(eval_frame, logprobs, **extra):
    """the format of every prediction file in part3/results: one row per pair, log-probabilities of the 3 labels"""
    logprobs = np.asarray(logprobs, dtype=np.float32)
    out = pd.DataFrame({"id": eval_frame["id"].to_numpy(), "label": eval_frame["label"].to_numpy()})
    for j, name in enumerate(LABELS):
        out[f"lp_{name}"] = logprobs[:, j]
    for k, v in extra.items():
        out[k] = v
    return out


def load_eval(name):
    return pd.read_parquet(EVAL_DIR / f"{name}.parquet")


def export_prior():
    """cv folds: the stored validation log-probs at our sampled rows; held-out sets: the final models' predictions"""
    for system in prior.PRIOR_SYSTEMS:
        out_dir = RESULTS_DIR / "prior" / system.replace("/", "__").replace(" ", "_")
        out_dir.mkdir(parents=True, exist_ok=True)
        for k in range(NUM_FOLDS):
            frame = load_eval(f"cv{k}")
            z = np.load(prior.system_dir(system) / f"fold-{k:02d}.npz")
            position = pd.Series(np.arange(len(z["validation_ids"])), index=z["validation_ids"])
            logprobs = z["validation_logprobs"][position.loc[frame["row"]].to_numpy()]
            results_frame(frame, logprobs).to_parquet(out_dir / f"cv{k}.parquet")
        z = np.load(prior.system_dir(system, "final").with_suffix(".npz"))
        for ours, theirs in FINAL_SETS.items():
            frame = load_eval(ours)
            logprobs = z[f"eval__{theirs}"]
            if "row" in frame:  # HANS: our stratified sample of the full set
                logprobs = logprobs[frame["row"].to_numpy()]
            assert len(logprobs) == len(frame), (system, ours, len(logprobs), len(frame))
            results_frame(frame, logprobs).to_parquet(out_dir / f"{ours}.parquet")
        meta = json.loads(str(np.load(prior.system_dir(system, "final").with_suffix(".npz"))["meta"]))
        (out_dir / "meta.json").write_text(json.dumps({"system": system, "source": "project 2 results",
                                                       "final_accuracy": meta.get("accuracy")}, indent=2))
        print(f"exported {system} -> {out_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--export-prior", action="store_true", help="also export project 1/2 predictions")
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()
    if not args.skip_build:
        build()
    if args.export_prior:
        export_prior()


if __name__ == "__main__":
    main()
