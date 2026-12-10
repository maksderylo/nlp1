"""
Rebuild part 3's evaluation sets, pair for pair, without the project 2 repository.

part3/prepare.py builds its sets from project 2's code (part3.prior), which is not on every machine. This module
repeats the same steps with the same seeds (MNLI from Hugging Face in project 1's row order, the 5 premise-grouped
folds of seed 0, 2,000 validation pairs per fold, the 1,500-pair tuning set, the devtest / test split of dev matched,
dev mismatched, SNLI test, 200 HANS pairs per subcase and the two distractors) and then checks every set against the
gold labels part 3 stored with its predictions, so basal is scored on exactly the pairs our other systems were.

    python -m part4.data            # writes part4/data/*.parquet and prints the check

Also written: train_pool.parquet, every training pair with its fold and tune flag (part 3's LoRA training pool).
Not rebuilt: devtest_shuffled (needs project 2's NLTK tokenization; a word-order probe we do not need here).
"""
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

PART4_DIR = Path(__file__).resolve().parent
REPO_DIR = PART4_DIR.parent
DATA_DIR = PART4_DIR / "data"
PART3_RESULTS = REPO_DIR / "part3" / "results"
# a part 3 system with predictions on every set, including tune: its stored labels are the reference
REFERENCE = PART3_RESULTS / "prompting" / "qwen2.5-0.5b" / "words_guidelines_0shot"

LABELS = ["entailment", "neutral", "contradiction"]
NUM_FOLDS = 5
CV_EVAL_SIZE = 2000
TUNE_SIZE = 1500
HANS_PER_SUBCASE = 200
SEED = 0
HANS_URL = "https://raw.githubusercontent.com/tommccoy1/hans/master/heuristics_evaluation_set.txt"
DISTRACTORS = {
    "devtest_overlap_distractor": "and true is true",
    "devtest_negation_distractor": "and false is not true",
}
SETS = ["cv0", "cv1", "cv2", "cv3", "cv4", "tune", "devtest", "test_matched", "mismatched", "snli", "hans",
        *DISTRACTORS]


def load_mnli():
    """as part2.nli.load_mnli: all splits in one frame, project 1's row order"""
    from datasets import load_dataset
    ds = load_dataset("nyu-mll/multi_nli")
    names = {"train": "train", "validation_matched": "dev matched", "validation_mismatched": "dev mismatched"}
    frames = []
    for hf_split, name in names.items():
        frame = ds[hf_split].to_pandas()[["promptID", "pairID", "premise", "hypothesis", "genre", "label"]]
        frame["split"] = name
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def load_hans():
    """as part2.nli.load_hans: label 0 = entailment, 1 = non-entailment"""
    path = DATA_DIR / "cache" / "hans_evaluation_set.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(HANS_URL, path)
    hans = pd.read_csv(path, sep="\t", quoting=3)
    return pd.DataFrame({
        "premise": hans["sentence1"], "hypothesis": hans["sentence2"], "label_name": hans["gold_label"],
        "heuristic": hans["heuristic"], "subcase": hans["subcase"],
        "label": (hans["gold_label"] != "entailment").astype(int),
    })


def split_dev(dev, num_premises=1000, seed=0):
    """as part2.nli.split_dev"""
    rng = np.random.default_rng(seed)
    chosen = rng.choice(dev["promptID"].unique(), size=num_premises, replace=False)
    in_devtest = dev["promptID"].isin(chosen)
    return dev[in_devtest], dev[~in_devtest]


def append_to_hypothesis(hypothesis, phrase):
    """as part3.prepare.append_to_hypothesis (Naik et al., 2018)"""
    text = hypothesis.rstrip()
    end = ""
    if text and text[-1] in ".!?":
        text, end = text[:-1].rstrip(), text[-1]
    return f"{text} {phrase}{end or '.'}"


def _frame(df, **extra):
    out = pd.DataFrame({"id": np.arange(len(df)), "premise": df["premise"].to_numpy(),
                        "hypothesis": df["hypothesis"].to_numpy(), "label": df["label"].to_numpy().astype(int)})
    for k, v in extra.items():
        out[k] = np.asarray(v)
    return out


def build():
    """the same steps and the same order of random draws as part3.prepare.build"""
    mnli, hans = load_mnli(), load_hans()
    train = mnli[mnli["split"] == "train"].reset_index(drop=True)
    assert len(train) == 392_702, len(train)
    groups = train["promptID"].to_numpy()
    folds = GroupKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=0)  # part1.nli.grouped_splits, seed 0
    splits = list(folds.split(groups, groups=groups))

    rng = np.random.default_rng(SEED)
    cv_rows = {k: np.sort(rng.choice(val, size=CV_EVAL_SIZE, replace=False)) for k, (_, val) in enumerate(splits)}
    cv_premises = set(groups[np.concatenate(list(cv_rows.values()))])
    candidates = np.array(sorted(set(groups) - cv_premises))
    tune_premises = rng.choice(candidates, size=TUNE_SIZE, replace=False)
    first_row = pd.Series(np.arange(len(train))).groupby(groups).apply(lambda s: s.sample(1, random_state=SEED).iloc[0])
    tune_rows = np.sort(first_row.loc[tune_premises].to_numpy())

    # the training pool of part 3 (part3/data/train.parquet): every training pair with its fold and the tune flag
    fold_of = np.full(len(train), -1)
    for k, (_, val) in enumerate(splits):
        fold_of[val] = k
    pool = train[["promptID", "premise", "hypothesis", "label", "genre"]].copy()
    pool.insert(0, "row", np.arange(len(train)))
    pool["fold"], pool["tune_premise"] = fold_of, np.isin(groups, tune_premises)

    sets = {f"cv{k}": _frame(train.iloc[r], row=r, genre=train["genre"].iloc[r], pairID=train["pairID"].iloc[r])
            for k, r in cv_rows.items()}
    sets["tune"] = _frame(train.iloc[tune_rows], row=tune_rows, genre=train["genre"].iloc[tune_rows])
    dev = mnli[mnli["split"] == "dev matched"]
    devtest, test_matched = split_dev(dev, num_premises=1000, seed=0)
    for name, part in [("devtest", devtest), ("test_matched", test_matched),
                       ("mismatched", mnli[mnli["split"] == "dev mismatched"])]:
        sets[name] = _frame(part, genre=part["genre"], pairID=part["pairID"], promptID=part["promptID"])

    from datasets import load_dataset
    snli = load_dataset("stanfordnlp/snli", split="test").to_pandas()
    sets["snli"] = _frame(snli[snli["label"] != -1])

    hans_rows = np.sort(np.concatenate([
        rng.choice(np.flatnonzero(hans["subcase"].to_numpy() == subcase), size=HANS_PER_SUBCASE, replace=False)
        for subcase in sorted(hans["subcase"].unique())]))
    part = hans.iloc[hans_rows]
    sets["hans"] = _frame(part, row=hans_rows, heuristic=part["heuristic"], subcase=part["subcase"],
                          gold=part["label_name"])
    for name, phrase in DISTRACTORS.items():
        sets[name] = sets["devtest"].assign(hypothesis=[append_to_hypothesis(h, phrase)
                                                        for h in sets["devtest"]["hypothesis"]])
    return sets, pool


def check(sets):
    """every rebuilt set must have part 3's size and its gold labels in the same order"""
    report = {}
    for name, frame in sets.items():
        ref = pd.read_parquet(REFERENCE / f"{name}.parquet", columns=["id", "label"]).sort_values("id")
        same = len(ref) == len(frame) and (ref["label"].to_numpy() == frame["label"].to_numpy()).all()
        report[name] = {"pairs": len(frame), "matches part 3": bool(same)}
    return report


def load(name):
    return pd.read_parquet(DATA_DIR / f"{name}.parquet")


def main():
    sets, pool = build()
    report = check(sets)
    for name, r in report.items():
        print(f"{name:30s} {r}")
    bad = [n for n, r in report.items() if not r["matches part 3"]]
    if bad:
        raise SystemExit(f"these sets differ from part 3: {bad}")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in sets.items():
        frame.to_parquet(DATA_DIR / f"{name}.parquet")
    pool.to_parquet(DATA_DIR / "train_pool.parquet")
    (DATA_DIR / "check.json").write_text(json.dumps(report, indent=2))
    print("written to", DATA_DIR)


if __name__ == "__main__":
    main()
