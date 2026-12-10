"""
Training data for fine-tuning basal with basal-finetune (LoRA), matched to part 3's LoRA recipe.

Part 3 trained Qwen2.5-0.5B on 50,000 pairs per fold, drawn as
    pool[(pool.fold != k) & ~pool.tune_premise].sample(n=50_000, random_state=0)
basal-finetune always keeps a share of the groups out of training, to recalibrate on afterwards. So we draw
NUM_INPUT = 55,556 pairs from the same pool with the same seed and use --holdout 0.1: about 50,000 pairs train the
adapter (as in part 3) and about 5,600 unseen pairs refit the temperature. Groups are premises (promptID), so no
premise is on both sides of the split, and no cv / tune premise of fold k is ever trained on.

Each line is one basal request with the question part 4 chose on the tuning set (default: definitions) and its gold
answer, in the JSONL that basal-calibrate and basal-finetune read.

    python -m part4.finetune_data                     # part4/data/finetune/fold-{0..4}.jsonl
"""
import argparse
import json

from . import data
from .run_basal import VARIANTS

NUM_TRAIN = 50_000
HOLDOUT = 0.1
NUM_INPUT = round(NUM_TRAIN / (1 - HOLDOUT))
SEED = 0


def training_pairs(fold, n=NUM_INPUT, seed=SEED):
    pool = data.load("train_pool")
    pool = pool[(pool["fold"] != fold) & ~pool["tune_premise"]]
    return pool.sample(n=min(n, len(pool)), random_state=seed).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="definitions", choices=list(VARIANTS))
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(data.NUM_FOLDS)))
    args = ap.parse_args()
    v = VARIANTS[args.variant]
    out = data.DATA_DIR / "finetune"
    out.mkdir(parents=True, exist_ok=True)
    for fold in args.folds:
        pairs = training_pairs(fold)
        path = out / f"fold-{fold}.jsonl"
        with open(path, "w") as f:
            for row in pairs.itertuples(index=False):
                question = {"type": "choice", "instructions": v["instructions"], "criteria": dict(v["criteria"]),
                            "option_keys": "hide", "gold": data.LABELS[row.label]}
                f.write(json.dumps({"id": int(row.row), "group": str(row.promptID), "lang": "en",
                                    "state": {"premise": row.premise, "hypothesis": row.hypothesis},
                                    "questions": {args.variant: question}}) + "\n")
        print(f"fold {fold}: {len(pairs):,} pairs, {pairs['promptID'].nunique():,} premises -> {path}")


if __name__ == "__main__":
    main()
