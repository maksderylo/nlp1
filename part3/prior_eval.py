"""
Our trained project 1/2 models on the evaluation sets that did not exist in project 2 (no training, inference only).

    python -m part3.prior_eval                       # SNLI, the two distractor sets, every paraphrase set found
    python -m part3.prior_eval --sets snli

Project 2 already stored the predictions of its final models on devtest, test matched, dev mismatched, HANS and the
shuffled hypotheses (exported by `python -m part3.prepare --export-prior`). Here the same final models (trained on all
MNLI training data) predict the new sets, so they are compared with the LLMs on exactly the same pairs. The models
and embedding files are read from the project 2 repository (part3.prior); new words that are not in the filtered
embedding files become <unk>, as for any unseen word in project 2.
"""
import argparse

import numpy as np
import torch

from . import prepare, prior

NEW_SETS = ["snli", "devtest_overlap_distractor", "devtest_negation_distractor"]


def predict(system, frame, device):
    nli = prior.load("part2.nli")
    run_cv = prior.load("part2.run_cv")
    config = prior.load("part2.systems").SYSTEMS[system]
    tokenized = nli.tokenize_frame(frame)
    if config["kind"] == "project1":
        from scipy.sparse import hstack
        from tokenizers import Tokenizer
        p1 = prior.load("part1.nli")
        smlp = prior.load("part1.smlp")
        tokenizer = Tokenizer.from_file(str(run_cv.PROJECT1_TOKENIZER))
        shared, new, statistics = p1.overlap_features(tokenizer, frame["premise"], frame["hypothesis"])
        X = hstack([shared, new, statistics]).tocsr()
        network = run_cv.load_fold_model(system, final=True).eval()
        with torch.no_grad():
            return np.concatenate([network(smlp.scipy_to_torch_sparse(X[i:i + 4096])).numpy()
                                   for i in range(0, X.shape[0], 4096)])
    embeddings = nli.Embeddings.load(config["embeddings"])
    model = run_cv.load_fold_model(system, final=True).to(device)
    data = nli.encode_pairs(tokenized, embeddings, config["max_len"])
    classifier = nli.NLIClassifier(lambda: model, device=device, sep_id=embeddings.sep_id)
    classifier.model, classifier.pad_id = model, model.encoder.pad_idx
    return classifier.predict_logprobs(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sets", nargs="*", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    sets = args.sets or NEW_SETS + sorted(p.stem for p in prepare.EVAL_DIR.glob("devtest_para_*.parquet"))
    for system in prior.PRIOR_SYSTEMS:
        out_dir = prepare.RESULTS_DIR / "prior" / system.replace("/", "__").replace(" ", "_")
        for set_name in sets:
            path = out_dir / f"{set_name}.parquet"
            if path.exists() and not args.overwrite:
                continue
            frame = prepare.load_eval(set_name)
            logprobs = predict(system, frame, args.device)
            results = prepare.results_frame(frame, logprobs)
            results.to_parquet(path)
            acc = (logprobs.argmax(1) == frame["label"].to_numpy()).mean()
            print(f"{system} | {set_name}: accuracy {acc:.4f}", flush=True)


if __name__ == "__main__":
    main()
