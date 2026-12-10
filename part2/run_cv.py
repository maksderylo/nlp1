"""
Cross-validate the systems of part2/systems.py and store one result file per fold. project.ipynb calls run(...)
directly; the command line is for GPU machines and Snellius (from the repository root):

    python -m part2.run_cv --list
    python -m part2.run_cv --systems "lstm/*" --device cuda                  # stage 1: 5 folds of seed 0
    python -m part2.run_cv --systems "lstm/pair" --seeds 1 2 --device cuda   # stage 2: the other 10 folds
    python -m part2.run_cv --systems "lstm/pair" --num-premises 4000         # learning curve (sampled premises)
    python -m part2.run_cv --final --systems "lstm/pair"

By default every experiment uses all MNLI training data (392,702 pairs, 128,107 premises) with project 1's grouped
folds, the same folds as project 1's full-data run. Smaller --num-premises sample premises (learning curve only).

Every fold model is also evaluated on three extra sets, stored with the fold: devtest (premise-grouped part of dev
matched, for error analysis), devtest with shuffled hypothesis words (word-order probe), and HANS.
--final trains each system once on all training data and evaluates it on the untouched test part of dev matched,
on dev mismatched, devtest and HANS (results/final/...).
"""
import argparse
import fnmatch
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import hstack

import part1.nli
import part1.smlp
from . import nli, prepare, probes
from .systems import SYSTEMS

SEEDS = (0, 1, 2)
ALL_PREMISES = 128_107  # every training premise of MNLI (392,702 pairs); smaller values sample premises (learning curve)
NUM_FOLDS = 5
PROJECT1_TOKENIZER = Path(__file__).resolve().parent.parent / "part1" / "results" / "tokenizers" / "mnli-10k-custom.json"


class Experiment:
    """the data of one sample size: sample, folds, eval sets, and cached encodings per system type"""

    def __init__(self, num_premises=ALL_PREMISES, sample_seed=0):
        mnli, hans = prepare.load_tokenized()
        train = mnli[mnli["split"] == "train"]
        num_premises = min(num_premises, train["promptID"].nunique())  # the full training set has 128,107
        if num_premises == train["promptID"].nunique():
            self.sample = train
        else:
            self.sample = part1.nli.sample_by_premise(train, num_premises, seed=sample_seed)
        self.num_premises = num_premises
        self.groups = self.sample["promptID"].to_numpy()
        self.splits = part1.nli.grouped_splits(self.groups, NUM_FOLDS, SEEDS)
        devtest, test_matched = nli.split_dev(mnli[mnli["split"] == "dev matched"], num_premises=1000, seed=0)
        self.eval_frames = {
            "devtest": devtest,
            "devtest shuffled hypothesis": probes.shuffle_tokens(devtest, "hypothesis_tokens", seed=0),
            "hans": hans,
        }
        self.final_frames = {
            "test matched": test_matched,
            "dev mismatched": mnli[mnli["split"] == "dev mismatched"],
            **self.eval_frames,
        }
        self._embeddings, self._encoded, self._project1 = {}, {}, None

    def embeddings(self, name):
        if name not in self._embeddings:
            self._embeddings[name] = nli.Embeddings.load(name)
        return self._embeddings[name]

    def encoded(self, name, max_len, frames):
        key = (name, max_len, tuple(frames))
        if key not in self._encoded:
            emb = self.embeddings(name)
            self._encoded[key] = (nli.encode_pairs(self.sample, emb, max_len),
                                  {k: nli.encode_pairs(f, emb, max_len) for k, f in frames.items()})
        return self._encoded[key]

    def project1_features(self, frames):
        """project 1's sparse representations (BPE tokenizer mnli-10k-custom) for the sample and the eval sets"""
        if self._project1 is None or set(self._project1[1]) != set(frames):
            from tokenizers import Tokenizer
            tokenizer = Tokenizer.from_file(str(PROJECT1_TOKENIZER))

            def features(frame):
                shared, new, statistics = part1.nli.overlap_features(tokenizer, frame["premise"], frame["hypothesis"])
                return {
                    "hypothesis": part1.nli.token_matrix(tokenizer, frame["hypothesis"]),
                    "bag-of-words": part1.nli.pair_matrix(tokenizer, frame["premise"], frame["hypothesis"]),
                    "overlap": hstack([shared, new, statistics]).tocsr(),
                }

            self._project1 = (features(self.sample), {k: features(f) for k, f in frames.items()}, tokenizer)
        return self._project1


class Project1Classifier:
    """our fit / predict_logprobs / save interface around the project 1 models (scikit-learn or part1.nli.NeuralClassifier)"""

    def __init__(self, make_model):
        self.make_model = make_model
        self.log_prefix, self.device = "", "cpu"

    def fit(self, data, groups):
        threads = torch.get_num_threads()  # part1's NeuralClassifier sets 1 thread for its parallel folds
        self.model = self.make_model()
        self.num_train = data.sparse.shape[0]
        nli.LOGGER.info(f"{self.log_prefix}training {type(self.model).__name__} (project 1 code) on "
                        f"{self.num_train:,} pairs x {data.sparse.shape[1]:,} sparse features")
        if isinstance(self.model, part1.nli.NeuralClassifier):
            self.model.fit(data.sparse, data.labels, groups=groups)
            self.best_epoch, self.history = self.model.best_epoch, self.model.history
            self.num_parameters = nli.count_parameters(self.model.model)
            for epoch, h in enumerate(self.history, 1):  # project 1's loop does not log, so we log its history here
                nli.LOGGER.info(f"{self.log_prefix}epoch {epoch:2d} | train {json.dumps(h['train'], default=float)} | "
                                f"held out {json.dumps(h['held out'], default=float)}")
        else:
            self.model.fit(data.sparse, data.labels)
            self.num_parameters = int(np.size(getattr(self.model, "coef_", 0)) + np.size(getattr(self.model, "intercept_", 0)))
        torch.set_num_threads(threads)
        return self

    def predict_logprobs(self, data):
        X = data.sparse
        if isinstance(self.model, part1.nli.NeuralClassifier):
            network = self.model.model.eval()
            with torch.no_grad():
                return np.concatenate([network(part1.smlp.scipy_to_torch_sparse(X[i:i + 4096])).numpy()
                                       for i in range(0, X.shape[0], 4096)])
        return self.model.predict_log_proba(X)

    def save(self, path):
        """the whole trained model (torch module or scikit-learn object), loadable with torch.load(weights_only=False)"""
        model = self.model.model if isinstance(self.model, part1.nli.NeuralClassifier) else self.model
        torch.save({"model": model, "best_epoch": getattr(self, "best_epoch", None)}, path)


def build_pair_model(config, embeddings, matrix=None):
    """the PairClassifier of a neural system (untrained); matrix: the embedding matrix (default: the pretrained one)"""
    matrix = embeddings.vectors if matrix is None else matrix
    encoder = nli.build_encoder(matrix, pad_id=embeddings.pad_id, **config)
    return nli.PairClassifier(encoder, mode=config["mode"], hidden_sizes=config["hidden_sizes"],
                              dropout=config["dropout"], num_statistics=7 if config["statistics"] else 0)


def make_factory(name, config, experiment, frames, device):
    """returns (build_classifier, data, eval_sets) for one system"""
    if config["kind"] == "project1":
        from sklearn.linear_model import LogisticRegression
        sample_features, eval_features, tokenizer = experiment.project1_features(frames)
        representation = config["representation"]
        labels = experiment.sample["label"].to_numpy()
        data = nli.PairData(None, None, labels, sparse=sample_features[representation])
        eval_sets = {k: nli.PairData(None, None, frames[k]["label"].to_numpy(), sparse=v[representation])
                     for k, v in eval_features.items()}
        vocab_size = tokenizer.get_vocab_size()
        models = {
            "logistic": lambda: LogisticRegression(max_iter=1000),
            "mlp": lambda: part1.nli.NeuralClassifier(lambda d: part1.smlp.SparseMLP(d, 128, num_classes=3, dropout=0.1)),
            "interaction": lambda: part1.nli.NeuralClassifier(
                lambda d: part1.nli.InteractionMLP(vocab_size, 128, num_classes=3, dropout=0.1)),
        }
        return (lambda: Project1Classifier(models[config["model"]])), data, eval_sets

    emb = experiment.embeddings(config["embeddings"])
    data, eval_sets = experiment.encoded(config["embeddings"], config["max_len"], frames)
    if device is None:  # automatic: cuda > mps > cpu, but trainable embeddings stay off mps (see nli.default_device)
        device = nli.default_device(trainable_embeddings=not config["freeze"])
    matrix = (emb.randomized(config["seed"]) if config["random_init"] else emb).vectors

    def build_classifier():
        return nli.NLIClassifier(lambda: build_pair_model(config, emb, matrix), batch_size=config["batch_size"],
                                 learning_rate=config["learning_rate"], weight_decay=config["weight_decay"],
                                 max_epochs=config["max_epochs"], patience=config["patience"], device=device,
                                 seed=config["seed"], sep_id=emb.sep_id)

    nli.LOGGER.info(f"{name}: device {device}, embeddings {config['embeddings']}")
    return build_classifier, data, eval_sets


def results_dir(kind, num_premises):
    return nli.RESULTS_DIR / kind / f"premises-{num_premises}"


def load_fold_model(name, fold=None, num_premises=ALL_PREMISES, final=False):
    """
    A model stored by run(...), ready for predictions (eval mode, cpu): the model of one cross-validation fold,
    or with final=True the final model. Neural systems get their frozen embeddings back from part2/embeddings.
    """
    config = SYSTEMS[name]
    if final:
        path = nli.system_dir(name, results_dir("final", num_premises)).with_suffix(".pt")
    else:
        path = nli.system_dir(name, results_dir("cv", num_premises)) / f"fold-{fold:02d}.pt"
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if config["kind"] == "project1":
        return saved["model"]
    emb = nli.Embeddings.load(config["embeddings"])
    matrix = (emb.randomized(config["seed"]) if config["random_init"] else emb).vectors
    model = build_pair_model(config, emb, matrix)
    model.load_state_dict(saved["state_dict"], strict=False)  # frozen embeddings were left out on purpose
    return model.eval()


def select(patterns):
    names = [n for n in SYSTEMS if any(fnmatch.fnmatchcase(n, p) for p in patterns)]
    if not names:
        raise SystemExit(f"no system matches {patterns}; see --list")
    return names


def _log_folds(name, out, folds):
    """one line per fold, from the result files (also for folds trained in worker processes)"""
    results = nli.load_results(name, out)
    for f in folds:
        if f in results:
            r = results[f]
            evals = ", ".join(f"{k} {v:.4f}" for k, v in (r.get("eval_accuracy") or {}).items())
            nli.LOGGER.info(f"{name} | fold {f:2d} | accuracy {r['accuracy']:.4f} | best epoch {r['best_epoch']} | "
                            f"{r['seconds'] / 60:.1f} min" + (f" | {evals}" if evals else ""))
    accs = [results[f]["accuracy"] for f in folds if f in results]
    if accs:
        nli.LOGGER.info(f"{name} | mean accuracy {np.mean(accs):.4f} (std {np.std(accs):.4f}) over {len(accs)} folds")


def available_cpus():
    """the cores this process may use: on a cluster node the cores of the job, not of the whole machine"""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 2)


def run_cv(names, experiment, seeds, device, n_jobs=1, overwrite=False, run_log=None):
    folds = [SEEDS.index(s) * NUM_FOLDS + k for s in seeds for k in range(NUM_FOLDS)]
    out = results_dir("cv", experiment.num_premises)
    for name in names:
        done = [f for f in folds if (nli.system_dir(name, out) / f"fold-{f:02d}.npz").exists()]
        if len(done) == len(folds) and not overwrite:
            nli.LOGGER.info(f"{name}: all {len(folds)} folds done")
            continue
        config = SYSTEMS[name]
        start = time.time()
        build, data, eval_sets = make_factory(name, config, experiment, experiment.eval_frames, device)
        todo = [f for f in folds if overwrite or f not in done]
        nli.LOGGER.info(f"=== {name}: {len(data):,} pairs, folds {todo} ({len(done)} already done), n_jobs {n_jobs}")
        if n_jobs == 1:
            nli.cross_validate(name, build, data, experiment.groups, experiment.splits, out, eval_sets, todo,
                               config, overwrite)
        else:
            from joblib import Parallel, delayed
            threads = max(1, available_cpus() // n_jobs)
            groups, splits = experiment.groups, experiment.splits  # so the workers don't receive the whole experiment

            def one_fold(fold):
                torch.set_num_threads(threads)
                nli.log_to(run_log, console=False)  # workers append to the run log (their console is not visible)
                nli.cross_validate(name, build, data, groups, splits, out, eval_sets, [fold], config, overwrite)

            # max_nbytes=None: send arrays to the workers instead of memory-mapping them through temporary files
            # (memory-mapped arrays are read-only, and with little free disk space the workers die with SIGBUS)
            Parallel(n_jobs=n_jobs, max_nbytes=None)(delayed(one_fold)(f) for f in todo)
        _log_folds(name, out, folds)
        nli.LOGGER.info(f"{name}: finished in {(time.time() - start) / 60:.1f} min")
        nli.write_summary(out)


def run_final(names, experiment, device, overwrite=False):
    """train once on all training data, evaluate once on the held-out sets; stores predictions, model and log"""
    out = results_dir("final", experiment.num_premises)
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = nli.system_dir(name, out).with_suffix(".npz")
        if path.exists() and not overwrite:
            nli.LOGGER.info(f"{name}: final evaluation done")
            continue
        config = SYSTEMS[name]
        with nli.log_file(path.with_suffix(".log")):
            build, data, eval_sets = make_factory(name, config, experiment, experiment.final_frames, device)
            started, start = nli.now(), time.time()
            classifier = build()
            classifier.log_prefix = f"{name} final | "
            classifier.fit(data, experiment.groups)
            arrays, accuracy = {}, {}
            for k, v in eval_sets.items():
                logprobs = classifier.predict_logprobs(v)
                arrays[f"eval__{k}"] = logprobs.astype(np.float16)
                accuracy[k] = nli.eval_accuracy(k, logprobs, v.labels)
            classifier.save(path.with_suffix(".pt"))
            meta = dict(system=name, accuracy=accuracy, seconds=time.time() - start, started=started, finished=nli.now(),
                        best_epoch=getattr(classifier, "best_epoch", None), history=getattr(classifier, "history", None),
                        num_train=len(data), device=getattr(classifier, "device", "cpu"), config=config,
                        environment=nli.environment())
            np.savez(path, meta=json.dumps(meta, default=str), **arrays)
            nli.LOGGER.info(f"{name} final: " + ", ".join(f"{k} {v:.4f}" for k, v in accuracy.items()))


_EXPERIMENTS = {}


def run(systems, seeds=(0,), num_premises=ALL_PREMISES, device=None, n_jobs=1, final=False, overwrite=False):
    """
    Entry point for the notebook: cross-validate (or, with final=True, train once and evaluate on the held-out sets)
    the given systems (names or glob patterns from systems.py). Finished folds are loaded from disk, never retrained.

    Everything is logged: this call to part2/results/logs/run-<time>.log (every epoch of every fold, also from parallel
    workers), each fold to fold-XX.log next to its results, and results/cv/premises-N/summary.csv lists every fold.

    device: None = automatic (cuda > mps > cpu; trainable embeddings stay off mps), or "cuda" / "mps" / "cpu"
    n_jobs: folds trained in parallel processes
    """
    names = select([systems] if isinstance(systems, str) else list(systems))
    tag = os.environ.get("SLURM_JOB_ID") or str(os.getpid())  # several jobs may start in the same second
    run_log = nli.log_to(nli.LOG_DIR / f"run-{time.strftime('%Y%m%d-%H%M%S')}-{tag}.log")
    nli.LOGGER.info(f"run: systems {names}, seeds {list(seeds)}, premises {num_premises:,}, device {device or 'auto'}, "
                    f"n_jobs {n_jobs}, final {final}, log {run_log}")
    nli.LOGGER.info(f"environment: {json.dumps(nli.environment())}")
    if num_premises not in _EXPERIMENTS:
        _EXPERIMENTS[num_premises] = Experiment(num_premises)
    experiment = _EXPERIMENTS[num_premises]
    nli.LOGGER.info(f"data: {len(experiment.sample):,} training pairs from {experiment.num_premises:,} premises")
    start = time.time()
    try:
        if final:
            run_final(names, experiment, device, overwrite)
        else:
            run_cv(names, experiment, seeds, device, n_jobs, overwrite, run_log)
    except BaseException as error:  # also KeyboardInterrupt: say so in the log, finished folds are kept
        nli.LOGGER.error(f"run stopped: {error!r} (finished folds are stored and will not be retrained)")
        raise
    nli.LOGGER.info(f"run finished in {(time.time() - start) / 60:.1f} min")


# ---------------------------------------------------------------------------------------------------------------------
# Everything project.ipynb trains, split into independent tasks for a cluster (Snellius: part2/snellius_gpu.job and
# part2/snellius_cpu.job). Each step is one run(...) call of the notebook with the same systems, seeds and sample
# size, so once all tasks are done the notebook only loads results. Tasks never train the same fold, so they can run
# at the same time.
# ---------------------------------------------------------------------------------------------------------------------

CURVE_SIZES = (4_000, 17_000, 50_000)  # the learning-curve samples; all data (128,107 premises) is in the main runs
POOL_STAGE2 = ["pool/hypothesis only", "pool/pair", "pool/pair max", "pool/pair + statistics"]
RECURRENT_VARIANTS = [n for n in SYSTEMS if n.startswith(("lstm/", "gru/")) and "init seed" not in n and n != "lstm/pair"]


def step(systems, seeds=(0,), num_premises=ALL_PREMISES, final=False):
    return dict(systems=systems, seeds=seeds, num_premises=num_premises, final=final)


TASKS = {
    "gpu": [
        [step("lstm/pair")],                                              # the default first: its times tell the rest
        [step("lstm/pair", seeds=(1, 2))],                                # stage 2: 10 more folds
        [step("lstm/pair init seed *")],                                  # training-seed variance
        [step("lstm/pair", num_premises=n) for n in CURVE_SIZES] + [step("lstm/pair", final=True)],
        *[[step(name)] for name in RECURRENT_VARIANTS],                   # one-change-at-a-time variants
        [step("pool/*")],                                                 # all embed-and-pool systems + init seeds
        [step(POOL_STAGE2, seeds=(1, 2))]
        + [step(["pool/pair", "pool/pair random init"], num_premises=n) for n in CURVE_SIZES]
        + [step("pool/pair", final=True)],
    ],
    "cpu": [  # project 1's sparse models: no GPU needed, and its networks train each fold on one core
        [step("p1/mlp overlap", seeds=(0, 1, 2))]
        + [step("p1/mlp overlap", num_premises=n) for n in CURVE_SIZES] + [step("p1/mlp overlap", final=True)],
        [step("p1/interaction mlp", seeds=(0, 1, 2))],
        [step("p1/log-linear overlap", seeds=(0, 1, 2))],
        [step("p1/hypothesis only", seeds=(0, 1, 2))],
    ],
}


def describe(task):
    return " + ".join(f"{s['systems']}{' final' if s['final'] else ' seeds ' + str(list(s['seeds']))}"
                      f"{'' if s['num_premises'] == ALL_PREMISES else ' premises ' + str(s['num_premises'])}"
                      for s in task)


def run_task(kind, index, device=None, n_jobs=1):
    task = TASKS[kind][index]
    nli.LOGGER.info(f"task {kind} {index}: {describe(task)}")
    for s in task:
        run(s["systems"], seeds=s["seeds"], num_premises=s["num_premises"], device=device, n_jobs=n_jobs,
            final=s["final"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", nargs=2, metavar=("KIND", "INDEX"),
                        help="run one task of TASKS, e.g. --task gpu 0 (see --list-tasks)")
    parser.add_argument("--list-tasks", action="store_true")
    parser.add_argument("--systems", nargs="*", default=[], help="names or glob patterns from part2/systems.py")
    parser.add_argument("--seeds", nargs="*", type=int, default=[0], choices=SEEDS)
    parser.add_argument("--num-premises", type=int, default=ALL_PREMISES, help="training premises (default: all)")
    parser.add_argument("--device", default=None,
                        help="cuda / mps / cpu (default: cuda, else mps, else cpu; trainable embeddings avoid mps)")
    parser.add_argument("--n-jobs", type=int, default=1, help="folds in parallel")
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    if args.list:
        for name, config in SYSTEMS.items():
            print(f"{name:40s} {config.get('kind')}")
        return
    if args.list_tasks:
        for kind, tasks in TASKS.items():
            print(f"{kind} tasks (sbatch --array=0-{len(tasks) - 1} part2/snellius_{kind}.job):")
            for i, task in enumerate(tasks):
                print(f"  {i:2d}  {describe(task)}")
        return
    if args.task:
        run_task(args.task[0], int(args.task[1]), args.device, args.n_jobs)
        return
    run(args.systems, args.seeds, args.num_premises, args.device, args.n_jobs, args.final, args.overwrite)


if __name__ == "__main__":
    main()
