"""
Every system we cross-validate, by name. run_cv.py trains them, project.ipynb reads their results.

Search structure (section 5 of project.ipynb): each family has one default, and every other entry changes exactly
one setting of it. Stage 1 runs everything on the 5 folds of the first seed; stage 2 runs only the systems our
decisions depend on with all 3 seeds (15 folds), the same folds as project 1.
"""
DEFAULT_EMBEDDINGS = "glove-840b-300d"  # chosen in section 1 of project.ipynb (coverage + extrinsic comparison)

# embed-and-pool default: shared mean-pooling encoder over frozen vectors, [u, v, |u-v|, u*v], one hidden layer.
# The classifier (128 ReLU units, dropout 0.1) is the one of project 1's interaction MLP, so the encoder is the
# only thing that changes compared to project 1.
# Batch 256 with lr 2e-3 (instead of 64 with 1e-3, sqrt scaling for Adam): ~2.4x faster for the BiLSTM, which keeps
# the A100 runs within our Snellius budget; on all data that is still ~1,400 updates per epoch. "pool/pair batch 64"
# shows what this choice changes.
POOL = dict(kind="neural", embeddings=DEFAULT_EMBEDDINGS, mode="pair", encoder="pool", pooling="mean",
            freeze=True, random_init=False, statistics=False, hidden_sizes=[128], dropout=0.1,
            learning_rate=2e-3, weight_decay=1e-4, batch_size=256, max_epochs=20, patience=2, max_len=None, seed=0)

# recurrent default: BiLSTM with max pooling over time (InferSent, Conneau et al., 2017), word dropout as in the
# tutorial. Sentences are cut at 128 tokens (only premises are ever that long: 99.9% are shorter).
LSTM = dict(POOL, encoder="lstm", bidirectional=True, pooling="max", hidden_size=256, num_layers=1,
            word_dropout=0.1, max_len=128)


def variant(base, **changes):
    unknown = set(changes) - set(base) - {"hidden_size", "bidirectional", "num_layers", "word_dropout"}
    if unknown:
        raise KeyError(f"unknown settings {unknown}")
    return dict(base, **changes)


SYSTEMS = {
    # --- section 3: embed and pool ---------------------------------------------------------------------------------
    "pool/hypothesis only": variant(POOL, mode="hypothesis"),
    "pool/concat": variant(POOL, mode="concat"),
    "pool/pair": POOL,
    "pool/pair sum": variant(POOL, pooling="sum"),
    "pool/pair max": variant(POOL, pooling="max"),
    "pool/pair glove-6b-50d": variant(POOL, embeddings="glove-6b-50d"),
    "pool/pair glove-6b-100d": variant(POOL, embeddings="glove-6b-100d"),
    "pool/pair glove-6b-300d": variant(POOL, embeddings="glove-6b-300d"),
    "pool/pair fasttext-wiki-news-300d": variant(POOL, embeddings="fasttext-wiki-news-300d"),
    "pool/pair fasttext-crawl-300d": variant(POOL, embeddings="fasttext-crawl-300d"),
    "pool/pair fine-tuned": variant(POOL, freeze=False),
    "pool/pair random init": variant(POOL, random_init=True, freeze=False),
    "pool/pair + statistics": variant(POOL, statistics=True),
    "pool/pair 2x256 hidden": variant(POOL, hidden_sizes=[256, 256]),
    "pool/pair dropout 0.3": variant(POOL, dropout=0.3),
    "pool/pair lr 3e-4": variant(POOL, learning_rate=3e-4),
    "pool/pair batch 64": variant(POOL, batch_size=64, learning_rate=1e-3),  # the tutorial-sized batches
    # training-seed variance: same folds, different initialisation and shuffling (section 5)
    **{f"pool/pair init seed {s}": variant(POOL, seed=s) for s in range(1, 5)},

    # --- section 4: recurrent encoders -----------------------------------------------------------------------------
    "lstm/hypothesis only": variant(LSTM, mode="hypothesis"),
    "lstm/concat": variant(LSTM, mode="concat"),
    "lstm/pair": LSTM,
    "lstm/pair last state": variant(LSTM, pooling="last"),
    "lstm/pair one direction": variant(LSTM, bidirectional=False, pooling="last"),  # the tutorial's LSTMEncoder
    "gru/pair": variant(LSTM, encoder="gru"),
    "lstm/pair hidden 128": variant(LSTM, hidden_size=128),
    "lstm/pair hidden 512": variant(LSTM, hidden_size=512),
    "lstm/pair no word dropout": variant(LSTM, word_dropout=0.0),
    "lstm/pair word dropout 0.25": variant(LSTM, word_dropout=0.25),
    "lstm/pair fine-tuned": variant(LSTM, freeze=False),
    "lstm/pair random init": variant(LSTM, random_init=True, freeze=False),
    "lstm/pair + statistics": variant(LSTM, statistics=True),
    **{f"lstm/pair init seed {s}": variant(LSTM, seed=s) for s in range(1, 3)},

    # --- project 1 systems, re-run with our results format (same sample, same folds) -------------------------------
    "p1/hypothesis only": dict(kind="project1", model="logistic", representation="hypothesis"),
    "p1/log-linear overlap": dict(kind="project1", model="logistic", representation="overlap"),
    "p1/mlp overlap": dict(kind="project1", model="mlp", representation="overlap"),  # project 1's best system
    "p1/interaction mlp": dict(kind="project1", model="interaction", representation="bag-of-words"),
}
