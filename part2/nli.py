"""
Premise-hypothesis (NLI) models on top of the tutorial's word embeddings and encoders.

The tutorial's code (part2.clslib, part2.experiment) classifies *one* text. MNLI pairs a premise with a hypothesis,
so this module adds what we need for pairs, while reusing project 1 (part1.nli) for the sample, the grouped folds
and the Bayesian comparison, so every result here is paired with the project 1 results:

- data: MNLI with the same rows in the same order as project 1, a premise-grouped analysis split of dev matched, HANS
- tokenization: the tutorial's NLTK tokenizer (lowercased, punctuation and stopwords kept), cached per unique text
- embeddings: pretrained word vectors, streamed from the web and filtered to the words we need, plus a loader with
  the interface of the tutorial's PretrainedEmbeddings
- encoders: pooling (mean / sum / max) and recurrent (LSTM / GRU, one or two directions, last state / max / mean)
- PairClassifier: a shared encoder for premise and hypothesis, [u, v, |u - v|, u * v] (Conneau et al., 2017),
  optionally followed by the overlap statistics of project 1, then an MLP and log-softmax
- training: AdamW with early stopping on held-out *premises* of the training fold (as part1.nli.NeuralClassifier)
- cross-validation: one result file per fold on disk, so long runs can be resumed and split over machines
"""
import copy
import datetime
import gzip
import hashlib
import json
import logging
import os
import platform
import struct
import subprocess
import sys
import time
import urllib.request
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from tqdm.auto import tqdm

from . import clslib

PART2_DIR = Path(__file__).resolve().parent
EMBEDDINGS_DIR = PART2_DIR / "embeddings"
RESULTS_DIR = PART2_DIR / "results"
CACHE_DIR = RESULTS_DIR / "cache"
LOG_DIR = RESULTS_DIR / "logs"

# ---------------------------------------------------------------------------------------------------------------------
# Logging: every epoch, fold, evaluation and the environment, to the console and to log files
# ---------------------------------------------------------------------------------------------------------------------

LOGGER = logging.getLogger("part2")
LOGGER.setLevel(logging.INFO)
LOGGER.propagate = False
_FORMAT = logging.Formatter("%(asctime)s | %(processName)-12s | %(message)s", "%Y-%m-%d %H:%M:%S")


def _handler(handler, tag):
    handler.setFormatter(_FORMAT)
    handler._part2 = tag
    return handler


def log_to(path=None, console=True):
    """
    (Re)configure logging: INFO lines to the console (the notebook cell) and, if path is given, appended to that file.
    Returns the path. Called by run_cv.run for each run; parallel workers append to the same file.
    """
    for handler in [h for h in LOGGER.handlers if getattr(h, "_part2", None) in ("console", "run")]:
        LOGGER.removeHandler(handler)
        handler.close()
    if console:
        LOGGER.addHandler(_handler(logging.StreamHandler(sys.stdout), "console"))
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        LOGGER.addHandler(_handler(logging.FileHandler(path, mode="a", encoding="utf-8"), "run"))
    return path


class log_file:
    """context manager: additionally log to one file while the block runs (e.g. the log of a single fold)"""

    def __init__(self, path):
        self.path = Path(path)

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handler = _handler(logging.FileHandler(self.path, mode="a", encoding="utf-8"), "file")
        LOGGER.addHandler(self.handler)
        return self.path

    def __exit__(self, *exc):
        LOGGER.removeHandler(self.handler)
        self.handler.close()


def environment():
    """what produced a result: versions, hardware, and the git commit of the code (dirty = uncommitted changes)"""
    import sklearn

    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=PART2_DIR, capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    return dict(
        python=platform.python_version(), torch=torch.__version__, numpy=np.__version__, sklearn=sklearn.__version__,
        platform=platform.platform(), processor=platform.machine(),
        cuda=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        mps=bool(torch.backends.mps.is_available()), torch_threads=torch.get_num_threads(),
        git_commit=git("rev-parse", "--short", "HEAD") or None, git_dirty=bool(git("status", "--porcelain", "--", ".")),
    )


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")

LABELS = ["entailment", "neutral", "contradiction"]
NEGATION_WORDS = {"not", "n't", "no", "never", "nobody", "nothing", "none", "nowhere", "neither", "nor", "cannot"}
OVERLAP_STATISTICS = [
    "share of hypothesis words in premise", "new words in hypothesis (log)",
    "premise length (log)", "hypothesis length (log)",
    "negation in premise", "negation in hypothesis", "negation in only one",
]


# ---------------------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------------------

def load_mnli():
    """
    All MNLI splits in one DataFrame, built exactly as in project 1 (same columns, same row order), so that
    part1.nli.sample_by_premise and part1.nli.grouped_splits give the same sample and the same folds.
    """
    from datasets import load_dataset
    ds = load_dataset("nyu-mll/multi_nli")
    split_names = {"train": "train", "validation_matched": "dev matched", "validation_mismatched": "dev mismatched"}
    columns = ["promptID", "pairID", "premise", "hypothesis", "genre", "label"]
    frames = []
    for hf_split, name in split_names.items():
        frame = ds[hf_split].to_pandas()[columns]
        frame["split"] = name
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    df["label_name"] = df["label"].map(dict(enumerate(LABELS)))
    return df


def split_dev(dev, num_premises=1000, seed=0):
    """
    Split a dev set by premise into an *analysis* part (devtest, used for error analysis while we develop)
    and a *test* part (touched once, at the very end). Premises are not shared between the two.
    """
    rng = np.random.default_rng(seed)
    chosen = rng.choice(dev["promptID"].unique(), size=num_premises, replace=False)
    in_devtest = dev["promptID"].isin(chosen)
    return dev[in_devtest], dev[~in_devtest]


HANS_URL = "https://raw.githubusercontent.com/tommccoy1/hans/master/heuristics_evaluation_set.txt"


def load_hans(folder=CACHE_DIR):
    """
    HANS (McCoy et al., 2019): 30,000 pairs built so that word overlap and meaning come apart, labelled
    entailment / non-entailment, with the heuristic (lexical_overlap, subsequence, constituent) and subcase.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "hans_evaluation_set.txt"
    if not path.exists():
        urllib.request.urlretrieve(HANS_URL, path)
    hans = pd.read_csv(path, sep="\t", quoting=3)
    return pd.DataFrame({
        "premise": hans["sentence1"], "hypothesis": hans["sentence2"],
        "label_name": hans["gold_label"], "heuristic": hans["heuristic"], "subcase": hans["subcase"],
        # for our 3-way models, everything that is not entailment counts as non-entailment
        "label": (hans["gold_label"] != "entailment").astype(int),
    })


# ---------------------------------------------------------------------------------------------------------------------
# Tokenization
# ---------------------------------------------------------------------------------------------------------------------

def _tokenize_chunk(texts):
    tokenizer = clslib.BasicTokenizer(lowercase=True, remove_punct=False, remove_stopwords=False)
    return [" ".join(tokenizer.tokens(text)) for text in texts]


def tokenize_texts(texts, n_jobs=-1, chunk_size=5000):
    """
    The tutorial's BasicTokenizer (lowercase + NLTK word_tokenize), keeping punctuation and stopwords:
    NLTK's English stopword list contains "not", "no" and "nor", so removing stopwords would delete the
    strongest cue for contradiction. Each unique text is tokenized once (premises occur ~3 times in MNLI).
    Returns one space-joined string of tokens per text.
    """
    from joblib import Parallel, delayed
    unique = list(dict.fromkeys(texts))
    chunks = [unique[i:i + chunk_size] for i in range(0, len(unique), chunk_size)]
    results = Parallel(n_jobs=n_jobs)(delayed(_tokenize_chunk)(chunk) for chunk in chunks)
    lookup = dict(zip(unique, (joined for chunk in results for joined in chunk)))
    return [lookup[text] for text in texts]


def tokenize_frame(frame, cache_name=None, cache_dir=CACHE_DIR):
    """
    Add the columns premise_tokens and hypothesis_tokens (lists of str) to a copy of frame.
    With cache_name, the tokens are stored in cache_dir and reused on the next call.
    """
    path = Path(cache_dir) / f"tokens-{cache_name}.parquet" if cache_name else None
    cached = pd.read_parquet(path) if path is not None and path.exists() else None
    if cached is None or not cached.index.equals(frame.index):
        cached = pd.DataFrame({"premise": tokenize_texts(list(frame["premise"])),
                               "hypothesis": tokenize_texts(list(frame["hypothesis"]))}, index=frame.index)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            cached.to_parquet(path)
    frame = frame.copy()
    frame["premise_tokens"] = [s.split(" ") if s else [] for s in cached["premise"]]
    frame["hypothesis_tokens"] = [s.split(" ") if s else [] for s in cached["hypothesis"]]
    return frame


def is_word(token):
    """a token with at least one letter or digit (no punctuation), as in project 1's statistics"""
    return any(ch.isalnum() for ch in token)


def overlap_statistics(premise_tokens, hypothesis_tokens):
    """
    Project 1's 7 overlap statistics (part1.nli.OVERLAP_STATISTICS), computed on our word tokens
    instead of BPE tokens. Returns an array of shape (num_pairs, 7).
    """
    rows = []
    for premise, hypothesis in zip(premise_tokens, hypothesis_tokens):
        premise_set = set(premise)
        hypothesis_words = [t for t in hypothesis if is_word(t)]
        num_shared = sum(t in premise_set for t in hypothesis_words)
        premise_negated = any(t in NEGATION_WORDS for t in premise)
        hypothesis_negated = any(t in NEGATION_WORDS for t in hypothesis)
        rows.append([
            num_shared / max(len(hypothesis_words), 1),
            np.log1p(len(hypothesis_words) - num_shared),
            np.log1p(len(premise)),
            np.log1p(len(hypothesis)),
            premise_negated,
            hypothesis_negated,
            premise_negated != hypothesis_negated,
        ])
    return np.asarray(rows, dtype=np.float32).reshape(-1, len(OVERLAP_STATISTICS))


# ---------------------------------------------------------------------------------------------------------------------
# Pretrained embeddings
# ---------------------------------------------------------------------------------------------------------------------

HF_GLOVE = "https://huggingface.co/stanfordnlp/glove/resolve/main/"
STANFORD_GLOVE_2024 = "https://nlp.stanford.edu/data/wordvecs/"
FASTTEXT = "https://dl.fbaipublicfiles.com/fasttext/vectors-english/"
GENSIM_DATA = Path.home() / "gensim-data"

# url: archive or file to stream; member: file inside a zip (None = first file); header: first line is "count dims"
# local: optional local copies (tried first, e.g. gensim-data), as (path, header)
EMBEDDINGS = {
    "glove-6b-50d": dict(dims=50, url=HF_GLOVE + "glove.6B.zip", member="glove.6B.50d.txt", header=False,
                         local=[(GENSIM_DATA / "glove-wiki-gigaword-50/glove-wiki-gigaword-50.gz", True)],
                         corpus="Wikipedia 2014 + Gigaword 5 (6B tokens)", cased=False, vocab_size="400k"),
    "glove-6b-100d": dict(dims=100, url=HF_GLOVE + "glove.6B.zip", member="glove.6B.100d.txt", header=False,
                          local=[(GENSIM_DATA / "glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz", True)],
                          corpus="Wikipedia 2014 + Gigaword 5 (6B tokens)", cased=False, vocab_size="400k"),
    "glove-6b-300d": dict(dims=300, url=HF_GLOVE + "glove.6B.zip", member="glove.6B.300d.txt", header=False,
                          local=[(GENSIM_DATA / "glove-wiki-gigaword-300/glove-wiki-gigaword-300.gz", True)],
                          corpus="Wikipedia 2014 + Gigaword 5 (6B tokens)", cased=False, vocab_size="400k"),
    "glove-840b-300d": dict(dims=300, url=HF_GLOVE + "glove.840B.300d.zip", member="glove.840B.300d.txt", header=False,
                            corpus="Common Crawl (840B tokens)", cased=True, vocab_size="2.2M"),
    "glove-2024-wikigiga-50d": dict(dims=50, url=STANFORD_GLOVE_2024 + "glove.2024.wikigiga.50d.zip", member=None,
                                    header=False, corpus="Wikipedia 2024 + Gigaword 5 (the tutorial's model)",
                                    cased=False, vocab_size="1.3M"),
    "glove-2024-wikigiga-300d": dict(dims=300, url=STANFORD_GLOVE_2024 + "glove.2024.wikigiga.300d.zip", member=None,
                                     header=False, corpus="Wikipedia 2024 + Gigaword 5", cased=False, vocab_size="1.3M"),
    "fasttext-wiki-news-300d": dict(dims=300, url=FASTTEXT + "wiki-news-300d-1M.vec.zip", member=None, header=True,
                                    corpus="Wikipedia 2017 + UMBC + statmt news (16B tokens)", cased=True,
                                    vocab_size="1M"),
    "fasttext-crawl-300d": dict(dims=300, url=FASTTEXT + "crawl-300d-2M.vec.zip", member=None, header=True,
                                corpus="Common Crawl (600B tokens)", cased=True, vocab_size="2M"),
}


class _StreamReader:
    """A byte stream (file or HTTP response) with a small push-back buffer, read front to back without seeking."""

    def __init__(self, raw, chunk_size=1 << 20, progress=None):
        self.raw, self.chunk_size, self.progress, self.buffer = raw, chunk_size, progress, b""

    def _next_chunk(self):
        data = self.raw.read(self.chunk_size)
        if self.progress is not None:
            self.progress.update(len(data))
        return data

    def read(self, n):
        while len(self.buffer) < n:
            data = self._next_chunk()
            if not data:
                break
            self.buffer += data
        out, self.buffer = self.buffer[:n], self.buffer[n:]
        return out

    def read_chunk(self):
        if self.buffer:
            out, self.buffer = self.buffer, b""
            return out
        return self._next_chunk()

    def unread(self, data):
        self.buffer = data + self.buffer

    def skip(self, n):
        while n > 0:
            data = self.read(min(n, self.chunk_size))
            if not data:
                raise EOFError("unexpected end of stream")
            n -= len(data)


def _zip64_sizes(extra, compressed, uncompressed):
    """sizes from the zip64 extra field, for local headers whose 32-bit size fields are 0xFFFFFFFF"""
    i = 0
    while i + 4 <= len(extra):
        header_id, size = struct.unpack("<HH", extra[i:i + 4])
        if header_id == 0x0001:
            data, j = extra[i + 4:i + 4 + size], 0
            if uncompressed == 0xFFFFFFFF:
                uncompressed, j = struct.unpack("<Q", data[j:j + 8])[0], j + 8
            if compressed == 0xFFFFFFFF:
                compressed = struct.unpack("<Q", data[j:j + 8])[0]
            return compressed, uncompressed, True
        i += 4 + size
    return compressed, uncompressed, False


def _iter_zip_member(reader, member=None):
    """
    Yield the decompressed bytes of one member of a zip archive that is read as a stream, so a 2 GB archive
    never has to be stored on disk. member=None: the first file in the archive.
    """
    while True:
        header = reader.read(30)
        if len(header) < 30 or header[:4] != b"PK\x03\x04":
            raise ValueError(f"member {member!r} not found in the zip archive")
        _, flags, method, _, _, _, compressed, uncompressed, name_length, extra_length = struct.unpack(
            "<HHHHHIIIHH", header[4:30])
        name = reader.read(name_length).decode("utf-8", "replace")
        extra = reader.read(extra_length)
        compressed, uncompressed, _ = _zip64_sizes(extra, compressed, uncompressed)
        wanted = (name == member) if member is not None else not name.endswith("/")
        has_descriptor = bool(flags & 0x08)

        if not wanted and not has_descriptor:
            reader.skip(compressed)
            continue
        if method == 0 and not has_descriptor:
            remaining = compressed
            while remaining > 0:
                data = reader.read(min(remaining, reader.chunk_size))
                remaining -= len(data)
                yield data
            return
        if method != 8:
            raise ValueError(f"cannot stream zip member {name!r} (compression method {method})")

        decompressor = zlib.decompressobj(-15)
        while not decompressor.eof:
            data = reader.read_chunk()
            if not data:
                raise EOFError("unexpected end of stream inside a zip member")
            out = decompressor.decompress(data)
            if wanted and out:
                yield out
        reader.unread(decompressor.unused_data)
        if wanted:
            return
        if has_descriptor:  # optional signature, crc, then 32-bit or (zip64) 64-bit sizes
            signature = reader.read(4)
            if signature != b"PK\x07\x08":
                reader.unread(signature)
            reader.skip(4 + 8)
            following = reader.read(4)
            reader.unread(following)
            if following[:2] != b"PK":
                reader.skip(8)


def _iter_lines(chunks):
    rest = b""
    for chunk in chunks:
        lines = (rest + chunk).split(b"\n")
        rest = lines.pop()
        yield from lines
    if rest:
        yield rest


class _ResumableHTTP:
    """
    A file-like HTTP download that reconnects (with a Range request from the current position) when the connection
    stalls or drops, so streaming a 2 GB file does not have to start over.
    """

    def __init__(self, url, timeout=60, max_retries=20):
        self.url, self.timeout, self.max_retries, self.position = url, timeout, max_retries, 0
        self.response = self._open()
        self.headers = self.response.headers

    def _open(self):
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.position}-"} if self.position else {})
        return urllib.request.urlopen(request, timeout=self.timeout)

    def read(self, n):
        for attempt in range(self.max_retries + 1):
            try:
                data = self.response.read(n)
                self.position += len(data)
                return data
            except (OSError, TimeoutError) as error:  # socket timeouts, resets and http.client.IncompleteRead
                if attempt == self.max_retries:
                    raise
                print(f"\nconnection problem at byte {self.position:,} ({error!r}), reconnecting", flush=True)
                time.sleep(min(2 ** attempt, 30))
                try:
                    self.response.close()
                    self.response = self._open()
                except OSError:
                    pass

    def close(self):
        self.response.close()


def _open_byte_chunks(source, member, progress=None):
    """chunks of the (decompressed) embedding text, from a local file or a URL; zip, gz or plain text"""
    source = str(source)
    is_url = source.startswith("http://") or source.startswith("https://")
    raw = _ResumableHTTP(source) if is_url else open(source, "rb")
    if is_url and progress is not None:
        progress.total = int(raw.headers.get("Content-Length", 0)) or None
    if source.endswith(".zip"):
        yield from _iter_zip_member(_StreamReader(raw, progress=progress), member)
    elif source.endswith(".gz"):
        with gzip.GzipFile(fileobj=raw) as f:
            while data := f.read(1 << 20):
                yield data
    else:
        while data := raw.read(1 << 20):
            yield data
    raw.close()


def fetch_embeddings(name, keep, folder=EMBEDDINGS_DIR, source=None, header=None, overwrite=False):
    """
    Stream a pretrained embedding file and store only the vectors of the words in `keep` as {folder}/{name}.npz.

    Like the tutorial's PretrainedEmbeddings, words are lowercased and for clashes (e.g. "The" and "the" in a cased
    model) the first one wins, which is the most frequent one because these files are sorted by frequency.

    keep: set of lowercased words we need (the vocabulary of our data); everything else is skipped while streaming
    source: optional local path or URL instead of the registry entry (e.g. a manually downloaded zip)
    """
    spec = EMBEDDINGS[name]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out_path = folder / f"{name}.npz"
    if out_path.exists() and not overwrite:
        return out_path

    if source is None:
        local = [(path, has_header) for path, has_header in spec.get("local", []) if Path(path).exists()]
        source, header = (local[0] if local else (spec["url"], spec["header"]))
    elif header is None:
        header = spec["header"]

    dims, words, vectors, seen, total = spec["dims"], [], [], set(), 0
    with tqdm(desc=f"streaming {name}", unit="B", unit_scale=True) as progress:
        for i, line in enumerate(_iter_lines(_open_byte_chunks(source, spec["member"], progress))):
            if header and i == 0:
                continue
            space = line.find(b" ")
            if space <= 0:
                continue
            total += 1
            word = line[:space].decode("utf-8", "replace").lower()
            if word in keep and word not in seen:
                values = line[space + 1:].split()
                if len(values) != dims:  # some lines contain words with spaces; the tutorial's loader skips them too
                    continue
                seen.add(word)
                words.append(word)
                vectors.append(np.asarray(values, dtype=np.float32))

    np.savez(out_path, words=np.array(words), vectors=np.stack(vectors), total_words=total,
             source=str(source), name=name)
    return out_path


class Embeddings(clslib.PretrainedEmbeddings):
    """
    The interface of the tutorial's PretrainedEmbeddings (vocab, vectors, index, embed_word, ...), built from the
    filtered .npz files of fetch_embeddings. Rows: <pad> (zeros), <unk> (mean of all vectors, as in the tutorial),
    <sep> (a fixed random vector, only used when premise and hypothesis are read as one sequence), then the words.
    """
    sep_token = "<sep>"

    def __init__(self, words, vectors, name="", total_words=None, pad_token="<pad>", unk_token="<unk>", seed=0):
        specials = [pad_token, unk_token, self.sep_token]
        keep = [i for i, w in enumerate(words) if w not in specials]
        words, vectors = [words[i] for i in keep], np.asarray(vectors, dtype=np.float32)[keep]
        self.name, self.total_words = name, total_words
        self.pad_token, self.unk_token, self.num_dims = pad_token, unk_token, vectors.shape[1]
        self.vocab = clslib.Vocabulary(init=specials + list(words), default=unk_token, frozen=True)
        rng = np.random.default_rng(seed)
        sep = rng.normal(size=self.num_dims).astype(np.float32)
        sep *= np.linalg.norm(vectors, axis=1).mean() / np.linalg.norm(sep)
        self.vectors = np.vstack([np.zeros(self.num_dims, np.float32), vectors.mean(0), sep, vectors]).astype(np.float32)
        self._unit = None

    @classmethod
    def load(cls, name, folder=EMBEDDINGS_DIR):
        data = np.load(Path(folder) / f"{name}.npz")
        return cls(list(data["words"]), data["vectors"], name=name, total_words=int(data["total_words"]))

    @property
    def pad_id(self):
        return self.vocab.index(self.pad_token)

    @property
    def sep_id(self):
        return self.vocab.index(self.sep_token)

    @property
    def words(self):
        return self.vocab.words[3:]

    def randomized(self, seed=0):
        """Same vocabulary, but random vectors (same scale as the pretrained ones): the 'no pretraining' control."""
        other = copy.copy(self)
        rng = np.random.default_rng(seed)
        vectors = rng.normal(0, self.vectors[3:].std(), size=self.vectors.shape).astype(np.float32)
        vectors[self.pad_id] = 0
        other.vectors, other.name, other._unit = vectors, f"{self.name} (random)", None
        return other

    def unit_vectors(self):
        """rows scaled to length 1, so dot products are cosine similarities"""
        if self._unit is None:
            norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
            self._unit = self.vectors / np.maximum(norms, 1e-8)
        return self._unit

    def ids(self, tokens, max_len=None):
        lookup, unk = self.vocab._str2int, self.vocab.default_index
        ids = [lookup.get(t, unk) for t in tokens]
        return np.asarray(ids[:max_len] if max_len else ids, dtype=np.int64)


# ---------------------------------------------------------------------------------------------------------------------
# Encoded pairs
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class PairData:
    """
    Pairs ready for a model: token ids of premise and hypothesis (one array per pair), labels, and optionally
    extra dense statistics (num_pairs x d) or a sparse feature matrix (for the project 1 models).
    """
    premise: list
    hypothesis: list
    labels: np.ndarray
    statistics: np.ndarray = None
    sparse: object = None
    info: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.labels)

    def subset(self, rows):
        rows = np.asarray(rows)
        return PairData(
            premise=[self.premise[i] for i in rows] if self.premise is not None else None,
            hypothesis=[self.hypothesis[i] for i in rows] if self.hypothesis is not None else None,
            labels=self.labels[rows],
            statistics=self.statistics[rows] if self.statistics is not None else None,
            sparse=self.sparse[rows] if self.sparse is not None else None,
            info=self.info,
        )


def encode_pairs(frame, embeddings, max_len=None, with_statistics=True):
    """token ids for a tokenized frame (see tokenize_frame), plus project 1's overlap statistics"""
    return PairData(
        premise=[embeddings.ids(t, max_len) for t in frame["premise_tokens"]],
        hypothesis=[embeddings.ids(t, max_len) for t in frame["hypothesis_tokens"]],
        labels=frame["label"].to_numpy().astype(np.int64),
        statistics=overlap_statistics(frame["premise_tokens"], frame["hypothesis_tokens"]) if with_statistics else None,
        info={"embeddings": embeddings.name},
    )


def _pad(sequences, pad_id):
    lengths = [len(s) for s in sequences]
    batch = np.full((len(sequences), max(max(lengths), 1)), pad_id, dtype=np.int64)
    for i, s in enumerate(sequences):
        batch[i, :len(s)] = s
    return torch.from_numpy(batch)


def _to_device(tensor, device):
    """
    Copy to the device without waiting for the GPU: on cuda through pinned memory with non_blocking, so the next batch
    is prepared on the cpu while the GPU still works on the current one (a plain .to("cuda") synchronises).
    """
    if str(device).startswith("cuda"):
        return tensor.pin_memory().to(device, non_blocking=True)
    return tensor.to(device)


def _sequences(batch, key, sequences, pad_id, device):
    """
    Pad the sequences of one batch, sorted by decreasing length (on the cpu), and store with them their lengths
    (cpu, as pack_padded_sequence needs them) and the permutation back to the batch order. With the sorting done here,
    the recurrent encoder packs with enforce_sorted=True, which avoids two GPU synchronisations per call.
    """
    lengths = np.array([len(s) for s in sequences])
    order = np.argsort(-lengths, kind="stable")
    batch[key] = _to_device(_pad([sequences[i] for i in order], pad_id), device)
    batch[f"{key}_lengths"] = torch.from_numpy(np.maximum(lengths[order], 1))
    batch[f"{key}_unsort"] = _to_device(torch.from_numpy(np.argsort(order)), device)


def collate(data, rows, mode, pad_id, sep_id, use_statistics, device):
    """a batch (dict of tensors) for PairClassifier.forward, and the labels"""
    batch = {}
    if mode == "pair":
        _sequences(batch, "premise", [data.premise[i] for i in rows], pad_id, device)
        _sequences(batch, "hypothesis", [data.hypothesis[i] for i in rows], pad_id, device)
    elif mode == "hypothesis":
        _sequences(batch, "hypothesis", [data.hypothesis[i] for i in rows], pad_id, device)
    elif mode == "concat":
        _sequences(batch, "sequence", [np.concatenate([data.premise[i], [sep_id], data.hypothesis[i]]) for i in rows],
                   pad_id, device)
    else:
        raise ValueError(f"unknown mode {mode!r}")
    if use_statistics:
        batch["statistics"] = _to_device(torch.from_numpy(data.statistics[rows]).float(), device)
    labels = _to_device(torch.from_numpy(data.labels[rows]), device)
    return batch, labels


# ---------------------------------------------------------------------------------------------------------------------
# Encoders
# ---------------------------------------------------------------------------------------------------------------------

def _embedding_layer(embedding_matrix, padding_idx, freeze):
    # a copy (torch.tensor, not as_tensor): the model must own its weights, also when the matrix arrives read-only
    return nn.Embedding.from_pretrained(torch.tensor(np.asarray(embedding_matrix), dtype=torch.float32),
                                        freeze=freeze, padding_idx=padding_idx)


def _pool(states, valid, pooling):
    """pool states (B, T, D) over the valid positions (B, T)"""
    mask = valid.unsqueeze(-1)
    if pooling == "max":
        pooled = states.masked_fill(~mask, float("-inf")).max(dim=1).values
        return torch.where(torch.isinf(pooled), torch.zeros_like(pooled), pooled)  # all-padding rows
    total = (states * mask).sum(dim=1)
    if pooling == "sum":
        return total
    if pooling == "mean":
        return total / mask.sum(dim=1).clamp_min(1)
    raise ValueError(f"unknown pooling {pooling!r}")


class PoolEncoder(nn.Module):
    """
    Embed and pool: the tutorial's EmbedAndPoolEncoder (mean and sum give identical results), plus max pooling,
    which keeps the strongest value of each dimension instead of averaging it away.
    """

    def __init__(self, embedding_matrix, pooling="mean", padding_idx=0, freeze_embeddings=True):
        super().__init__()
        self.pooling = pooling
        self.embedding = _embedding_layer(embedding_matrix, padding_idx, freeze_embeddings)

    @property
    def enc_dim(self):
        return self.embedding.embedding_dim

    @property
    def pad_idx(self):
        return self.embedding.padding_idx

    def forward(self, x, lengths=None):
        return _pool(self.embedding(x), x.ne(self.pad_idx), self.pooling)


class RecurrentEncoder(nn.Module):
    """
    LSTM or GRU over the word embeddings, as the tutorial's LSTMEncoder, with:
    - bidirectional: read the sentence in both directions (encoding size 2 x hidden_size)
    - pooling: "last" (final state; for two directions the final states of both, concatenated, which the
      tutorial's hidden[-1] would get wrong), or "max" / "mean" over all states (InferSent's BiLSTM-max)
    - word_dropout: zero whole word embeddings during training, as in the tutorial
    """

    def __init__(self, embedding_matrix, hidden_size, cell="lstm", bidirectional=False, pooling="last",
                 num_layers=1, word_dropout=0.0, padding_idx=0, freeze_embeddings=True):
        super().__init__()
        self.embedding = _embedding_layer(embedding_matrix, padding_idx, freeze_embeddings)
        rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn(input_size=self.embedding.embedding_dim, hidden_size=hidden_size, num_layers=num_layers,
                       bidirectional=bidirectional, batch_first=True)
        self.cell, self.hidden_size, self.bidirectional = cell, hidden_size, bidirectional
        self.pooling, self.word_dropout = pooling, word_dropout

    @property
    def enc_dim(self):
        return self.hidden_size * (2 if self.bidirectional else 1)

    @property
    def pad_idx(self):
        return self.embedding.padding_idx

    def forward(self, x, lengths=None):
        """
        x: (B, T) token ids. lengths: optional cpu tensor of the sequence lengths, given by collate, in which case the
        rows of x are sorted by decreasing length; without it they are computed here (which synchronises with the GPU).
        """
        embedded = self.embedding(x)
        valid = x.ne(self.pad_idx)
        if self.training and self.word_dropout > 0:
            drop = (torch.rand(x.shape, device=x.device) < self.word_dropout) & valid
            embedded = embedded.masked_fill(drop.unsqueeze(-1), 0.0)
        if lengths is None:
            packed = pack_padded_sequence(embedded, valid.sum(dim=-1).clamp_min(1).cpu(), batch_first=True,
                                          enforce_sorted=False)
        else:
            packed = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=True)
        output, hidden = self.rnn(packed)
        if self.pooling == "last":
            h_n = hidden[0] if self.cell == "lstm" else hidden  # (num_layers * directions, B, H)
            return torch.cat([h_n[-2], h_n[-1]], dim=-1) if self.bidirectional else h_n[-1]
        states, _ = pad_packed_sequence(output, batch_first=True, total_length=x.shape[1])
        return _pool(states, valid, self.pooling)


def build_encoder(embeddings_matrix, encoder="pool", pad_id=0, freeze=True, pooling="mean", hidden_size=256,
                  bidirectional=False, num_layers=1, word_dropout=0.0, **_):
    if encoder == "pool":
        return PoolEncoder(embeddings_matrix, pooling=pooling, padding_idx=pad_id, freeze_embeddings=freeze)
    if encoder in ("lstm", "gru"):
        return RecurrentEncoder(embeddings_matrix, hidden_size, cell=encoder, bidirectional=bidirectional,
                                pooling=pooling, num_layers=num_layers, word_dropout=word_dropout,
                                padding_idx=pad_id, freeze_embeddings=freeze)
    raise ValueError(f"unknown encoder {encoder!r}")


# ---------------------------------------------------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------------------------------------------------

class PairClassifier(nn.Module):
    """
    Softmax regression on top of an encoder, for pairs.

    mode="pair": the same encoder turns premise and hypothesis into u and v, the classifier sees
        [u, v, |u - v|, u * v] (Conneau et al., 2017; the combination of project 1's interaction MLP)
    mode="hypothesis": only v (the hypothesis-only baseline: how far do annotation artifacts get us?)
    mode="concat": premise <sep> hypothesis read as one text, as the tutorial's single-text classifier would
    num_statistics > 0: extra dense features (project 1's overlap statistics) appended before the MLP
    hidden_sizes: the MLP's hidden layers (ReLU + dropout), then a linear layer and log-softmax
    """

    def __init__(self, encoder, mode="pair", hidden_sizes=(128,), dropout=0.1, num_statistics=0, num_classes=3):
        super().__init__()
        self.encoder, self.mode, self.num_statistics = encoder, mode, num_statistics
        d = encoder.enc_dim
        in_dim = (4 * d if mode == "pair" else d) + num_statistics
        layers = []
        for size in hidden_sizes:
            layers += [nn.Dropout(dropout), nn.Linear(in_dim, size), nn.ReLU()]
            in_dim = size
        layers += [nn.Dropout(dropout), nn.Linear(in_dim, num_classes), nn.LogSoftmax(dim=-1)]
        self.classifier = nn.Sequential(*layers)

    def encode(self, batch, key):
        """the encoding of one sequence of each pair, in batch order (collate sorts the rows by length)"""
        encoded = self.encoder(batch[key], batch.get(f"{key}_lengths"))
        unsort = batch.get(f"{key}_unsort")
        return encoded if unsort is None else encoded.index_select(0, unsort)

    def features(self, batch):
        if self.mode == "pair":
            u, v = self.encode(batch, "premise"), self.encode(batch, "hypothesis")
            parts = [u, v, torch.abs(u - v), u * v]
        elif self.mode == "hypothesis":
            parts = [self.encode(batch, "hypothesis")]
        else:
            parts = [self.encode(batch, "sequence")]
        if self.num_statistics:
            parts.append(batch["statistics"])
        return torch.cat(parts, dim=-1)

    def forward(self, batch):
        return self.classifier(self.features(batch))


def default_device(trainable_embeddings=False):
    """
    cuda if available, else Apple's mps, else cpu.

    Exception: on mps, models with trainable embeddings go to the cpu. In our measurements the embedding update was
    ~75x slower on mps than on the cpu (1683s vs 22s for the same small run), while frozen-embedding models are fine.
    """
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available() and not trainable_embeddings:
        return "mps"
    return "cpu"


class NLIClassifier:
    """
    fit/predict around a PairClassifier.

    As in project 1 (part1.nli.NeuralClassifier), we do not pick the epoch on the validation fold that we report:
    a share of the training fold's *premises* is held out for early stopping (whole premises, because each premise
    comes with one hypothesis per label). The tutorial's experiment.train picks the best epoch on the reported fold.

    build_model: function () -> PairClassifier
    seed: initialisation and shuffling seed (independent of the fold seed, for the training-variance experiment)
    sep_id: id of the separator token for mode="concat" (Embeddings.sep_id)
    """

    def __init__(self, build_model, batch_size=64, learning_rate=1e-3, weight_decay=1e-4, max_epochs=20, patience=2,
                 early_stopping_share=0.1, grad_clip=5.0, device=None, seed=0, sep_id=2, verbose=False,
                 eval_batch_size=1024):
        self.build_model = build_model
        self.batch_size, self.learning_rate, self.weight_decay = batch_size, learning_rate, weight_decay
        # evaluation (held-out loss, predictions) has no gradient step, so its batch size does not change any result
        # (only float rounding); large batches keep the GPU busy
        self.eval_batch_size = eval_batch_size
        self.max_epochs, self.patience, self.early_stopping_share = max_epochs, patience, early_stopping_share
        self.grad_clip, self.device, self.seed, self.verbose = grad_clip, device or default_device(), seed, verbose
        self.sep_id, self.pad_id = sep_id, None
        self.log_prefix = ""  # e.g. "pool/pair fold 3 | ", set by cross_validate

    def _batches(self, data, shuffle, rng=None, batch_size=None):
        batch_size = batch_size or self.batch_size
        order = rng.permutation(len(data)) if shuffle else np.arange(len(data))
        for start in range(0, len(order), batch_size):
            yield collate(data, order[start:start + batch_size], self.model.mode, self.pad_id, self.sep_id,
                          self.model.num_statistics > 0, self.device)

    def _run_epoch(self, data, optimizer=None, rng=None):
        """one pass over data: trains if an optimizer is given, otherwise only evaluates. returns loss, accuracy"""
        training = optimizer is not None
        self.model.train(training)
        criterion = nn.NLLLoss(reduction="sum")
        # sums stay on the device: reading them every batch (.item()) would make the cpu wait for the GPU each time
        float_type = torch.float32 if str(self.device).startswith("mps") else torch.float64  # mps has no float64
        total_loss = torch.zeros((), dtype=float_type, device=self.device)
        correct = torch.zeros((), dtype=torch.int64, device=self.device)
        batch_size = self.batch_size if training else self.eval_batch_size
        with torch.set_grad_enabled(training):
            for batch, labels in self._batches(data, shuffle=training, rng=rng, batch_size=batch_size):
                logprobs = self.model(batch)
                loss = criterion(logprobs, labels)
                if training:
                    optimizer.zero_grad()
                    (loss / len(labels)).backward()
                    if self.grad_clip:
                        nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    optimizer.step()
                total_loss += loss.detach().to(float_type)
                correct += (logprobs.argmax(-1) == labels).sum()
        return total_loss.item() / len(data), correct.item() / len(data)

    def fit(self, data, groups, held_out=None):
        """
        data: PairData of the training fold; groups: promptID per pair
        held_out: optional PairData for early stopping instead of holding out premises of data
        """
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        if held_out is None:
            groups = np.asarray(groups)
            unique_groups = rng.permutation(np.unique(groups))
            held_out_groups = unique_groups[:int(self.early_stopping_share * len(unique_groups))]
            is_held_out = np.isin(groups, held_out_groups)
            data, held_out = data.subset(np.flatnonzero(~is_held_out)), data.subset(np.flatnonzero(is_held_out))

        self.model = self.build_model().to(self.device)
        self.pad_id = self.model.encoder.pad_idx
        parameters = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=self.learning_rate, weight_decay=self.weight_decay)
        self.num_train, self.num_held_out = len(data), len(held_out)
        self.num_parameters = count_parameters(self.model)
        LOGGER.info(f"{self.log_prefix}training on {len(data):,} pairs, early stopping on {len(held_out):,} held-out pairs, "
                    f"{self.num_parameters:,} trainable parameters, device {self.device}, seed {self.seed}")

        best_loss, best_state, waited, self.history = np.inf, None, 0, []
        for epoch in range(1, self.max_epochs + 1):
            start = time.time()
            train_loss, train_acc = self._run_epoch(data, optimizer, rng)
            held_loss, held_acc = self._run_epoch(held_out)
            self.history.append(dict(epoch=epoch, train_loss=train_loss, train_accuracy=train_acc,
                                     held_out_loss=held_loss, held_out_accuracy=held_acc,
                                     seconds=time.time() - start))
            LOGGER.info(f"{self.log_prefix}epoch {epoch:2d} | train loss {train_loss:.4f} acc {train_acc:.4f} | "
                        f"held-out loss {held_loss:.4f} acc {held_acc:.4f} | {time.time() - start:.0f}s")
            if held_loss < best_loss:
                best_loss, waited = held_loss, 0
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in self.model.state_dict().items()}
            else:
                waited += 1
                if waited >= self.patience:
                    break
        self.model.load_state_dict(best_state)
        self.best_epoch = int(np.argmin([h["held_out_loss"] for h in self.history])) + 1
        LOGGER.info(f"{self.log_prefix}stopped after {len(self.history)} epochs, keeping epoch {self.best_epoch} "
                    f"(held-out loss {best_loss:.4f})")
        return self

    def save(self, path):
        """
        The trained weights (the kept epoch). Frozen pretrained embeddings are left out, they are reloaded from the
        embeddings file (run_cv.load_fold_model); trained embeddings (fine-tuned, random init) are kept.
        """
        frozen = [name for name, p in self.model.named_parameters() if not p.requires_grad]
        state = {k: v.detach().cpu() for k, v in self.model.state_dict().items() if k not in frozen}
        torch.save({"state_dict": state, "omitted_frozen": frozen, "best_epoch": self.best_epoch}, path)

    def predict_logprobs(self, data):
        self.model.eval()
        out = []
        with torch.no_grad():
            for batch, _ in self._batches(data, shuffle=False, batch_size=self.eval_batch_size):
                out.append(self.model(batch).float())
        return torch.cat(out).cpu().numpy()

    def predict(self, data):
        return self.predict_logprobs(data).argmax(-1)


def count_parameters(model, trainable_only=True):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


# ---------------------------------------------------------------------------------------------------------------------
# Cross-validation with results on disk
# ---------------------------------------------------------------------------------------------------------------------

def split_hash(validation_ids):
    """short fingerprint of a validation fold, to check that compared systems really used the same folds"""
    return hashlib.md5(np.sort(np.asarray(validation_ids)).astype(np.int64).tobytes()).hexdigest()[:10]


def system_dir(name, results_dir):
    return Path(results_dir) / name.replace("/", "__").replace(" ", "_")


def cross_validate(name, build_classifier, data, groups, splits, results_dir, eval_sets=None, folds=None,
                   config=None, overwrite=False):
    """
    Train and evaluate a fresh classifier on each fold, storing one file per fold:
    {results_dir}/{name}/fold-XX.npz with the validation ids and log-probabilities, the log-probabilities on each
    eval set (e.g. devtest, HANS), and a JSON blob with accuracy, best epoch, training history and config.
    Folds that already have a file are skipped, so an interrupted run continues where it stopped.

    build_classifier: function () -> object with fit(data, groups) and predict_logprobs(data)
    splits: list of (training_ids, validation_ids), e.g. part1.nli.grouped_splits(groups)
    eval_sets: {name: PairData} evaluated with every fold's model
    folds: which split indices to run (default: all)
    """
    out_dir = system_dir(name, results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = np.asarray(groups)
    for fold in (folds if folds is not None else range(len(splits))):
        path = out_dir / f"fold-{fold:02d}.npz"
        if path.exists() and not overwrite:
            continue
        with log_file(out_dir / f"fold-{fold:02d}.log"):
            run_fold(name, fold, build_classifier, data, groups, splits, out_dir, eval_sets, config)


def eval_accuracy(set_name, logprobs, labels):
    """accuracy on an eval set; HANS is 2-way (entailment vs non-entailment, neutral + contradiction count as non-)"""
    predictions = np.asarray(logprobs).argmax(-1)
    if set_name.startswith("hans"):
        return float(((predictions == 0) == (np.asarray(labels) == 0)).mean())
    return float((predictions == np.asarray(labels)).mean())


def run_fold(name, fold, build_classifier, data, groups, splits, out_dir, eval_sets, config):
    """train and evaluate one fold, and store everything about it (see cross_validate)"""
    prefix = f"{name} fold {fold} | "
    training_ids, validation_ids = splits[fold]
    started, start = now(), time.time()
    LOGGER.info(f"{prefix}start: {len(training_ids):,} training pairs, {len(validation_ids):,} validation pairs, "
                f"config {json.dumps(config, default=str)}")
    classifier = build_classifier()
    classifier.log_prefix = prefix
    classifier.fit(data.subset(training_ids), groups[training_ids])

    validation_logprobs = classifier.predict_logprobs(data.subset(validation_ids))
    accuracy = float((validation_logprobs.argmax(-1) == data.labels[validation_ids]).mean())
    arrays = {"validation_ids": np.asarray(validation_ids, dtype=np.int32),  # compact: ~80k ids per fold on all data
              "validation_logprobs": validation_logprobs.astype(np.float16)}
    eval_accuracies = {}
    for set_name, eval_data in (eval_sets or {}).items():
        logprobs = classifier.predict_logprobs(eval_data)
        arrays[f"eval__{set_name}"] = logprobs.astype(np.float16)
        eval_accuracies[set_name] = eval_accuracy(set_name, logprobs, eval_data.labels)

    model_path = out_dir / f"fold-{fold:02d}.pt"
    try:
        classifier.save(model_path)
    except Exception as error:  # a failed model save must not lose the results
        LOGGER.warning(f"{prefix}could not save the model: {error!r}")
        model_path = None

    meta = dict(
        system=name, fold=int(fold), accuracy=accuracy, eval_accuracy=eval_accuracies, split=split_hash(validation_ids),
        best_epoch=getattr(classifier, "best_epoch", None), history=getattr(classifier, "history", None),
        num_train=getattr(classifier, "num_train", None), num_held_out=getattr(classifier, "num_held_out", None),
        num_validation=len(validation_ids), num_parameters=getattr(classifier, "num_parameters", None),
        device=getattr(classifier, "device", "cpu"), seconds=time.time() - start, started=started, finished=now(),
        model_file=model_path.name if model_path else None, config=config or {}, environment=environment(),
    )
    path = out_dir / f"fold-{fold:02d}.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, meta=json.dumps(meta, default=str), **arrays)
    tmp.rename(path)  # the .npz appears only when everything is stored, so an interrupted fold is simply re-run
    LOGGER.info(f"{prefix}done: accuracy {accuracy:.4f}, best epoch {meta['best_epoch']}, "
                + ", ".join(f"{k} {v:.4f}" for k, v in eval_accuracies.items()) + f", {meta['seconds'] / 60:.1f} min")


def write_summary(results_dir):
    """summary.csv in results_dir: one row per finished fold of every system (rebuilt from the result files)"""
    rows = []
    for path in sorted(Path(results_dir).glob("*/fold-[0-9][0-9].npz")):
        with np.load(path) as data:
            meta = json.loads(str(data["meta"]))
        row = {"system": meta["system"], "fold": meta["fold"], "seed": meta["fold"] // 5, "accuracy": meta["accuracy"],
               "best_epoch": meta.get("best_epoch"), "epochs": len(meta.get("history") or []),
               "minutes": round(meta["seconds"] / 60, 2), "device": meta.get("device"), "finished": meta.get("finished"),
               "git_commit": (meta.get("environment") or {}).get("git_commit")}
        row.update({f"{k} accuracy": v for k, v in (meta.get("eval_accuracy") or {}).items()})
        rows.append(row)
    frame = pd.DataFrame(rows)
    if rows:  # written to a temporary file first: several jobs may finish folds in the same directory at once
        path = Path(results_dir) / "summary.csv"
        tmp = path.with_name(f".summary-{os.getpid()}.csv")
        frame.to_csv(tmp, index=False)
        tmp.replace(path)
    return frame


def load_results(name, results_dir):
    """
    Everything stored for one system: {fold: dict(meta..., validation_ids, validation_logprobs, eval={set: logprobs})}
    """
    out = {}
    for path in sorted(system_dir(name, results_dir).glob("fold-[0-9][0-9].npz")):
        with np.load(path) as data:
            meta = json.loads(str(data["meta"]))
            meta["validation_ids"] = data["validation_ids"]
            meta["validation_logprobs"] = data["validation_logprobs"].astype(np.float32)
            meta["eval"] = {k[len("eval__"):]: data[k].astype(np.float32) for k in data.files if k.startswith("eval__")}
        out[meta["fold"]] = meta
    return out


def available_systems(results_dir):
    return sorted(json.loads(str(np.load(p)["meta"]))["system"]
                  for p in Path(results_dir).glob("*/fold-00.npz"))


def accuracies(names, results_dir, folds=range(5), strict=True):
    """
    {system: [accuracy per fold]} for the requested folds, ready for part1.nli.compare / plot_accuracies.
    Checks that all systems were evaluated on identical folds. strict=False skips incomplete systems.
    """
    folds, out, reference = list(folds), {}, {}
    for name in names:
        results = load_results(name, results_dir)
        missing = [f for f in folds if f not in results]
        if missing:
            if strict:
                raise ValueError(f"{name}: folds {missing} missing in {results_dir}")
            continue
        for f in folds:
            if reference.setdefault(f, results[f]["split"]) != results[f]["split"]:
                raise ValueError(f"{name}: fold {f} differs from the other systems")
        out[name] = [results[f]["accuracy"] for f in folds]
    return out
