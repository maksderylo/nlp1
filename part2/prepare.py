"""
One-off preparation, run from the repository root:

    python -m part2.prepare                                  # tokenize MNLI + HANS (cached in part2/results/cache)
    python -m part2.prepare --embeddings glove-6b-300d glove-840b-300d fasttext-crawl-300d

Embedding files are streamed and only the vectors of words that occur in MNLI or HANS are kept
(part2/embeddings/{name}.npz, ~100 MB instead of several GB per model).
"""
import argparse
from collections import Counter

from . import nli


def load_tokenized():
    """MNLI (all splits) and HANS, tokenized with the tutorial's tokenizer (cached after the first call)"""
    mnli = nli.tokenize_frame(nli.load_mnli(), cache_name="mnli")
    hans = nli.tokenize_frame(nli.load_hans(), cache_name="hans")
    return mnli, hans


def vocabulary(*frames):
    counts = Counter()
    for frame in frames:
        for column in ["premise_tokens", "hypothesis_tokens"]:
            for tokens in frame[column]:
                counts.update(tokens)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embeddings", nargs="*", default=[], choices=list(nli.EMBEDDINGS))
    parser.add_argument("--source", help="local file or URL to use instead of the registry (one embedding only)")
    args = parser.parse_args()

    mnli, hans = load_tokenized()
    counts = vocabulary(mnli, hans)
    print(f"MNLI + HANS: {len(mnli) + len(hans):,} pairs, {len(counts):,} token types")
    for name in args.embeddings:
        path = nli.fetch_embeddings(name, keep=set(counts), source=args.source)
        emb = nli.Embeddings.load(name)
        print(f"{name}: {len(emb.words):,} of our {len(counts):,} types found "
              f"(file has {emb.total_words:,} words) -> {path}")


if __name__ == "__main__":
    main()
