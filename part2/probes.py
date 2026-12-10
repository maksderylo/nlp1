"""
What do pretrained embeddings give us for NLI?

- coverage and tokenization checks (section 1 of project.ipynb): does the embedding model know our tokens?
- lexical relations (section 2): how similar are synonyms, antonyms, hypernyms and random pairs (WordNet)?
- soft overlap (section 2): project 1's word overlap, but with embedding similarity instead of identical strings
- input features for the error analysis (section 6)
"""
import random
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import nli


# ---------------------------------------------------------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------------------------------------------------------

def coverage(embeddings, frame, by=None):
    """
    How much of our text the embedding model knows. One row per group (e.g. split or genre):
    - type coverage: share of distinct tokens with a vector
    - token coverage: share of running tokens with a vector (what the model actually sees)
    - word token coverage: the same, only for tokens with a letter or digit (punctuation excluded)
    - pairs fully covered: share of pairs without any unknown word
    """
    known = embeddings.vocab._str2int
    groups = [("all", frame)] if by is None else list(frame.groupby(by, sort=False))
    rows = []
    for group, part in groups:
        types, n_tokens, n_known, n_words, n_known_words, full = set(), 0, 0, 0, 0, 0
        for premise, hypothesis in zip(part["premise_tokens"], part["hypothesis_tokens"]):
            pair_ok = True
            for token in premise + hypothesis:
                types.add(token)
                n_tokens += 1
                hit = token in known
                n_known += hit
                if nli.is_word(token):
                    n_words += 1
                    n_known_words += hit
                    pair_ok &= hit
            full += pair_ok
        rows.append({
            "group": group,
            "type coverage": sum(t in known for t in types) / len(types),
            "token coverage": n_known / n_tokens,
            "word token coverage": n_known_words / max(n_words, 1),
            "pairs fully covered": full / len(part),
        })
    return pd.DataFrame(rows).set_index("group")


def coverage_table(embeddings_by_name, frame, by=None):
    """coverage() for several embedding models, one column block per model"""
    return pd.concat({name: coverage(emb, frame, by) for name, emb in embeddings_by_name.items()}, axis=1)


def token_counts(frame):
    counts = Counter()
    for column in ["premise_tokens", "hypothesis_tokens"]:
        for tokens in frame[column]:
            counts.update(tokens)
    return counts


def unknown_words(embeddings, counts, n=25, words_only=True):
    """the most frequent tokens of our data that the embedding model does not know"""
    known = embeddings.vocab._str2int
    missing = [(t, c) for t, c in counts.most_common() if t not in known and (nli.is_word(t) or not words_only)]
    return missing[:n]


# tokens produced by the tutorial's NLTK (Penn Treebank-style) tokenizer that a mismatched embedding model may lack:
# clitics ("does n't", "ca n't", "wo n't", "I 'm"), "gonna" -> "gon na", quotes -> `` and '', and spoken-language words
TOKENIZATION_PROBES = ["n't", "'s", "'m", "'re", "'ll", "'ve", "'d", "ca", "wo", "gon", "na", "``", "''", "--", "...",
                       "uh", "um", "yeah", "okay", "gonna", "cannot", "not", "never", "nobody"]


def tokenization_checks(embeddings_by_name, counts, probes=TOKENIZATION_PROBES):
    """for each probe token: how often it occurs in our data and whether each embedding model has a vector for it"""
    table = pd.DataFrame({name: {p: p in emb.vocab._str2int for p in probes}
                          for name, emb in embeddings_by_name.items()})
    table.insert(0, "count in MNLI", [counts.get(p, 0) for p in probes])
    return table


# ---------------------------------------------------------------------------------------------------------------------
# Similarity
# ---------------------------------------------------------------------------------------------------------------------

def cosine(embeddings, a, b):
    unit = embeddings.unit_vectors()
    return float(unit[embeddings.index(a)] @ unit[embeddings.index(b)])


def neighbours(embeddings, word, k=10, candidates=None):
    """
    the k nearest words by cosine similarity. candidates: optional list of words to search in
    (e.g. frequent MNLI words; rare words often have noisy vectors that crowd the list)
    """
    unit = embeddings.unit_vectors()
    ids = np.arange(3, len(unit)) if candidates is None else np.array(
        [embeddings.index(w) for w in candidates if w in embeddings])
    query = embeddings.index(word)
    similarities = unit[ids] @ unit[query]
    order = np.argsort(-similarities)
    out = [(embeddings.word(int(ids[i])), float(similarities[i])) for i in order if ids[i] != query]
    return out[:k]


def wordnet_relation_pairs(words, max_pairs=300, seed=0):
    """
    Word pairs from WordNet for four relations, restricted to `words` (so every pair can be embedded by every model):
    synonym (same synset), antonym (lemma antonyms), hypernym (a direct hypernym: dog -> canine), and random pairs.
    """
    from nltk.corpus import wordnet as wn
    words = list(words)
    vocabulary = set(words)
    pairs = {"synonym": set(), "antonym": set(), "hypernym": set()}

    def ok(a, b):
        return a != b and a in vocabulary and b in vocabulary

    for word in words:
        for synset in wn.synsets(word):
            lemmas = [l for l in synset.lemmas() if l.name().lower() == word]
            for lemma in synset.lemmas():
                other = lemma.name().lower()
                if ok(word, other):
                    pairs["synonym"].add(tuple(sorted((word, other))))
            for lemma in lemmas:
                for antonym in lemma.antonyms():
                    other = antonym.name().lower()
                    if ok(word, other):
                        pairs["antonym"].add(tuple(sorted((word, other))))
            for hypernym in synset.hypernyms():
                for lemma in hypernym.lemmas():
                    other = lemma.name().lower()
                    if ok(word, other):
                        pairs["hypernym"].add((word, other))  # ordered: word is a kind of other

    rng = random.Random(seed)
    rows = []
    for relation, found in pairs.items():
        found = sorted(found)
        rng.shuffle(found)
        rows += [(relation, a, b) for a, b in found[:max_pairs]]
    for _ in range(max_pairs):
        a, b = rng.sample(words, 2)
        rows.append(("random", a, b))
    return pd.DataFrame(rows, columns=["relation", "a", "b"])


def relation_similarities(embeddings_by_name, pairs):
    """cosine similarity of every pair under every embedding model (long format)"""
    frames = []
    for name, emb in embeddings_by_name.items():
        unit = emb.unit_vectors()
        a = np.array([emb.index(w) for w in pairs["a"]])
        b = np.array([emb.index(w) for w in pairs["b"]])
        frames.append(pairs.assign(embeddings=name, cosine=np.sum(unit[a] * unit[b], axis=1)))
    return pd.concat(frames, ignore_index=True)


def relation_separability(similarities):
    """
    ROC AUC of cosine similarity for telling relations apart, per embedding model:
    1.0 = cosine separates them perfectly, 0.5 = cosine cannot tell them apart at all.
    """
    tests = [("synonym", "random"), ("antonym", "random"), ("synonym", "antonym"), ("hypernym", "random")]
    rows = {}
    for name, part in similarities.groupby("embeddings", sort=False):
        row = {}
        for positive, negative in tests:
            sub = part[part["relation"].isin([positive, negative])]
            row[f"{positive} vs {negative}"] = roc_auc_score(sub["relation"] == positive, sub["cosine"])
        rows[name] = row
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------------------------------------------------
# Soft overlap and other pair features
# ---------------------------------------------------------------------------------------------------------------------

def alignment_features(embeddings, premise_tokens, hypothesis_tokens):
    """
    For every hypothesis word, its best match in the premise: 1 for the same word, otherwise the highest cosine
    similarity to any premise word (0 if either side has no vector). Per pair:
    - exact overlap: share of hypothesis words that occur in the premise (project 1)
    - soft overlap: mean best match (synonyms and paraphrases count as partially shared)
    - weakest alignment: the lowest best match, i.e. the hypothesis word least supported by the premise
    """
    unit = embeddings.unit_vectors()
    known = embeddings.vocab._str2int
    rows = []
    for premise, hypothesis in zip(premise_tokens, hypothesis_tokens):
        premise_words = [t for t in premise if nli.is_word(t)]
        hypothesis_words = [t for t in hypothesis if nli.is_word(t)]
        if not hypothesis_words:
            rows.append((0.0, 0.0, 0.0))
            continue
        premise_set = set(premise_words)
        premise_ids = [known[t] for t in premise_set if t in known]
        premise_matrix = unit[premise_ids] if premise_ids else None
        best = []
        for word in hypothesis_words:
            if word in premise_set:
                best.append(1.0)
            elif word in known and premise_matrix is not None:
                best.append(float(np.max(premise_matrix @ unit[known[word]])))
            else:
                best.append(0.0)
        exact = np.mean([w in premise_set for w in hypothesis_words])
        rows.append((exact, float(np.mean(best)), float(np.min(best))))
    return pd.DataFrame(rows, columns=["exact overlap", "soft overlap", "weakest alignment"])


def wordnet_antonyms(words):
    """{word: set of WordNet antonyms}, for the words in `words`"""
    from nltk.corpus import wordnet as wn
    antonyms = {}
    for word in words:
        found = {a.name().lower() for s in wn.synsets(word) for l in s.lemmas() if l.name().lower() == word
                 for a in l.antonyms()}
        if found:
            antonyms[word] = found
    return antonyms


def has_antonym_pair(premise_tokens, hypothesis_tokens, antonyms):
    """does the hypothesis contain a new word whose WordNet antonym occurs in the premise? (e.g. enter / depart)"""
    out = []
    for premise, hypothesis in zip(premise_tokens, hypothesis_tokens):
        premise_set = set(premise)
        out.append(any(w not in premise_set and antonyms.get(w, set()) & premise_set for w in hypothesis))
    return np.array(out)


def shuffle_tokens(frame, column="hypothesis_tokens", seed=0):
    """a copy of a tokenized frame with the word order of one side shuffled (a probe for word-order sensitivity)"""
    rng = np.random.default_rng(seed)
    frame = frame.copy()
    frame[column] = [list(rng.permutation(tokens)) if len(tokens) > 1 else tokens for tokens in frame[column]]
    return frame


def error_analysis_features(frame, embeddings, training_counts, antonyms, rare_threshold=5):
    """
    Interpretable features of each pair, for the Bayesian error analysis (part2.analysis.fit_bda_model):
    lengths, exact and soft overlap, the weakest alignment, negation mismatch, an antonym between the sentences,
    the share of words without a vector, and the share of words that are rare in our training sample.
    """
    alignment = alignment_features(embeddings, frame["premise_tokens"], frame["hypothesis_tokens"])
    statistics = nli.overlap_statistics(frame["premise_tokens"], frame["hypothesis_tokens"])
    known = embeddings.vocab._str2int
    unknown_share, rare_share = [], []
    for premise, hypothesis in zip(frame["premise_tokens"], frame["hypothesis_tokens"]):
        words = [t for t in premise + hypothesis if nli.is_word(t)]
        unknown_share.append(np.mean([t not in known for t in words]) if words else 0.0)
        rare_share.append(np.mean([training_counts.get(t, 0) < rare_threshold for t in words]) if words else 0.0)
    return pd.DataFrame({
        "premise length (log)": statistics[:, 2],
        "hypothesis length (log)": statistics[:, 3],
        "exact overlap": alignment["exact overlap"].to_numpy(),
        "soft overlap": alignment["soft overlap"].to_numpy(),
        "weakest alignment": alignment["weakest alignment"].to_numpy(),
        "negation in only one": statistics[:, 6],
        "antonym pair": has_antonym_pair(frame["premise_tokens"], frame["hypothesis_tokens"], antonyms).astype(float),
        "unknown words": unknown_share,
        "rare words": rare_share,
    }, index=frame.index)
