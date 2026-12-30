"""Measure prompt specificity of generated and held-out human continuations.

Each of four 64-token blocks ranks its own prompt against every original prompt.
Margin = own cosine minus mean distractor cosine. Top-1 credit splits ties. Potion
is the semantic view. Independent lexical scores use binary word TF-IDF fitted
only on the prompts. Clean margin removes copied or repeated 4-token spans from
lexical matches, retaining the original norm so short remnants get no boost.

EOS censors incomplete blocks. Survival includes every prompt. Bootstrap 95%
intervals resample prompts, pairing models and windows before resampling.
Change = last minus first among rows reaching both. The intervals condition on
the fixed prompt panel and trained checkpoints. They only assess topic retention.
Only numeric summaries and per-prompt scores are returned. No text is saved.
"""

import re
from collections import Counter
from math import fsum

import numpy as np

EOS = 50256
WIDTH = 64
BLOCKS = 4
_WORD = re.compile(r"[^\W_]{2,}")
METRICS = (
    "margin",
    "cosine",
    "top1",
    "lex_margin",
    "lex_cosine",
    "lex_top1",
    "clean_margin",
    "copy4",
    "repeat4",
    "distinct4",
    "survival",
)


def _ids(ids, width):
    a = np.asarray(ids)
    if a.ndim != 2 or a.shape[1] != width or a.dtype.kind not in "iu":
        raise ValueError(f"Expected a matrix of integer token IDs with width {width}")
    if np.any(a < 0) or np.any(a > EOS):
        raise ValueError("Invalid GPT-2 token ID")
    return a


def _words(text):
    return set(_WORD.findall(text.casefold()))


def _grams(ids):
    return {tuple(ids[i : i + 4]) for i in range(len(ids) - 3)}


def _specificity(cosines, owner):
    own = cosines[owner]
    margin = own - (cosines.sum() - own) / (len(cosines) - 1)
    ties = np.isclose(cosines, cosines.max(), rtol=1e-7, atol=1e-9)
    return margin, own, ties[owner] / ties.sum()


def _block_grams(ids, start, prompt_grams, seen):
    """Measure 61 internal 4-grams. Keep cross-block matches in the history and mask."""
    keep = np.ones(WIDTH, dtype=bool)
    copies = repeats = 0
    unique = set()
    for pos in range(max(start, 3), start + WIDTH):
        gram = tuple(ids[pos - 3 : pos + 1])
        copied, repeated = gram in prompt_grams, gram in seen
        seen.add(gram)
        if copied or repeated:
            keep[max(0, pos - start - 3) : pos - start + 1] = False
        if pos >= start + 3:
            copies += copied
            repeats += repeated
            unique.add(gram)
    n = WIDTH - 3
    return copies / n, repeats / n, len(unique) / n, keep


class TopicScorer:
    """Supply [N,128] prompts including BOS and a Potion-enabled CorpusEncoder."""

    def __init__(self, prompts, encoder):
        prompts = _ids(prompts, 128)
        if len(prompts) < 2 or np.any(prompts[:, 0] != EOS) or np.any(prompts[:, 1:] == EOS):
            raise ValueError("Need at least two prompts, each with a single leading BOS")
        if encoder.model is None:
            raise ValueError("Topic scoring requires a Potion-enabled encoder")
        self.encoder = encoder
        prompts = prompts[:, 1:].tolist()
        texts = [encoder.decode(row) for row in prompts]
        self.semantic = self._encode(texts)
        self.grams = [_grams(row) for row in prompts]
        self.terms = [_words(t) for t in texts]
        df = Counter(term for words in self.terms for term in words)
        # Each term present on both sides contributes its squared IDF.
        n = len(prompts)
        self.idf2 = {w: (1 + np.log((n + 1) / (count + 1))) ** 2 for w, count in df.items()}
        self.oov2 = (1 + np.log(n + 1)) ** 2
        self.norms = np.array([self._norm(words) for words in self.terms])

    def _encode(self, texts):
        vectors = np.asarray(
            self.encoder.model.encode(texts, normalize=True, max_length=None), dtype=np.float64
        )
        if vectors.ndim != 2 or len(vectors) != len(texts) or not np.isfinite(vectors).all():
            raise ValueError("Invalid sentence embeddings")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms > 0, norms, 1)

    def _norm(self, words):
        # Unseen query words still count in the denominator. fsum keeps scores
        # identical across jobs with different Python set iteration order.
        return np.sqrt(fsum(self.idf2.get(w, self.oov2) for w in words))

    def _lexical(self, words, norm):
        dots = np.array([fsum(self.idf2[w] for w in p & words) for p in self.terms])
        denom = self.norms * norm
        return dots / np.where(denom > 0, denom, 1)

    def score(self, ids):
        """Score [N,256] continuations in prompt order. All fields are [N,4]."""
        ids = _ids(ids, BLOCKS * WIDTH)
        if len(ids) != len(self.terms):
            raise ValueError("Continuation and prompt counts differ")
        alive = np.cumsum(ids == EOS, axis=1)[:, WIDTH - 1 :: WIDTH] == 0
        out = {metric: np.full(alive.shape, np.nan) for metric in METRICS}
        out["survival"] = alive.astype(float)
        texts = []
        for i, row in enumerate(ids.tolist()):
            seen = set()
            for b in range(int(alive[i].sum())):
                start = b * WIDTH
                tokens = row[start : start + WIDTH]
                text = self.encoder.decode(tokens)
                texts.append(text)
                words = _words(text)
                norm = self._norm(words)
                lex = _specificity(self._lexical(words, norm), i)
                out["lex_margin"][i, b], out["lex_cosine"][i, b], out["lex_top1"][i, b] = lex
                copy, repeat, distinct, keep = _block_grams(row, start, self.grams[i], seen)
                out["copy4"][i, b] = copy
                out["repeat4"][i, b] = repeat
                out["distinct4"][i, b] = distinct
                if keep.all():
                    out["clean_margin"][i, b] = lex[0]
                else:
                    # Decode contiguous retained spans separately to avoid fusing words
                    # across a removed phrase. Drop any words created by a BPE cut.
                    bounds = np.flatnonzero(np.diff(np.r_[False, keep, False])).reshape(-1, 2)
                    rest = " ".join(self.encoder.decode(tokens[a:z]) for a, z in bounds)
                    clean = self._lexical(words & _words(rest), norm)
                    out["clean_margin"][i, b] = _specificity(clean, i)[0]
        if texts:
            similarities = self._encode(texts) @ self.semantic.T
            for (i, b), cosines in zip(np.argwhere(alive), similarities):
                values = _specificity(cosines, i)
                out["margin"][i, b], out["cosine"][i, b], out["top1"][i, b] = values
        return out


def _arrays(scores):
    """Accept in-memory arrays or their JSON round trip, never include any raw IDs."""
    data = {key: np.asarray(scores[key], dtype=float) for key in METRICS}
    first = data["margin"]
    if first.ndim != 2 or first.shape[1] != BLOCKS:
        raise ValueError("Expected prompt-by-block scores")
    if any(v.shape != first.shape or np.isinf(v).any() for v in data.values()):
        raise ValueError("Invalid score shapes or values")
    return data


def numeric(scores):
    """Return only per-prompt numbers with missing blocks represented by JSON null."""
    return {k: np.where(np.isnan(a), None, a).tolist() for k, a in _arrays(scores).items()}


def summarize(scores, *, draws=4096, seed=7):
    """Prompt means and percentile intervals for each block and paired late-minus-early."""
    if type(draws) is not int or draws < 1:
        raise ValueError("draws must be a positive integer")
    rng = np.random.default_rng(seed)
    samples = {}

    def estimate(x):
        values = x[np.isfinite(x)]
        n = len(values)
        result = {"mean": float(values.mean()) if n else None, "n": n, "lo": None, "hi": None}
        if n > 1:
            if n not in samples:
                samples[n] = rng.integers(n, size=(draws, n))
            bootstrap = values[samples[n]].mean(axis=1)
            result["lo"], result["hi"] = np.quantile(bootstrap, [0.025, 0.975]).tolist()
        return result

    result = {}
    for key, x in _arrays(scores).items():
        change = x[:, -1] - x[:, 0]
        result[key] = {
            "blocks": [estimate(col) for col in x.T],
            "early_matched": estimate(x[np.isfinite(change), 0]),
            "change": estimate(change),
        }
    return result


def paired(scores, baseline, *, draws=4096, seed=7):
    """Model minus baseline within prompt, including paired differences of changes."""
    a, b = _arrays(scores), _arrays(baseline)
    if a["margin"].shape != b["margin"].shape:
        raise ValueError("Paired comparisons require the same prompts in the same order")
    return summarize({k: a[k] - b[k] for k in METRICS}, draws=draws, seed=seed)
