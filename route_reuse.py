"""Descriptive expert reuse on one reader's held-out routing trace.

analyze(tokens, routes) returns aggregate numbers only. Usage covers every
position including BOS, counting each selected row equally. For text comparisons
we retain one copy of each nonempty document, skip near-duplicate pairs and
match exactly on the current GPT-2 ID, bigram or trigram. Within each suffix
type we contrast the most and least similar fifths of document pairs, keeping
ties and skipping groups with overlapping tails. Within each tail all unordered
occurrence pairs count equally. Across types each matched type has equal weight,
so the high and low groups have identical lexical composition.

Similarity is a proxy for topic. It uses the full available document, including
later text, only for this offline analysis. It can reflect style and shared
vocabulary. Overlap measures selected addresses, ignoring gates and weights.
Pairs reuse documents and positions and are not independent observations.
"""

import math

import numpy as np
from scipy.sparse import csr_matrix

BOS = 50256
ROWS = 1560**2
TOP = 8
WINDOW = 1024


def _documents(tokens):
    """Deduplicate exact nonempty documents before computing document frequency."""
    starts = np.flatnonzero(tokens == BOS)
    if not len(starts) or starts[0] != 0:
        starts = np.r_[-1, starts]
    docs = np.full(len(tokens), -1, dtype=np.int32)
    seen = set()
    for a, b in zip(starts + 1, np.r_[starts[1:], len(tokens)]):
        if a >= b:
            continue
        key = tokens[a:b].tobytes()
        if key in seen:
            continue
        docs[a:b] = len(seen)
        seen.add(key)
    if len(seen) > 512:
        raise ValueError("This diagnostic supports up to 512 documents per trace")
    return docs, len(seen)


def _tfidf(tokens, docs, count):
    pos = np.flatnonzero(docs >= 0)
    # Index columns by observed token ranks to bound the dense working set.
    _, ids = np.unique(tokens, return_inverse=True)
    tf = np.zeros((count, int(ids.max()) + 1))
    np.add.at(tf, (docs[pos], ids[pos]), 1.0)
    idf = 1 + np.log((1 + count) / (1 + np.count_nonzero(tf, axis=0)))
    np.log1p(tf, out=tf)
    tf *= idf
    gram = tf @ tf.T
    lengths = np.sqrt(np.diag(gram))
    keep = gram < 0.95 * np.outer(lengths, lengths)
    return ids, tf, gram, keep


def _overlap(routes, local_docs, num_docs):
    """Sum set intersections over all position pairs without expanding them.

    Entry (d,e) counts the positions in document d selecting expert e for the
    current suffix. The off-diagonal Gram entries sum cross-document overlaps.
    """
    experts, ids = np.unique(routes.ravel(), return_inverse=True)
    selected = csr_matrix(
        (np.ones(ids.size, dtype=np.int64), (local_docs.repeat(TOP), ids)),
        shape=(num_docs, len(experts)),
    )
    return (selected @ selected.T).toarray()


def _summary(order, tokens, docs, routes, ids, tf, gram, keep):
    end = np.flatnonzero((docs >= 0) & (np.arange(len(tokens)) % WINDOW >= order - 1))
    end = end[docs[end] == docs[end - order + 1]]
    key = tokens[end].copy()
    for lag in range(1, order):
        key = key * (BOS + 1) + tokens[end - lag]
    # Stable sorting preserves document order inside each lexical group.
    idx = np.argsort(key, kind="stable")
    groups = np.split(end[idx], 1 + np.flatnonzero(np.diff(key[idx])))
    n_types = 0
    pairs = [0, 0]
    shared = [0.0, 0.0]
    similarity = [0.0, 0.0]
    for pos in groups:
        if len(pos) < 3:
            continue
        active, local, counts = np.unique(
            docs[pos], return_inverse=True, return_counts=True
        )
        if len(active) < 3:
            continue
        # Remove every occurrence of all matched token IDs in both articles.
        cols = np.unique(ids[pos[0] - order + 1 : pos[0] + 1])
        removed = tf[np.ix_(active, cols)]
        dots = gram[np.ix_(active, active)] - removed @ removed.T
        norms = np.sqrt(np.maximum(0, dots.diagonal()))
        i, j = np.triu_indices(len(active), 1)
        valid = keep[active[i], active[j]] & (norms[i] > 1e-6) & (norms[j] > 1e-6)
        i, j = i[valid], j[valid]
        if len(i) < 2:
            continue
        cos = np.round(np.clip(dots[i, j] / (norms[i] * norms[j]), 0, 1), 12)
        k = (len(i) - 1) // 5
        sorted_cos = np.sort(cos)
        low, high = sorted_cos[k], sorted_cos[-1 - k]
        if low >= high:
            continue
        hits = _overlap(routes[pos], local, len(active))[i, j]
        weights = counts[i] * counts[j]
        for z, select in enumerate((cos <= low, cos >= high)):
            total = int(weights[select].sum())
            pairs[z] += total
            shared[z] += hits[select].sum() / (TOP * total)
            similarity[z] += weights[select] @ cos[select] / total
        n_types += 1
    result = {"types": n_types, "low_pairs": pairs[0], "high_pairs": pairs[1]}
    for z, side in enumerate(("low", "high")):
        result[side + "_cosine"] = float(similarity[z] / n_types) if n_types else None
        result[side + "_share"] = float(shared[z] / n_types) if n_types else None
    result["difference_pp"] = (
        float(100 * (shared[1] - shared[0]) / n_types) if n_types else None
    )
    return result


def analyze(tokens, routes):
    """Return JSON-native, aggregate statistics for one [positions, 8] reader."""
    tokens, routes = np.asarray(tokens), np.asarray(routes)
    if (
        tokens.ndim != 1
        or not 0 < len(tokens) <= 131072
        or not np.issubdtype(tokens.dtype, np.integer)
        or tokens.min() < 0
        or tokens.max() > BOS
    ):
        raise ValueError("Expected 1 to 131072 GPT-2 IDs")
    if (
        routes.shape != (len(tokens), TOP)
        or not np.issubdtype(routes.dtype, np.integer)
        or routes.min() < 0
        or routes.max() >= ROWS
        or np.any(np.diff(np.sort(routes, axis=1), axis=1) == 0)
    ):
        raise ValueError("Expected eight distinct valid expert IDs per position")
    tokens = tokens.astype(np.int64, copy=False)
    docs, count = _documents(tokens)
    ids, tf, gram, keep = _tfidf(tokens, docs, count)
    usage = np.unique(routes.ravel(), return_counts=True)[1]
    p = usage / routes.size
    k = min(len(p), ROWS // 100)
    output = {
        "positions": len(tokens),
        "selections": int(routes.size),
        "rows": ROWS,
        "distinct_rows": len(p),
        "coverage": float(len(p) / ROWS),
        "top_1pct_share": float(np.partition(usage, -k)[-k:].sum() / routes.size),
        "effective_rows": math.exp(float(-(p * np.log(p)).sum())),
        "unique_documents": count,
        "eligible_doc_pairs": int(np.triu(keep, 1).sum()),
    }
    for order, label in enumerate(("token", "bigram", "trigram"), 1):
        output[label] = _summary(order, tokens, docs, routes, ids, tf, gram, keep)
    return output
