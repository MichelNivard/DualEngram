"""Measure how closely adjacent sentences resemble the held-out human continuations.

Use the same frozen Potion embeddings, text segmentation and validity rules
on both sides. A prompt ending inside a sentence is handled by splitting the
joint text first and skipping the sentence that crosses the prompt boundary.
"""

import re

import numpy as np
import pysbd

END = re.compile(r"""[.!?…]["”’'»)\]}]*\s*$""")
EOS = 50256


def first_three(segmenter, prompt, continuation):
    """First three complete, punctuation-terminated sentences after the prompt."""
    text = prompt + continuation
    output = []
    for span in segmenter.segment(text):
        start = span.start + len(span.sent) - len(span.sent.lstrip())
        sentence = span.sent.strip()
        if start < len(prompt) or not END.search(sentence):
            continue
        if not any(ch.isalnum() for ch in sentence):
            continue
        output.append(sentence)
        if len(output) == 3:
            break
    return output


def measure(prompts, continuations, encoder):
    """Return two scores per prompt, preserving missing or incomplete pairs."""
    segmenter = pysbd.Segmenter(language="en", clean=False, char_span=True)
    loc, text = [], []
    for i, (p, seq) in enumerate(zip(prompts, continuations, strict=True)):
        stop = np.flatnonzero(seq == EOS)
        after = encoder.decode(seq[: int(stop[0])] if len(stop) else seq)
        for j, sentence in enumerate(
            first_three(segmenter, encoder.decode(p[1:]), after)
        ):
            loc.append((i, j))
            text.append(sentence)
    vectors = {}
    repeats = {}
    if text:
        emb = encoder.model.encode(text, normalize=True, max_length=None)
        for ij, raw, v in zip(
            loc, text, np.asarray(emb, dtype=np.float64), strict=True
        ):
            length = np.linalg.norm(v)
            if np.isfinite(length) and length > 0:
                vectors[ij] = v / length
                repeats[ij] = " ".join(raw.casefold().split())
    cos = [[None, None] for _ in prompts]
    exact = [[None, None] for _ in prompts]
    for i in range(len(prompts)):
        for j in (0, 1):
            a, b = (i, j), (i, j + 1)
            if a in vectors and b in vectors:
                cos[i][j] = float(np.clip(vectors[a] @ vectors[b], -1, 1))
                exact[i][j] = int(repeats[a] == repeats[b])
    return {"cosine": cos, "exact_repeat": exact}


def compare(generated, reference, seed=719, draws=4096):
    """Pair by prompt and transition. Pool the available matched pairs for W1.

    With equal empirical sample sizes the one-dimensional Wasserstein distance
    is the mean absolute difference of sorted scores. Resample whole prompts
    for the signed mean gap and swap whole prompts for a noise reference.
    """
    g, h = (np.array(d["cosine"], dtype=float) for d in (generated, reference))
    if g.shape != h.shape or g.ndim != 2 or g.shape[1] != 2:
        raise ValueError("Need matched [N,2] arrays")
    rng = np.random.default_rng(seed)
    ok = np.isfinite(g) & np.isfinite(h)
    rows = ok.any(1)
    if not rows.any():
        return {"pairs": 0, "prompts": 0}
    gg, hh = g[ok], h[ok]
    diff = gg - hh
    counts = ok.sum(1)[rows]
    sums = np.where(ok, g - h, 0).sum(1)[rows]
    resample = rng.integers(len(counts), size=(draws, len(counts)))
    signed = sums[resample].sum(1) / counts[resample].sum(1)
    swaps = (
        rng.integers(2, size=(draws, len(counts))).astype(bool).repeat(counts, axis=1)
    )
    x, y = np.where(swaps, gg, hh), np.where(swaps, hh, gg)
    null = np.abs(np.sort(x, axis=1) - np.sort(y, axis=1)).mean(1)
    return {
        "pairs": len(gg),
        "prompts": len(counts),
        "human_mean": float(hh.mean()),
        "model_mean": float(gg.mean()),
        "bias": float(diff.mean()),
        "bias_interval": np.quantile(signed, [0.025, 0.975]).tolist(),
        "wasserstein": float(np.abs(np.sort(gg) - np.sort(hh)).mean()),
        "swap_median": float(np.median(null)),
        "swap_p95": float(np.quantile(null, 0.95)),
        "model_quantiles": np.quantile(gg, [0.1, 0.5, 0.9]).tolist(),
        "human_quantiles": np.quantile(hh, [0.1, 0.5, 0.9]).tolist(),
        "exact_repeat": float(
            np.array(generated["exact_repeat"], dtype=float)[ok].mean()
        ),
        "near_repeat": float(np.mean(gg >= 0.95)),
        "by_pair": [
            float(g[:, j][ok[:, j]].mean()) if ok[:, j].any() else None for j in (0, 1)
        ],
        "n_by_pair": ok.sum(0).tolist(),
    }
