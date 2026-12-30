"""Directly compare generated and actual sentence j for j = 2, 3, 4.

No new sampling. Reuse the private files from distribution_eval.py.
Check revision, request digest, sampled IDs and the adjacent-score masks.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from corpus import CorpusEncoder
from distribution_eval import prompt_hash
from distribution_prompts import segmenter, verify
from distribution_score import read_generated, sentences
from eight import NAMES, REPOS

ROOT = Path(__file__).resolve().parent


def vectors(rows, encoder):
    """Keep [prompt, position, feature] order, retaining incomplete positions as NaN."""
    valid = np.array([[s is not None for s in row] for row in rows])
    strings = [s for row in rows for s in row if s is not None]
    z = np.asarray(
        encoder.model.encode(strings, normalize=True, max_length=None), dtype=float
    )
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    v = np.full((*valid.shape, z.shape[-1]), np.nan)
    v[valid] = z / np.where(norms > 0, norms, np.nan)
    return v


def cosines(a, b):
    return np.clip((a * b).sum(axis=-1), -1.0, 1.0)


def direct(g, h):
    """Pair each continuation with its own document. Use all other documents as a check."""
    if g.shape != h.shape or g.ndim != 3 or g.shape[1] != 4 or len(h) < 2:
        raise ValueError("Expected matched four-sentence passages")
    if not np.isfinite(h).all() or not np.allclose(g[:, 0], h[:, 0]):
        raise ValueError("Invalid reference or mismatched prompts")
    real, generated = h[:, 1:], g[:, 1:]
    others = (real.sum(axis=0, keepdims=True) - real) / (len(real) - 1)
    return {
        "cosine": cosines(generated, real),
        "other": cosines(generated, others),
        "prompt": cosines(generated, g[:, :1]),
        "human_prompt": cosines(real, h[:, :1]),
    }


def numeric(a):
    return np.where(np.isfinite(a), a.astype(object), None).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, default=Path("distribution-input.npz"))
    parser.add_argument("--local", type=Path, default=Path("generated-private"))
    parser.add_argument("--adjacent", type=Path, default=ROOT / "distributions.json")
    parser.add_argument("--out", type=Path, default=Path("alignment.json"))
    args = parser.parse_args()
    base = json.loads(args.adjacent.read_text())
    panel = verify(args.prompts)
    if panel != base["human"]["panel_sha256"]:
        raise ValueError("Wrong validation panel")
    encoder = CorpusEncoder()
    with np.load(args.prompts, allow_pickle=False) as a:
        digest = prompt_hash(a["prompts"], a["prompt_lengths"])
        prompts = [
            encoder.decode(p[1:n])
            for p, n in zip(a["prompts"], a["prompt_lengths"], strict=True)
        ]
        human = [
            [s] + [encoder.decode(x[:m]) for x, m in zip(xx, mm, strict=True)]
            for s, xx, mm in zip(
                prompts, a["natural"], a["natural_lengths"], strict=True
            )
        ]
    h = vectors(human, encoder)
    np.testing.assert_allclose(
        cosines(h[:, :-1], h[:, 1:]),
        np.asarray(base["human"]["cosine"], float),
        atol=1e-6,
    )
    checkpoints = json.loads((ROOT / "checkpoints.json").read_text())
    splitter = segmenter()
    records = {}
    for name in NAMES:
        info = checkpoints[name]
        if info["model"] != REPOS[name] or info["revision"] != base[name]["revision"]:
            raise ValueError(f"Unexpected checkpoint for {name}")
        ids = read_generated(
            args.local / (name + ".npz"), name, info["revision"], digest, len(prompts)
        )
        if (
            hashlib.sha256(ids.astype("<u2").tobytes()).hexdigest()
            != base[name]["samples_sha256"]
        ):
            raise ValueError("Sampled tokens differ")
        rows = [
            [p] + sentences(encoder.decode(row), splitter)
            for p, row in zip(prompts, ids, strict=True)
        ]
        g = vectors(rows, encoder)
        np.testing.assert_allclose(
            cosines(g[:, :-1], g[:, 1:]),
            np.asarray(base[name]["cosine"], float),
            atol=1e-6,
            equal_nan=True,
        )
        measured = direct(g, h)
        a = measured["cosine"]
        good = np.isfinite(a).all(axis=1)
        print(
            name,
            good.sum(),
            np.round(a[good].mean(0), 5),
            np.round(a[good, 2].mean() - a[good, 0].mean(), 5),
            flush=True,
        )
        records[name] = {k: numeric(v) for k, v in measured.items()}
    args.out.write_text(
        json.dumps(records, allow_nan=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    main()
