"""Score matching sentence transitions without revealing any corpus or sample text."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from corpus import BOS, CorpusEncoder
from distribution_eval import SEED, STEPS, TEMPERATURE, TOP_K, prompt_hash
from distribution_prompts import TERMINAL, segmenter, verify
from eight import NAMES, REPOS

ROOT = Path(__file__).resolve().parent


def sentences(text, splitter):
    """Retain original positions, including failed spans. Never bridge a gap."""
    spans = []
    end = 0
    for span in splitter.segment(text):
        if span.start < end or text[end : span.start].strip():
            break
        raw = text[span.start : span.end]
        s = raw.strip()
        end = span.end
        eligible = (
            raw == span.sent and TERMINAL.search(s) and any(c.isalpha() for c in s)
        )
        spans.append(s if eligible else None)
        if len(spans) == 3:
            break
    return spans + [None] * (3 - len(spans))


def score(rows, encoder):
    """Order is prompt, second, third, fourth. A missing span affects both neighbors."""
    n = len(rows)
    text = [s for row in rows for s in row if s]
    vecs = iter(encoder.model.encode(text, normalize=True, max_length=None))
    cosine = [[None] * 3 for _ in range(n)]
    exact = [[None] * 3 for _ in range(n)]
    for i, row in enumerate(rows):
        if len(row) != 4 or not row[0]:
            raise ValueError("Expected one prompt and three subsequent positions")
        v = []
        for s in row:
            x = np.asarray(next(vecs), dtype=np.float64) if s else None
            mag = np.linalg.norm(x) if s else 0
            v.append(x / mag if np.isfinite(mag) and mag > 0 else None)
        for j in range(3):
            if v[j] is not None and v[j + 1] is not None:
                cosine[i][j] = float(np.clip(v[j] @ v[j + 1], -1, 1))
                exact[i][j] = int(
                    row[j].casefold().split() == row[j + 1].casefold().split()
                )
    return {"cosine": cosine, "exact_repeat": exact}


def read_generated(path, name, revision, digest, n):
    with np.load(path, allow_pickle=False) as data:
        for key, value in {
            "model": name,
            "revision": revision,
            "digest": digest,
            "seed": SEED,
            "temperature": TEMPERATURE,
            "top_k": TOP_K,
        }.items():
            if data[key].item() != value:
                raise ValueError(f"{name} mismatched {key}")
        ids = data["ids"]
    if ids.shape != (n, STEPS) or ids.dtype != np.uint16 or ids.max() > BOS:
        raise ValueError(f"Bad IDs for {name}")
    if np.any(np.maximum.accumulate(ids == BOS, axis=1) & (ids != BOS)):
        raise ValueError(f"Non-padding after stop for {name}")
    return ids


def summarize(name, record):
    a = np.asarray(record["cosine"], dtype=float)
    for j in range(3):
        col = a[:, j]
        vals = col[np.isfinite(col)]
        if len(vals):
            print(
                name,
                j + 1,
                len(vals),
                f"mean {vals.mean():.5f} sd {vals.std():.5f}",
                np.round(np.quantile(vals, [0.1, 0.5, 0.9]), 5),
                ">=0.95",
                int((vals >= 0.95).sum()),
                "exact",
                sum(r[j] or 0 for r in record["exact_repeat"]),
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, default=Path("distribution-input.npz"))
    parser.add_argument("--local", type=Path, default=Path("generated-private"))
    parser.add_argument("--out", type=Path, default=Path("distributions.json"))
    parser.add_argument("--human-only", action="store_true")
    args = parser.parse_args()
    panel = verify(args.prompts)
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
    records = {"human": score(human, encoder)}
    records["human"]["panel_sha256"] = panel
    summarize("human", records["human"])
    if args.human_only:
        return
    checkpoints = json.loads((ROOT / "checkpoints.json").read_text())
    splitter = segmenter()
    for name in NAMES:
        info = checkpoints[name]
        if info["model"] != REPOS[name]:
            raise ValueError(f"Unexpected checkpoint for {name}")
        path = args.local / (name + ".npz")
        ids = read_generated(path, name, info["revision"], digest, len(prompts))
        rows = [
            [p] + sentences(encoder.decode(row), splitter)
            for p, row in zip(prompts, ids, strict=True)
        ]
        records[name] = score(rows, encoder)
        records[name].update(
            revision=info["revision"],
            input_sha256=digest,
            samples_sha256=hashlib.sha256(ids.astype("<u2").tobytes()).hexdigest(),
            eot=int(np.any(ids == BOS, axis=1).sum()),
        )
        summarize(name, records[name])
    args.out.write_text(
        json.dumps(records, separators=(",", ":"), allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
