"""Paired CPU ablation at step 3,850 on the two frozen sentence-only models.

Run python early_ablation.py mean or python early_ablation.py sampled.
Only aggregate results are written. The first run downloads about 3 GB per
model. Exact cosines and logits may differ slightly from GPU evaluation.
"""

import argparse
import json
import math
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import corpus
from generate import load_model

REV = {
    "mean": (
        "MichelNivard/DualEngram-100M-Sentence",
        "4c7d26eb98281f4f1ca24d774e246fc97f0e544e",
    ),
    "sampled": (
        "MichelNivard/DualEngram-100M-Sentence-Sampled",
        "4145d941d8e8c443a5111ce8c9c79267ef424720",
    ),
}
LENGTH, CONTEXT = 131072, 1024
MODES = ("next", "off", "shuffled")


def prefix():
    # The first block is longer than the shared validation prefix. This
    # smaller preprocessing target saves range requests on slower links.
    with closing(
        corpus.batches(
            split="test",
            seed=91,
            target_tokens=230000,
            prefetch=False,
            streaming=True,
            workers=0,
        )
    ) as source:
        part = next(source)
    if len(part.tokens) <= LENGTH or int(part.next_starts[:LENGTH].sum()) != 5986:
        raise ValueError("Unexpected validation prefix")
    ids = part.sentence_ids[:LENGTH].astype(np.int64)
    return {
        "ids": ids,
        "tokens": part.tokens[: LENGTH + 1].astype(np.int64),
        "vec": part.embeddings[: ids.max() + 1],
        "first": part.next_starts[:LENGTH],
        "doc": part.doc_starts[:LENGTH],
    }


def masks(data):
    ids, first, doc = data["ids"], data["first"], data["doc"]
    event = np.arange(len(ids))
    offset = event - np.maximum.accumulate(np.where(first | doc, event, -1))
    eot = data["tokens"][1:] == corpus.BOS
    active = (ids >= 0) & ~eot
    groups = {
        "first": first & active,
        "2-5": (offset > 0) & (offset < 5) & active,
        "6-16": (offset >= 5) & (offset < 16) & active,
        "17+": (offset >= 16) & active,
        "end_of_document": eot,
        "no_current_address": (ids < 0) & ~eot,
    }
    if not (np.sum(list(groups.values()), axis=0) == 1).all():
        raise ValueError("Position bins must partition the target tokens")
    return {"all": np.ones_like(first), **groups}


def summarize(kind, data, losses):
    if any(len(losses[m]) != len(data["ids"]) for m in MODES):
        raise ValueError("Missing or misaligned scores")
    stats = {}
    for key, mask in masks(data).items():
        if not mask.any():
            continue
        nll = {m: float(losses[m][mask].mean(dtype=np.float64)) for m in MODES}
        stats[key] = {
            "n": int(mask.sum()),
            "nll": nll,
            "ppl": {m: math.exp(v) for m, v in nll.items()},
            "ppl_change_pct": {
                m: 100 * math.expm1(v - nll["next"]) for m, v in nll.items()
            },
        }
    return {
        "model": REV[kind][0],
        "revision": REV[kind][1],
        "training_tokens": 504627200,
        "evaluation": "CPU FP32",
        "scores": stats,
    }


@torch.inference_mode()
def score(kind, data):
    repo, rev = REV[kind]
    model, bank = load_model(repo, revision=rev)
    ids, tok, vec = (torch.from_numpy(data[key]) for key in ("ids", "tokens", "vec"))
    features = {
        mode: None
        if mode == "off"
        else torch.cat([bank.lookup(z, mode=mode) for z in vec.split(16)])
        for mode in MODES
    }
    losses = {mode: [] for mode in MODES}
    for lo in range(0, LENGTH, CONTEXT):
        hi = lo + CONTEXT
        for mode in MODES:
            logits = model(tok[None, lo:hi], features[mode], ids[None, lo:hi])
            losses[mode].append(
                F.cross_entropy(
                    logits[0], tok[lo + 1 : hi + 1], reduction="none"
                ).numpy()
            )
            del logits
    return {m: np.concatenate(values) for m, values in losses.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank", choices=REV)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    data = prefix()
    out = summarize(args.bank, data, score(args.bank, data))
    path = args.output or Path(f"early-{args.bank}.json")
    path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(path)
