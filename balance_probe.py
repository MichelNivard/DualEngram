"""Descriptive replay of fixed reader queries, independent of LM scoring.

Only biases change. No language-model weights or validation predictions
are updated. Calibration uses short groups to test feedback quickly.
"""

import math

import numpy as np
import torch

from expert_memory import _Reader


def stats(ids):
    def diversity(x):
        counts = np.unique(x, return_counts=True)[1]
        p = counts / counts.sum()
        return len(p), math.exp(float(-(p * np.log(p)).sum()))

    unique, eff = diversity(ids)
    return {"distinct": unique, "effective": eff}


@torch.inference_mode()
def replay(
    reader, queries, original, train_end=65536, test_begin=66560, chunk=256, rate=0.02
):
    """Update a fresh reader on the first part, freeze, compare on the last part.

    The output of reader.project is recorded in the unchanged model before
    routing. Copy only its key tensor into a temporary reader. This preserves
    the later reader's inputs even if the earlier reader would have changed.
    """
    if (
        reader.balance_rate
        or not 0 < train_end <= test_begin < len(queries)
        or len(original) != len(queries)
        or chunk <= 0
        or train_end % chunk
        or not 0 < rate <= 1
    ):
        raise ValueError("Expected unbalanced reader and disjoint, aligned query sets")
    with torch.random.fork_rng(devices=[]):
        trial = _Reader(
            reader.project.in_features, reader.side, reader.dim, reader.topk, rate
        )
    trial.keys.copy_(reader.keys)
    trial.train()
    for q in queries[:train_end].split(chunk):
        trial.route(q)
        trial.update_balance()
    trial.eval()
    new = torch.cat(
        [trial.route(q)[0] for q in queries[test_begin:].split(1024)]
    ).numpy()
    old = np.asarray(original[test_begin:])
    if old.shape != new.shape:
        raise ValueError("Expected one top-k set per query")
    shared = (new[:, :, None] == old[:, None, :]).any(axis=2)
    result = {
        "rate": rate,
        "group_size": chunk,
        "updates": train_end // chunk,
        "calibration_positions": train_end,
        "test_start": test_begin,
        "test_positions": len(new),
        "retained": float(shared.mean()),
    }
    for group, ids in (("original", old), ("balanced", new)):
        result[group] = dict(
            stats(ids), row=stats(ids // reader.side), col=stats(ids % reader.side)
        )
    return result
