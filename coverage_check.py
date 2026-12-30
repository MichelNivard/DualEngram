"""Measure training-prefix retrieval coverage. Save aggregate statistics only.

python coverage_check.py --bank mean.pt --queries 100000 --output coverage.json
Run beside probe.py. No LM is loaded.
"""

import argparse
import json
import math
import os
import time
from contextlib import closing
from pathlib import Path

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ.setdefault("RAYON_NUM_THREADS", "2")

import corpus
import numpy as np
import torch
from probe import mapped_bank, resolve
from torch.nn import functional as F


def events(part, width=16384):
    """Match train.Packed.chunks. Count each new event once and count its token uses."""
    used = ((len(part.tokens) - 1) // width) * width
    positions = np.flatnonzero(part.boundaries[:used])
    embeddings = part.embeddings[: len(positions)]
    if not np.isfinite(embeddings).all():
        raise ValueError("Nonfinite sentence embedding")
    valid = np.einsum("ij,ij->i", embeddings, embeddings) > 0
    durations = np.bincount(part.sentence_ids[:used] + 1, minlength=len(positions) + 1)[
        1:
    ]
    if len(positions) != len(durations) or not np.all(durations > 0):
        raise ValueError("Inconsistent sentence alignment")
    return torch.from_numpy(embeddings[valid]), positions[valid], durations[valid], used


def concentration(visits, weights, exposure, fraction):
    """Fractional tie allocation avoids an arbitrary ordering of equal-visit rows."""
    n = math.ceil(len(visits) * fraction)
    threshold = np.partition(visits, -n)[-n]
    above, ties = visits > threshold, visits == threshold
    portion = (n - above.sum()) / ties.sum()

    def share(x):
        return float((x[above].sum() + portion * x[ties].sum()) / x.sum())

    return {
        "rows": n,
        "cutoff_visits": int(threshold),
        "visit_share": share(visits),
        "weight_share": share(weights),
        "token_weight_share": share(exposure),
        "weight_share_if_ranked_by_weight": float(
            np.partition(weights, -n)[-n:].sum() / weights.sum()
        ),
    }


def effective(x):
    return float(x.sum(dtype=np.float64) ** 2 / np.square(x, dtype=np.float64).sum())


def summarize(ids, weights, lengths, token_count, nrows, horizon):
    n, k = ids.shape
    picked = ids.ravel()
    visits = np.bincount(picked, minlength=nrows)
    mass = np.bincount(picked, weights=weights.ravel(), minlength=nrows)
    exposure = np.bincount(
        picked, weights=(weights * lengths[:, None]).ravel(), minlength=nrows
    )
    np.testing.assert_allclose(mass.sum(), n, rtol=1e-5)
    np.testing.assert_allclose(exposure.sum(), lengths.sum(), rtol=1e-5)
    unique = int(np.count_nonzero(visits))
    single = visits == 1
    half = n // 2
    seen = np.zeros(nrows, dtype=bool)
    seen[ids[:half]] = True
    second_seen = seen[ids[half:]]
    q = horizon * n / token_count
    return {
        "queries": n,
        "input_tokens": token_count,
        "rows": nrows,
        "visits": int(visits.sum()),
        "unique": unique,
        "unique_share": unique / nrows,
        "unseen": nrows - unique,
        "singleton": int(single.sum()),
        "singleton_share_of_seen": float(single.sum() / unique),
        "singleton_share_of_mass": float(mass[single].sum() / mass.sum()),
        "twice_or_more": int((visits >= 2).sum()),
        "at_least_10": int((visits >= 10).sum()),
        "at_least_100": int((visits >= 100).sum()),
        "max_visits": int(visits.max()),
        "max_mass": float(mass.max()),
        "unique_top1": len(np.unique(ids[:, 0])),
        "top1_mean_weight": float(weights[:, 0].mean()),
        "mean_effective_neighbors": float(
            np.mean(1.0 / np.square(weights).sum(axis=1))
        ),
        "effective_rows_visits": effective(visits),
        "effective_rows_weights": effective(mass),
        "effective_rows_token_weights": effective(exposure),
        "token_positions_with_read": int(lengths.sum()),
        "token_share_with_read": float(lengths.sum() / token_count),
        "avg_tokens_per_read": float(lengths.mean()),
        "first_half_distinct": int(seen.sum()),
        "second_half_visits_seen_in_first": float(second_seen.mean()),
        "second_half_mass_seen_in_first": float(
            weights[half:][second_seen].sum() / (n - half)
        ),
        "expected_distinct_if_uniform": nrows
        * (-math.expm1(n * math.log1p(-k / nrows))),
        "top_by_visits": {
            name: concentration(visits, mass, exposure, p)
            for name, p in [("0.1%", 0.001), ("1%", 0.01), ("5%", 0.05), ("10%", 0.1)]
        },
        "projection": {
            "tokens": horizon,
            "reads": round(q),
            "visits": round(k * q),
            "average_visits_per_row": k * q / nrows,
            "average_mass_per_row": q / nrows,
        },
    }


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    path, source = resolve(args.bank, args.revision)
    bank = mapped_bank(path)
    if len(bank) <= 8:
        raise ValueError("Expected more than eight indexed rows")
    centers = bank.centers.float().T
    ids = np.empty((args.queries, 8), np.int32)
    weights = np.empty((args.queries, 8), np.float32)
    lengths = np.empty(args.queries, np.int32)
    start = time.monotonic()
    n = token_count = 0

    def write():
        out = summarize(
            ids[:n], weights[:n], lengths[:n], token_count, len(bank), args.horizon
        )
        out["settings"] = {
            "dataset": corpus.REPO,
            "revision": corpus.REVISION,
            "sample": "10BT",
            "split": "train",
            "seed": 91,
            "encoder": corpus.POTION,
            "encoder_revision": corpus.POTION_REV,
            "target_tokens": 524288,
            "token_width": 16384,
            "bank": source.get("repo", "local"),
            "bank_revision": source.get("revision"),
            "support": int(bank.counts.sum()),
            "pages": 8,
            "neighbors": 8,
            "temperature": 0.07,
            "backend": "CPU fp32 scoring",
            "sampling": "first nonzero complete sentence events at input positions used by training",
            "ties": "fractional across cutoff rows",
            "weighting": "per sentence event unless token-weighted",
        }
        args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
        print(
            f"{n} events, {out['unique']} distinct rows, {time.monotonic() - start:.1f}s",
            flush=True,
        )

    source_iter = corpus.batches(
        "train",
        seed=91,
        target_tokens=524288,
        workers=0,
        prefetch=False,
        streaming=True,
        potion_dir=args.potion_dir,
    )
    with closing(source_iter):
        for part in source_iter:
            queries, positions, durations, used = events(part)
            offset = 0
            while offset < len(queries):
                checkpoint = 50000 if n < 50000 < args.queries else args.queries
                size = min(args.batch, len(queries) - offset, checkpoint - n)
                q = F.normalize(queries[offset : offset + size], dim=1)
                pages = (
                    (q @ centers)
                    .topk(min(len(bank.starts), 8), dim=1, sorted=False)
                    .indices
                )
                starts = bank.starts[pages]
                scores = bank._scores(q, starts, bank.lengths[pages])
                sims, where = scores.topk(8, dim=1)
                if not torch.isfinite(sims).all():
                    raise ValueError("Fewer than eight candidates")
                idx = starts.gather(1, where // bank.page_size) + where % bank.page_size
                w = (sims / 0.07).softmax(1)
                if n == 0:
                    read = (bank.values[idx].float() * w[:, :, None]).sum(
                        1
                    ) - bank.value_mean
                    torch.testing.assert_close(
                        read, bank.lookup(q), atol=1e-5, rtol=2e-5
                    )
                ids[n : n + size] = idx.numpy()
                weights[n : n + size] = w.numpy()
                lengths[n : n + size] = durations[offset : offset + size]
                offset += size
                n += size
                if n == checkpoint:
                    end = int(positions[offset]) if offset < len(queries) else used
                    token_count += end
                    write()
                    if n == args.queries:
                        return
                    token_count -= end
            token_count += used
            print(f"progress {n} reads at {time.monotonic() - start:.1f}s", flush=True)
    raise RuntimeError(f"Ran out of queries after {n} events")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", default="mean.pt")
    p.add_argument("--revision")
    p.add_argument("--queries", type=int, default=100000)
    p.add_argument("--horizon", type=int, default=3600000000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--potion-dir", type=Path)
    p.add_argument("--output", type=Path, default=Path("coverage.json"))
    a = p.parse_args()
    if a.queries < 2 or a.horizon < 1 or a.batch < 1:
        p.error("Need at least two queries and positive horizon and batch")
    run(a)
