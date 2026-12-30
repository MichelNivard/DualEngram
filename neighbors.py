"""Audit the eight retrieved rows for each held-out sentence, one bank at a time."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from probe import SAMPLED, mapped_bank, held_out, resolve


def cosine(a, b):
    return F.cosine_similarity(a, b, dim=-1)


def within(x):
    """Mean over k*(k-1)/2 distinct pairs of nonzero rows."""
    n = x.size(1)
    x = F.normalize(x, dim=-1)
    return (x.sum(1).square().sum(1) - x.square().sum((1, 2))) / (n * (n - 1))


@torch.inference_mode()
def analyze(bank, queries, successors, batch=16, log=None):
    """Reproduce CPU search, retaining the rank order for additional metrics."""
    if queries.shape != successors.shape or len(bank) < 8:
        raise ValueError("Need aligned pairs and at least eight bank rows")
    p = min(8, len(bank.starts))
    centers = bank.centers.float().T
    sets = []
    rng = torch.Generator().manual_seed(1349 + bank.seed)
    perm = torch.randperm(len(bank), generator=rng)
    for i, (q, y) in enumerate(zip(queries.split(batch), successors.split(batch))):
        q = F.normalize(q, dim=1)
        pages = (q @ centers).topk(p, dim=1, sorted=False).indices
        starts = bank.starts[pages]
        scores = bank._scores(q, starts, bank.lengths[pages])
        sims, where = scores.topk(8, dim=1)
        if not torch.isfinite(sims).all():
            raise ValueError("Fewer than eight valid candidates")
        ids = starts.gather(1, where // bank.page_size) + where % bank.page_size
        keys = bank.keys[ids].float()
        values = bank.values[ids].float()
        w = (sims / 0.07).softmax(1)
        pred = (values * w[:, :, None]).sum(1)
        if not i:
            torch.testing.assert_close(
                pred - bank.value_mean, bank.lookup(q), atol=1e-5, rtol=2e-5
            )
        query_cos = cosine(keys, q[:, None])
        data = {
            "query_to_eight": query_cos.mean(1),
            "query_to_key_blend": cosine(q, (keys * w[:, :, None]).sum(1)),
            "pairwise_keys": within(keys),
            "pairwise_successors": within(values),
            "next_to_individual_successors": cosine(y[:, None], values).mean(1),
            "next_to_top_successor": cosine(y, values[:, 0]),
            "next_to_unweighted_successors": cosine(y, values.mean(1)),
            "next_to_weighted_successors": cosine(y, pred),
            "next_to_weighted_shuffled": cosine(
                y, (bank.values[perm[ids]].float() * w[:, :, None]).sum(1)
            ),
            "next_to_bank_mean": cosine(y, bank.value_mean[None]),
            "next_to_repeated_address": cosine(y, q),
            "next_to_weighted_successors_centered": cosine(
                y - bank.value_mean, pred - bank.value_mean
            ),
            "weight_effective_count": 1 / w.square().sum(1),
        }
        data.update({f"query_to_rank_{r + 1}": query_cos[:, r] for r in range(8)})
        sets.append(data)
        if log is not None and (i + 1) * batch in (1024, 4096, 10000):
            log(summarize(sets))
    return summarize(sets)


def summarize(sets):
    metrics = {k: torch.cat([s[k] for s in sets]).double().numpy() for k in sets[0]}
    subset = metrics["query_to_rank_1"] < 0.999
    detail = {}
    for key, x in metrics.items():
        detail[key] = dict(
            mean=float(x.mean()),
            p10_p50_p90=np.percentile(x, [10, 50, 90]).tolist(),
            excluding_near_exact=float(x[subset].mean()) if subset.any() else None,
        )
    return dict(pairs=len(subset), near_exact=int((~subset).sum()), metrics=detail)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=SAMPLED)
    p.add_argument("--revision")
    p.add_argument("--pairs", type=int, default=20000)
    p.add_argument("--out", type=Path, default=Path("neighbors.json"))
    a = p.parse_args()
    torch.set_num_threads(5)
    path, source = resolve(a.model, a.revision)
    res = analyze(mapped_bank(path), *held_out(a.pairs))
    res["bank"] = source
    a.out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v["mean"] for k, v in res["metrics"].items()}, indent=2))
