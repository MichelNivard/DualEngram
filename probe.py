"""CPU probe of sentence-to-successor retrieval, independent of the language models.

python probe.py --fixture
python probe.py --pairs 20000 --output probe.json
python probe.py --mean DIR_A/bank.pt --sampled DIR_B/bank.pt --pairs 2000

The default public repositories are pinned to resolved commits for this run.
Use --mean-revision and --sampled-revision to reproduce those snapshots.
The real probe streams the test split and fetches the two banks, never the LMs.
"""

import argparse
import gc
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import corpus
from bank import SentenceBank

LIMIT = 20_000
MEAN = "MichelNivard/DualEngram-100M-Sentence"
SAMPLED = MEAN + "-Sampled"


def resolve(source, revision=None):
    """Return one local file and its provenance. Never send an HF credential."""
    path = Path(source).expanduser()
    if path.is_dir():
        path = path / "bank.pt"
    if path.is_file():
        if revision is not None:
            raise ValueError("Local files have no Hub revision")
        return path, {"file": str(path)}
    if path.is_absolute() or path.suffix == ".pt" or str(source).startswith("."):
        raise FileNotFoundError(path)
    from huggingface_hub import HfApi, hf_hub_download

    sha = HfApi(token=False).model_info(str(source), revision=revision).sha
    if not sha:
        raise ValueError(f"No commit returned for {source}")
    file = hf_hub_download(str(source), "bank.pt", revision=sha, token=False)
    return Path(file), {"repo": str(source), "revision": sha}


def mapped_bank(path):
    state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    if state.get("format") != 1:
        raise ValueError("Expected a format-1 sentence bank")
    return SentenceBank(state["tensors"], state["page_size"], state["seed"])


def valid_pairs(parts, limit):
    """Keep ordered adjacent pairs, filtering only AFTER within-document pairing."""
    if not 1 <= limit <= LIMIT:
        raise ValueError(f"Expected 1 to {LIMIT} pairs")
    kept = 0
    queries, targets = [], []
    for part in parts:
        q, v = part.pairs()
        if not (np.isfinite(q).all() and np.isfinite(v).all()):
            raise ValueError("Nonfinite held-out sentence embedding")
        good = np.flatnonzero((np.linalg.norm(q, axis=1) > 0) & (np.linalg.norm(v, axis=1) > 0))
        take = good[: limit - kept]
        if len(take):
            queries.append(q[take])
            targets.append(v[take])
            kept += len(take)
        if kept == limit:
            break
    if not kept:
        raise ValueError("No complete nonzero held-out sentence pairs")
    return tuple(torch.from_numpy(np.concatenate(a)).float() for a in (queries, targets))


def held_out(limit, potion_dir=None, paths=None):
    """Same GPT-2 token alignment and split as the training evaluations."""
    parts = corpus.batches(
        split="test",
        seed=91,
        target_tokens=65536,
        workers=0,
        prefetch=False,
        potion_dir=potion_dir,
        paths=paths,
    )
    try:
        return valid_pairs(parts, limit)
    finally:
        parts.close()


def _cos(a, b):
    # A degenerate prediction (exactly zero) receives zero rather than being dropped.
    return F.cosine_similarity(a, b, dim=1).double()


@torch.inference_mode()
def score(bank, queries, targets, center=None, batch=16):
    """Use production lookup defaults and restore the subtracted successor mean.

    The same mean-bank successor centroid is subtracted from both predictions
    and targets for the secondary centered comparison. Raw cosine is primary.
    """
    if queries.shape != targets.shape or queries.ndim != 2 or queries.size(1) != bank.dim:
        raise ValueError("Mismatched query, target or bank dimensions")
    if center is None:
        center = bank.value_mean.clone()  # Avoid keeping the first mapping alive.
    raw = {
        "global_mean": _cos(bank.value_mean[None], targets),
        "repeat_address": _cos(queries, targets),
    }
    centered = {"repeat_address": _cos(queries - center, targets - center)}
    for label, mode in (("retrieved", "next"), ("shuffled", "shuffled")):
        values, residuals = [], []
        for q, y in zip(queries.split(batch), targets.split(batch)):
            # SentenceBank.lookup centers both modes before LM injection.
            predicted = bank.lookup(q, mode=mode) + bank.value_mean
            values.append(_cos(predicted, y))
            residuals.append(_cos(predicted - center, y - center))
        raw[label] = torch.cat(values)
        centered[label] = torch.cat(residuals)
    report = {
        "stats": bank.stats(),
        "raw_cosine": {k: v.mean().item() for k, v in raw.items()},
        "centered_cosine": {k: v.mean().item() for k, v in centered.items()},
        "raw_gain_over_global": (raw["retrieved"] - raw["global_mean"]).mean().item(),
        "raw_gain_over_shuffle": (raw["retrieved"] - raw["shuffled"]).mean().item(),
    }
    return report, raw["retrieved"], centered["retrieved"], center


def compare(paths, queries, targets):
    """Map one bank at a time, retaining only small per-pair scores."""
    if not 1 <= len(queries) <= LIMIT:
        raise ValueError("Invalid pair count")
    result = {"pairs": len(queries), "neighbors": 8, "probes": 8, "temperature": 0.07}
    digest = hashlib.sha256()
    for matrix in (queries, targets):
        digest.update(matrix.contiguous().numpy().astype("<f4", copy=False).tobytes())
    result["pairs_sha256"] = digest.hexdigest()
    center = None
    raw, centered = {}, {}
    for kind in ("mean", "sampled"):
        bank = mapped_bank(paths[kind])
        result[kind], raw[kind], centered[kind], center = score(bank, queries, targets, center)
        del bank
        gc.collect()
    for field in ("rows", "transitions", "dim"):
        if result["mean"]["stats"][field] != result["sampled"]["stats"][field]:
            raise ValueError(f"Bank {field} differ. Supply the matched banks.")
    diff = raw["mean"] - raw["sampled"]
    result["mean_minus_sampled"] = {
        "raw_cosine": diff.mean().item(),
        "centered_cosine": (centered["mean"] - centered["sampled"]).mean().item(),
        "fraction_strictly_positive": (diff > 0).double().mean().item(),
    }
    return result


def fixture(folder, limit):
    """Synthetic transitions with a known directional signal, entirely offline."""
    rng = torch.Generator().manual_seed(74)
    keys = torch.eye(32)
    next_vec = keys.roll(1, dims=1)
    values = F.normalize(next_vec[:, None] + torch.randn(32, 12, 32, generator=rng) * 0.18, dim=-1)
    paths = {}
    for name, value in (("mean", values.mean(1)), ("sampled", values[:, 0])):
        support = torch.full((32,), values.size(1), dtype=torch.int32)
        bank = SentenceBank.from_means(
            [(keys, value, support)], slots=32, device="cpu", page_size=8
        )
        paths[name] = Path(folder) / (name + ".pt")
        bank.save(paths[name])
    idx = torch.arange(min(limit, 256)) % len(keys)
    q = F.normalize(keys[idx] + 0.02 * torch.randn(len(idx), 32, generator=rng), dim=1)
    y = F.normalize(next_vec[idx] + 0.18 * torch.randn(len(idx), 32, generator=rng), dim=1)
    return compare(paths, q, y)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mean", help="Mean bank.pt, model directory, or public HF model ID")
    parser.add_argument("--sampled", help="Sampled bank.pt, model directory, or public HF model ID")
    parser.add_argument("--mean-revision")
    parser.add_argument("--sampled-revision")
    parser.add_argument(
        "--pairs", type=int, default=LIMIT, help="At most 20,000, fixture at most 256"
    )
    parser.add_argument(
        "--fixture", action="store_true", help="Run the small synthetic offline check"
    )
    parser.add_argument(
        "--parquet", type=Path, nargs="+", help="Local FineWeb parquet files in stream order"
    )
    parser.add_argument("--potion-dir", type=Path, help="Local frozen encoder directory")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, help="Also write a JSON report")
    args = parser.parse_args(argv)
    if not 1 <= args.pairs <= LIMIT or args.threads < 1:
        parser.error("Use --pairs 1..20000 and a positive thread count")
    if args.output and args.output.suffix.lower() != ".json":
        parser.error("--output must be a .json file")
    torch.set_num_threads(args.threads)
    if args.fixture:
        if any(
            (
                args.mean,
                args.sampled,
                args.mean_revision,
                args.sampled_revision,
                args.parquet,
                args.potion_dir,
            )
        ):
            parser.error("--fixture uses only its own synthetic inputs")
        with tempfile.TemporaryDirectory() as folder:
            report = fixture(folder, args.pairs)
        report["source"] = "synthetic fixture"
    else:
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        paths, snapshots = {}, {}
        for kind, source, rev in (
            ("mean", args.mean or MEAN, args.mean_revision),
            ("sampled", args.sampled or SAMPLED, args.sampled_revision),
        ):
            paths[kind], snapshots[kind] = resolve(source, rev)
        if paths["mean"].samefile(paths["sampled"]):
            parser.error("Supply two different memory files")
        q, y = held_out(args.pairs, args.potion_dir, args.parquet)
        gc.collect()
        report = compare(paths, q, y)
        report["banks"] = snapshots
        report["source"] = {
            "dataset": "local parquet" if args.parquet else corpus.REPO,
            "revision": None if args.parquet else corpus.REVISION,
            "encoder": "local" if args.potion_dir else corpus.POTION,
            "encoder_revision": None if args.potion_dir else corpus.POTION_REV,
            "split": "test",
            "split_seed": 91,
        }
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
