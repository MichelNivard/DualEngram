"""One shared quantizer, independent shards and an exact-count reduction on CPU."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from huggingface_hub import HfApi

from aggregate import Accumulator, Codebook
from corpus import REVISION, POTION_REV
from refstream import pairs, files

TOTAL = 1_000_000_000
SHARDS = 16
SIZE = TOTAL // SHARDS
CODE = "code.safetensors"


def retry(fn, *args, **kwargs):
    for i in range(4):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            if i == 3:
                raise
            print(f"Retrying {fn.__name__} after {type(e).__name__}", flush=True)
            time.sleep(4 * 2**i)


def fit():
    x = np.concatenate(
        [k for k, _ in pairs(bootstrap=True, target_pairs=400_000, workers=2)]
    )
    assert len(x) == 400_000
    code = Codebook.fit(x)
    code.save(CODE)
    print("Codebook", code.fingerprint)
    return code


def metadata(code):
    return dict(
        fingerprint=code.fingerprint,
        revision=REVISION,
        potion=POTION_REV,
        split_seed=91,
        sample="350BT",
        shards=SHARDS,
        target=TOTAL,
    )


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_result(api, bucket, path, filename, info, stats):
    stats = {**info, **stats, "sha256": sha(path)}
    print(json.dumps(stats))
    retry(api.batch_bucket_files, bucket, add=[(path, filename + ".safetensors")])
    tag = "summary" if filename == "merged" else filename
    retry(
        api.batch_bucket_files,
        bucket,
        add=[(json.dumps(stats).encode(), tag + ".json")],
    )
    print("Uploaded", filename)


def shard(api, bucket, code, index):
    if not 0 <= index < SHARDS:
        raise ValueError(index)
    start = time.monotonic()
    info = dict(
        metadata(code),
        shard=index,
        sample_seed=1000 + index,
        assigned=files(shard=index, shard_count=SHARDS),
    )
    print("Processing shard", index, "of", SHARDS, code.fingerprint)
    acc = Accumulator(code, samples=True, seed=1000 + index)
    n = 0
    milestone = 100_000
    for q, v in pairs(shard=index, shard_count=SHARDS, target_pairs=SIZE, workers=2):
        n += acc.add(q, v)
        if n >= milestone:
            elapsed = time.monotonic() - start
            print(
                f"{index=} pairs={n:,}/{SIZE:,} elapsed={elapsed:.1f}s rate={n / elapsed:,.0f}/s"
            )
            milestone = (n // 2_000_000 + 1) * 2_000_000
    stats = acc.stats()
    if stats["pairs"] != SIZE or n != SIZE:
        raise RuntimeError(f"Underfilled shard {index}, count {n}")
    path = Path("partial.safetensors")
    print("Saving", stats)
    acc.save(path)
    write_result(api, bucket, path, f"shard-{index:02d}", info, stats)


def merge(api, bucket, code):
    acc = Accumulator(code, samples=True)
    seen = set()
    hashes = []
    for i in range(SHARDS):
        prefix = f"shard-{i:02d}"
        retry(
            api.download_bucket_files,
            bucket,
            [(prefix + ".json", "part.json")],
            raise_on_missing_files=True,
        )
        info = json.loads(Path("part.json").read_text())
        expected = dict(
            metadata(code),
            shard=i,
            pairs=SIZE,
            sample_seed=1000 + i,
            assigned=list(files(shard=i, shard_count=SHARDS)),
        )
        if any(info[k] != v for k, v in expected.items()) or seen.intersection(
            info["assigned"]
        ):
            raise ValueError("Invalid source or overlapping files")
        seen.update(info["assigned"])
        path = Path("part.safetensors")
        retry(
            api.download_bucket_files,
            bucket,
            [(prefix + ".safetensors", path)],
            raise_on_missing_files=True,
        )
        if sha(path) != info["sha256"] or acc.merge(path) != SIZE:
            raise ValueError("Incorrect digest or number of pairs")
        hashes.append(info["sha256"])
        path.unlink()
        print("Merged", prefix, acc.stats())
    stats = acc.stats()
    if stats["pairs"] != TOTAL:
        raise ValueError(stats)
    stats["support_percentiles"] = dict(
        zip(
            ("p05", "p25", "p50", "p75", "p95", "p99"),
            np.percentile(acc.counts[acc.counts > 0], [5, 25, 50, 75, 95, 99]).tolist(),
        )
    )
    ranked = np.sort(acc.counts)[::-1]
    stats["largest_cell_shares"] = {
        str(k): float(ranked[:k].sum() / TOTAL) for k in (1, 10, 100, 1000, 25000)
    }
    stats["singletons"] = int((ranked == 1).sum())
    # For two distinct examples in the same cell, the mean pairwise cosine
    # equals (||sum(x)||^2-n)/(n*(n-1)). Average over non-singleton cells.
    # Partial FP16 storage makes these estimates approximate.
    for label, sums in (("address", acc.key_sums), ("successor", acc.value_sums)):
        n = acc.counts.astype(np.float64)
        good = n > 1
        square = np.einsum("ij,ij->i", sums, sums, dtype=np.float64)
        if good.any():
            cosine = ((square - n)[good] / n[good]) / (n[good] - 1)
            stats[label + "_within_cell_cosine"] = float(cosine.mean())
        stats[label + "_global_mean_norm"] = float(
            np.linalg.norm(sums.sum(axis=0, dtype=np.float64)) / TOTAL
        )
    path = Path("merged.safetensors")
    acc.save(path)
    write_result(
        api, bucket, path, "merged", dict(metadata(code), shard_digests=hashes), stats
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "shard", "merge"))
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    api = HfApi()
    if args.stage == "fit":
        fit()
        retry(api.batch_bucket_files, args.bucket, add=[(CODE, CODE)])
        return
    retry(
        api.download_bucket_files,
        args.bucket,
        [(CODE, CODE)],
        raise_on_missing_files=True,
    )
    code = Codebook.load(CODE)
    if args.stage == "shard":
        shard(api, args.bucket, code, args.index)
    else:
        merge(api, args.bucket, code)


if __name__ == "__main__":
    main()
