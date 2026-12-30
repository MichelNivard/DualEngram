"""Stream fixed-size, document-local sentence pairs for reference bank fitting.

The reference-only path skips GPT-2 BPE. A run of .?! closes one sentence.
No text after the final punctuation is used. corpus.py still controls the
causal token alignment for model training and generation. Only the 30%
memory partition of the pinned FineWeb-Edu sample is eligible here.

The first file is reserved for bootstrap. Remaining parquet files belong to
exactly one worker shard. All jobs must agree on sample, seed and shard_count.
The 100BT and 350BT samples can overlap. Do not mix them in one bank.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import lru_cache, partial
import hashlib
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
import warnings

import numpy as np

from corpus import EMBED_DIM, REPO, REVISION, _load_potion, _ordered_map, document_split


COUNTS = {"100BT": 140, "350BT": 472}
# The second branch consumes any unfinished tail in one pass, including
# punctuation-free pages. Do not repeatedly search long unmatched suffixes.
SENTENCE = re.compile(r"[^.!?]*[.!?]+|[^.!?]+\Z")


@lru_cache(maxsize=2)
def inventory(sample="350BT"):
    """Read the actual pinned inventory, including irregular final file numbers."""
    from huggingface_hub import HfApi
    if sample not in COUNTS:
        raise ValueError(f"Unknown sample {sample!r}")
    info = HfApi().dataset_info(REPO, revision=REVISION, expand=["sha", "siblings"])
    prefix = f"sample/{sample}/"
    names = tuple(sorted(x.rfilename for x in info.siblings
                         if x.rfilename.startswith(prefix) and x.rfilename.endswith(".parquet")))
    if info.sha != REVISION or len(names) != COUNTS[sample] or len(set(names)) != len(names):
        raise RuntimeError(f"Unexpected {sample} inventory at {info.sha}: {len(names)} files")
    return names


def files(sample="350BT", shard=0, shard_count=1, bootstrap=False):
    if not 0 <= shard < shard_count:
        raise ValueError("Invalid reference shard")
    names = inventory(sample)
    if bootstrap:
        if shard or shard_count != 1:
            raise ValueError("Bootstrap uses one job only")
        return names[:1]
    # Spread the first files processed over the full inventory. The sort key is
    # stable across processes and independent of PYTHONHASHSEED.
    order = sorted(names[1:], key=lambda s: hashlib.blake2b(s.encode(), digest_size=8).digest())
    return tuple(order[shard::shard_count])


def _fetch(name, folder):
    """Use a private per-file destination to avoid an ever-growing Hub cache."""
    from huggingface_hub import hf_hub_download
    for attempt in range(4):
        try:
            return hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION,
                                   cache_dir=folder / ".hub", local_dir=folder)
        except Exception as exc:
            if attempt == 3:
                raise
            warnings.warn(f"Retrying {name} after {type(exc).__name__}")
            time.sleep(2 ** (attempt + 1))


def _downloaded(names, work_dir):
    """Keep the current file plus one lookahead. Remove only our own scratch."""
    root = Path.cwd() if work_dir is None else Path(work_dir)
    root.mkdir(exist_ok=True, parents=True)
    os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")
    with tempfile.TemporaryDirectory(prefix="fineweb-ref-", dir=root) as tmp:
        with ThreadPoolExecutor(max_workers=1) as downloader:
            pending = None
            for i, name in enumerate(names):
                slot = Path(tmp) / str(i)
                path = _fetch(name, slot) if pending is None else pending.result()
                if i + 1 < len(names):
                    pending = downloader.submit(_fetch, names[i + 1], Path(tmp) / str(i + 1))
                yield path
                shutil.rmtree(slot)


def _groups(path, seed, batch_size):
    """Emit complete adjacent pairs without duplicating text within a group.

    'last' holds the final sentence index in each document (or slice). A
    document spanning two batches repeats only its boundary sentence so no
    transitions are lost and no artificial transitions are introduced.
    """
    import pyarrow.parquet as pq
    sentences, last = [], []
    free = batch_size
    with pq.ParquetFile(path) as src:
        for record in src.iter_batches(batch_size=1024, columns=["text"], use_threads=False):
            for text in record.column(0).to_pylist():
                if not text or document_split(text, seed)[0] != "memory":
                    continue
                parts = SENTENCE.findall(text)
                if parts and parts[-1][-1] not in ".!?":
                    parts.pop()
                offset = 0
                while offset + 1 < len(parts):
                    take = min(free, len(parts) - offset - 1)
                    sentences.extend(parts[offset:offset + take + 1])
                    last.append(len(sentences) - 1)
                    offset += take
                    free -= take
                    if not free:
                        yield sentences, last
                        sentences, last, free = [], [], batch_size
    if last:
        yield sentences, last


def _encode(model, group):
    sentences, last = group
    vectors = np.ascontiguousarray(
        model.encode(sentences, normalize=True, max_length=None), dtype=np.float32)
    if vectors.shape != (len(sentences), EMBED_DIM):
        raise ValueError(f"Expected {EMBED_DIM} dimensions, got {vectors.shape}")
    norm2 = np.einsum("ij,ij->i", vectors, vectors)
    valid = np.isfinite(norm2) & (norm2 > 0)
    # Form adjacent pairs *before* excluding zero vectors, so a dropped
    # sentence never connects an unrelated predecessor and successor.
    ok = valid[:-1] & valid[1:]
    ok[last[:-1]] = False
    idx = np.flatnonzero(ok)
    return vectors[idx], vectors[idx + 1]


def pairs(*, target_pairs=1_000_000_000, shard=0, shard_count=1, seed=91, sample="350BT",
          bootstrap=False, workers=4, batch_size=32768, work_dir=None, potion_dir=None,
          paths=None, model=None):
    """Yield (keys, values) normalized float32 NumPy [N,256], N <= batch_size.

    target_pairs is per job. Set None for one full pass. A positive target
    raises on early exhaustion rather than silently underfilling the bank.
    paths overrides the Hub with a caller-provided, already partitioned list of
    local parquet files, which are never deleted or changed.
    """
    if not (batch_size > 0 and workers >= 0 and 0 <= seed < 2**64 and 0 <= shard < shard_count):
        raise ValueError("Invalid reference stream configuration")
    if target_pairs is not None and target_pairs < 1:
        raise ValueError("target_pairs must be positive or None")
    os.environ.setdefault("RAYON_NUM_THREADS", str(min(8, os.cpu_count() or 1)))
    model = _load_potion(potion_dir) if model is None else model
    encode = partial(_encode, model)
    if paths is None:
        source = _downloaded(files(sample, shard, shard_count, bootstrap), work_dir)
    else:
        source = (p for p in paths)
    accepted = 0
    with closing(source):
        for path in source:
            groups = _groups(path, seed, batch_size)
            with closing(_ordered_map(encode, groups, workers)) as stream:
                for q, v in stream:
                    if not len(q):
                        continue
                    take = len(q) if target_pairs is None else min(len(q), target_pairs - accepted)
                    accepted += take
                    yield q[:take], v[:take]
                    if accepted == target_pairs:
                        return
    if target_pairs is not None and accepted < target_pairs:
        raise RuntimeError(f"Reference shard {shard} exhausted at {accepted:,}/{target_pairs:,} pairs")
