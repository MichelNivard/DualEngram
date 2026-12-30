"""Reproduce the fixed, local-only FineWeb-Edu topic-continuation panel.

Run python topic_prompts.py --out topic-input.npz from the checkout. The
archive contains reversible token IDs, so keep it private. Only aggregate
counts and hashes are printed. --verify checks an existing archive offline.

Take 48 seeded random row groups from the final sample-10BT file, which is
beyond the evaluation prefix at the start of the first file. Keep complete
documents in the training code's 1% test split. Remove exact duplicates,
literal EOT markers and documents shorter than 383 ordinary GPT-2 tokens.
Shuffle eligible documents once and take 48, with no topic or model-score
selection. At the pinned revision this yielded 456 held-out documents and
328 eligible documents. Each prompt begins with BOS and the first 127 tokens. Its clean
reference is the next 256 tokens of that same document, without editing.

This tests document openings in one English educational-web shard.
It is a small panel, with no matching on subject or near-duplicate filtering.
The fixed token boundary can bisect a sentence or a multibyte character.
"""

import argparse
import hashlib
import io
import json
import random
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# isort: split
from corpus import BOS, FILES, REPO, REVISION, document_split

SOURCE = FILES[13]
FILE_BYTES = 540632672
GROUPS = 183
SPLIT_SEED = 91
GROUP_SEED = 271828
PANEL_SEED = 314159
N = 48
PROMPT = 128
REFERENCE = 256
NEEDED = PROMPT + REFERENCE - 1
EXPECTED = "592a569565e46c953f2e2595b3674d88f9d1c2a49ea53265939bc9c2f135cb1a"


class Ranges:
    """Anonymous, bounded public byte ranges only. Never fetch the full shard."""

    def __init__(self):
        self.budget = 450_000_000
        self.requested = 0
        self.lock = threading.Lock()
        self.url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{SOURCE}"

    def read(self, start, n):
        if not (0 < n <= 8_000_000 and 0 <= start <= FILE_BYTES - n):
            raise ValueError("Invalid byte range")
        last = start + n - 1
        req = Request(
            self.url,
            headers={"Range": f"bytes={start}-{last}", "Accept-Encoding": "identity"},
        )
        for attempt in range(3):
            with self.lock:
                if n + self.requested > self.budget:
                    raise RuntimeError("Panel download budget exhausted")
                self.requested += n
            try:
                with urlopen(req, timeout=60) as response:
                    if (
                        response.status != 206
                        or response.headers.get("Content-Range")
                        != f"bytes {start}-{last}/{FILE_BYTES}"
                    ):
                        raise ValueError("Expected HTTP 206 with the pinned shard size")
                    data = response.read(n)
                    if len(data) != n:
                        raise OSError("Truncated byte range")
                    return data
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)


class Shard(io.RawIOBase):
    """Seekable view of one immutable parquet shard. Each worker has its own cursor."""

    def __init__(self, ranges):
        self.ranges = ranges
        self.pos = 0

    def tell(self):
        return self.pos

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, FILE_BYTES)[whence] + offset
        return self.pos

    def read(self, n=-1):
        if n == 0:
            return b""
        data = self.ranges.read(self.pos, n)
        self.pos += len(data)
        return data


def group_ids():
    return random.Random(GROUP_SEED).sample(range(GROUPS), 48)


def heldout_documents(ranges, workers=6):
    footer = ranges.read(FILE_BYTES - 1500000, 1500000)
    size = struct.unpack("<I", footer[-8:-4])[0]
    if footer[-4:] != b"PAR1" or size + 8 > len(footer):
        raise ValueError("Unexpected parquet footer")
    meta = pq.read_metadata(pa.BufferReader(b"PAR1" + footer[-size - 8 :]))
    if meta.num_row_groups != GROUPS or meta.num_rows != 182101:
        raise ValueError("Unexpected FineWeb-Edu shard metadata")

    def read_group(index):
        with pq.ParquetFile(Shard(ranges), metadata=meta, pre_buffer=False) as reader:
            records = reader.read_row_group(index, columns=["text"], use_threads=False)
            return [
                s
                for s in records.column(0).to_pylist()
                if s and s.strip() and document_split(s, SPLIT_SEED)[0] == "test"
            ]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        # map preserves the predeclared draw order even when downloads finish out of order.
        for docs in pool.map(read_group, group_ids()):
            yield from docs


def select(docs, codec):
    unique = set()
    eligible = []
    tested = 0
    for doc in docs:
        tested += 1
        fingerprint = hashlib.sha256(doc.encode("utf-8")).digest()
        if fingerprint in unique or "<|endoftext|>" in doc:
            continue
        unique.add(fingerprint)
        tokens = codec.encode_to_numpy(doc, disallowed_special=())
        if len(tokens) >= NEEDED and not np.any(tokens[:NEEDED] == BOS):
            eligible.append(tokens[:NEEDED].copy())
    if len(eligible) < N:
        raise ValueError("Too few eligible documents for the predeclared panel")
    random.Random(PANEL_SEED).shuffle(eligible)
    seq = np.asarray(eligible[:N], dtype="<i8")
    prompts = np.full((N, PROMPT), BOS, dtype="<i8")
    prompts[:, 1:] = seq[:, : PROMPT - 1]
    reference = np.ascontiguousarray(seq[:, PROMPT - 1 :])
    return (
        prompts,
        reference,
        {"heldout_documents": tested, "eligible_documents": len(eligible)},
    )


def digest(prompts, reference):
    """Hash C-order little-endian int64 bytes, prompts first, independent of ZIP version."""
    h = hashlib.sha256()
    for a, width in ((prompts, PROMPT), (reference, REFERENCE)):
        if a.shape != (N, width) or a.dtype != np.dtype("<i8"):
            raise ValueError("Unexpected topic array shape or dtype")
        if a.min() < 0 or a.max() > BOS:
            raise ValueError("Invalid GPT-2 token")
        h.update(a.tobytes(order="C"))
    if (
        not np.all(prompts[:, 0] == BOS)
        or np.any(prompts[:, 1:] == BOS)
        or np.any(reference == BOS)
    ):
        raise ValueError("Missing or unexpected EOT token")
    return h.hexdigest()


def verify(path):
    with np.load(path, allow_pickle=False) as z:
        if sorted(z.files) != ["prompts", "reference"]:
            raise ValueError("Invalid topic panel archive")
        fingerprint = digest(z["prompts"], z["reference"])
    if fingerprint != EXPECTED:
        raise ValueError("Prompt set digest mismatch")
    return fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("topic-input.npz"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.out.suffix != ".npz" or not 1 <= args.workers <= 8:
        parser.error("Use an .npz path and 1 to 8 workers")
    stats = {}
    if not args.verify:
        import tiktoken

        ranges = Ranges()
        docs = heldout_documents(ranges, args.workers)
        prompts, reference, stats = select(docs, tiktoken.get_encoding("gpt2"))
        stats["requested_bytes"] = ranges.requested
        if digest(prompts, reference) != EXPECTED:
            raise ValueError("Regenerated panel differs from the original")
        with args.out.open("wb") as handle:
            args.out.chmod(0o600)
            np.savez(handle, prompts=prompts, reference=reference)
    stats.update(
        panel_sha256=verify(args.out),
        archive_sha256=hashlib.sha256(args.out.read_bytes()).hexdigest(),
        source=SOURCE,
        revision=REVISION,
        prompts=N,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
