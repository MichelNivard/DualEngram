"""Build a held-out sample of 1,024 prompts with three natural successors.

Run python distribution_prompts.py or use --verify for an offline check.
Keep distribution-input.npz private. The rows contain reversible GPT-2 IDs.

Sample 41 random groups per file across FineWeb-Edu 10BT parquet files
001 through 005. Neither the file containing the initial validation prefix
nor the file used for the 48-prompt pilot is sampled. Only use the LM's 1%
test partition. For each document, locate the first consecutive four valid
pySBD 0.3.4 English sentence spans. A gap containing non-whitespace or an
invalid span breaks a run. Keep source text apart from outer whitespace.
Require a letter and terminal punctuation in each sentence. Then shuffle
with an independent fixed seed and drop duplicate prompts. Of 1,994 test
documents, 1,887 had a qualifying passage and 1,885 prompts were distinct.

The prompt includes BOS and contains 5 to 100 tokens. The next three
sentences have 1 to 200 tokens each, without BOS. Unused positions are
right-padded with 50256. Lengths exclude padding. There is no topic or
model-score selection. Automated boundaries can be wrong. Eligibility
favors punctuated prose and there is no near-duplicate screening.
"""

import argparse
import hashlib
import io
import json
import os
import random
import re
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# isort: split
from corpus import BOS, FILES, REPO, REVISION, document_split

SHARDS = {
    # shard number: (file bytes, number of 1,000-row groups)
    1: (2152222432, 729),
    2: (2151796315, 727),
    3: (2152437524, 734),
    4: (2152338550, 745),
    5: (2152189947, 738),
}
SEED = 926153
SPLIT_SEED = 91
GROUPS_PER_FILE = 41
N = 1024
PROMPT, REFERENCE = 100, 200
FIELDS = ("prompts", "prompt_lengths", "natural", "natural_lengths")
TERMINAL = re.compile(r"[.!?][\"'’”»\]})]*\Z")
EXPECTED = "6a72861ed40de1f51d0b843451809f517407c7241f8c2655875c44153858419a"


def group_ids():
    rng = random.Random(SEED)
    return [
        (i, g)
        for i, (_, n) in SHARDS.items()
        for g in rng.sample(range(n), GROUPS_PER_FILE)
    ]


class Ranges:
    """Bound retries and cumulative bytes. No Hub credentials or complete downloads."""

    def __init__(self):
        self.budget = 745_000_000
        self.requested = 0
        self.lock = threading.Lock()

    def read(self, shard, start, n):
        size = SHARDS[shard][0]
        if not (0 < n <= 8_000_000 and 0 <= start <= size - n):
            raise ValueError("Invalid byte range")
        last = start + n - 1
        url = (
            f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{FILES[shard]}"
        )
        req = Request(
            url,
            headers={"Range": f"bytes={start}-{last}", "Accept-Encoding": "identity"},
        )
        for attempt in range(4):
            with self.lock:
                if n + self.requested > self.budget:
                    raise RuntimeError("Panel download budget exhausted")
                self.requested += n
            try:
                with urlopen(req, timeout=60) as response:
                    if (
                        response.status != 206
                        or response.headers.get("Content-Range")
                        != f"bytes {start}-{last}/{size}"
                    ):
                        raise ValueError("Expected HTTP 206 with the pinned shard size")
                    data = response.read(n)
                    if len(data) != n:
                        raise OSError("Truncated byte range")
                    return data
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)


class Shard(io.RawIOBase):
    def __init__(self, ranges, shard):
        self.ranges = ranges
        self.shard = shard
        self.pos = 0

    def tell(self):
        return self.pos

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, SHARDS[self.shard][0])[whence] + offset
        return self.pos

    def read(self, n=-1):
        if not n:
            return b""
        data = self.ranges.read(self.shard, self.pos, n)
        self.pos += len(data)
        return data


def metadata(ranges, shard):
    size, groups = SHARDS[shard]
    footer = ranges.read(shard, size - 3800000, 3800000)
    length = struct.unpack("<I", footer[-8:-4])[0]
    if footer[-4:] != b"PAR1" or length + 8 > len(footer):
        raise ValueError("Unexpected parquet footer")
    meta = pq.read_metadata(pa.BufferReader(b"PAR1" + footer[-length - 8 :]))
    if meta.num_row_groups != groups or meta.num_rows != groups * 1000:
        raise ValueError("Unexpected source metadata")
    return meta


def download(ranges, workers):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        metas = dict(zip(SHARDS, pool.map(lambda i: metadata(ranges, i), SHARDS)))

        def read_group(key):
            shard, group = key
            with pq.ParquetFile(
                Shard(ranges, shard), metadata=metas[shard], pre_buffer=False
            ) as reader:
                records = reader.read_row_group(
                    group, columns=["text"], use_threads=False
                ).column(0)
                return [
                    s
                    for s in records.to_pylist()
                    if s and s.strip() and document_split(s, SPLIT_SEED)[0] == "test"
                ]

        # The map keeps seeded order irrespective of request scheduling.
        docs = []
        for i, group in enumerate(pool.map(read_group, group_ids()), 1):
            docs.extend(group)
            if i % GROUPS_PER_FILE == 0:
                print(
                    f"Read {i} row groups, requested {ranges.requested:,} bytes",
                    flush=True,
                )
        return docs


def segmenter():
    import pysbd

    if version("pysbd") != "0.3.4":
        raise RuntimeError("Reproduction needs pysbd==0.3.4")
    return pysbd.Segmenter(language="en", clean=False, char_span=True)


def first_passage(doc, splitter, codec):
    """First four qualifying adjacent spans, retaining all intervening boundaries."""
    run = []
    end = 0
    for span in splitter.segment(doc):
        if span.start < end or doc[end : span.start].strip():
            run.clear()
        source = doc[span.start : span.end]
        end = span.end
        text = source.strip()
        if (
            source != span.sent
            or not TERMINAL.search(text)
            or not any(c.isalpha() for c in text)
            or "<|endoftext|>" in text
        ):
            run.clear()
            continue
        tokens = codec.encode_to_numpy(text, disallowed_special=())
        if not 1 <= len(tokens) <= REFERENCE or np.any(tokens == BOS):
            run.clear()
            continue
        run.append(tokens)
        while run and not 5 <= len(run[0]) + 1 <= PROMPT:
            run.pop(0)
        if len(run) == 4:
            return tuple(run)
    return None


def select(docs, codec, splitter, n=N):
    passages = []
    for i, doc in enumerate(docs, 1):
        if i % 500 == 0:
            print(f"Segmenting held-out document {i}", flush=True)
        passage = first_passage(doc, splitter, codec)
        if passage is not None:
            passages.append(passage)
    random.Random(SEED + 1).shuffle(passages)
    unique = {}
    for passage in passages:
        key = passage[0].astype("<i8").tobytes()
        unique.setdefault(key, passage)
    if len(unique) < n:
        raise ValueError(f"Too few distinct eligible prompts: {len(unique)}")
    p = np.full((n, PROMPT), BOS, dtype="<i8")
    r = np.full((n, 3, REFERENCE), BOS, dtype="<i8")
    plen = np.empty(n, dtype="<i8")
    rlen = np.empty((n, 3), dtype="<i8")
    for i, passage in enumerate(list(unique.values())[:n]):
        plen[i] = 1 + len(passage[0])
        p[i, 1 : plen[i]] = passage[0]
        for j, tokens in enumerate(passage[1:]):
            rlen[i, j] = len(tokens)
            r[i, j, : len(tokens)] = tokens
    return dict(zip(FIELDS, (p, plen, r, rlen))), len(passages), len(unique)


def digest(arrays):
    """SHA256 over C-order little-endian int64 bytes in FIELDS order."""
    if sorted(arrays) != sorted(FIELDS):
        raise ValueError("Unexpected archive keys")
    h = hashlib.sha256()
    p, plen, r, rlen = (arrays[field] for field in FIELDS)
    for a, shape in zip(
        (p, plen, r, rlen), [(N, PROMPT), (N,), (N, 3, REFERENCE), (N, 3)]
    ):
        if a.shape != shape or a.dtype != np.dtype("<i8"):
            raise ValueError("Invalid panel shape or dtype")
        h.update(a.tobytes(order="C"))
    if (
        not np.all(p[:, 0] == BOS)
        or plen.min() < 5
        or plen.max() > PROMPT
        or rlen.min() < 1
        or rlen.max() > REFERENCE
    ):
        raise ValueError("Invalid length or missing BOS")
    for a, length in [(p[:, 1:], plen - 1), (r, rlen)]:
        pad = np.arange(a.shape[-1]) >= length[..., None]
        if a.min() < 0 or a.max() > BOS or not np.array_equal(a == BOS, pad):
            raise ValueError("Unexpected token or padding")
    if len({row.tobytes() for row in p}) != N:
        raise ValueError("Duplicate prompt")
    return h.hexdigest()


def verify(path):
    with np.load(path, allow_pickle=False) as arrays:
        value = digest(arrays)
    if value != EXPECTED:
        raise ValueError("Distribution input digest mismatch")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("distribution-input.npz"))
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.out.suffix != ".npz" or not 1 <= args.workers <= 12:
        parser.error("Use an .npz filename and 1 to 12 workers")
    stats = {}
    if not args.verify:
        ranges = Ranges()
        import tiktoken

        splitter = segmenter()
        docs = download(ranges, args.workers)
        arrays, eligible, unique = select(docs, tiktoken.get_encoding("gpt2"), splitter)
        if digest(arrays) != EXPECTED:
            raise ValueError("Regenerated data differ from the pinned panel")
        with args.out.open("wb") as handle:
            os.fchmod(handle.fileno(), 0o600)
            np.savez(handle, **arrays)
        stats.update(
            groups=len(group_ids()),
            requested_bytes=ranges.requested,
            heldout_documents=len(docs),
            eligible_heldout=eligible,
            unique_prompts=unique,
        )
    stats.update(
        panel_sha256=verify(args.out),
        archive_sha256=hashlib.sha256(args.out.read_bytes()).hexdigest(),
        revision=REVISION,
        rows_per_panel=N,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
