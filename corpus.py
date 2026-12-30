"""FineWeb-Edu sample-10BT -> GPT-2 streams with causal sentence addresses.

Each batch contains complete documents. Row selection and batch boundaries
are deterministic across worker counts. A punctuation-bearing *observed BPE
token* closes a sentence immediately. This simple rule deliberately splits
abbreviations and decimals rather than consulting the next token.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache, partial
import hashlib
from itertools import islice
import os
from pathlib import Path
import queue
import threading
import warnings

import numpy as np


BOS = 50256
VOCAB_SIZE = 50257
EMBED_DIM = 256
REPO = "HuggingFaceFW/fineweb-edu"
REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
FILES = tuple(f"sample/10BT/{n:03d}_00000.parquet" for n in range(14))
POTION = "minishlab/potion-base-8M"
POTION_REV = "bf8b056651a2c21b8d2565580b8569da283cab23"


@dataclass
class CorpusBatch:
    tokens: np.ndarray           # [N] uint16, BOS before each document
    sentence_ids: np.ndarray     # [N] int32, -1 if no sentence in doc has ended
    embeddings: np.ndarray       # [S,256] normalized Potion output, [0,256] in plain mode
    boundaries: np.ndarray       # [N] bool, true on closing punctuation token
    doc_starts: np.ndarray       # [N] bool, true on BOS
    sentence_starts: np.ndarray  # [S] bool, true on first sentence in each document

    @property
    def next_starts(self):
        """Positions t whose logits predict the first token of another sentence."""
        out = self.boundaries.copy()
        out[:-1] &= ~self.doc_starts[1:]
        out[-1] = False
        return out

    def pairs(self):
        """One-sentence address and successor. Never cross documents."""
        if not len(self.embeddings):
            return self.embeddings, self.embeddings
        ok = ~self.sentence_starts[1:]
        return self.embeddings[:-1][ok], self.embeddings[1:][ok]


@lru_cache(maxsize=2)
def _load_potion(potion_dir):
    from model2vec import StaticModel
    if potion_dir is None:
        from huggingface_hub import snapshot_download
        potion_dir = snapshot_download(POTION, revision=POTION_REV,
                                       allow_patterns=["config.json", "model.safetensors",
                                                       "tokenizer.json", "modules.json"])
    model = StaticModel.from_pretrained(Path(potion_dir))
    # Initialize the lazy Rust backend once, before concurrent encode calls.
    model.encode(["Warm up."], normalize=True)
    return model


class CorpusEncoder:
    """One read-only encoder shared by CPU threads. Also usable in generation."""

    def __init__(self, potion_dir=None, *, model=None, plain=False):
        os.environ.setdefault("RAYON_NUM_THREADS", str(min(8, os.cpu_count() or 1)))
        import tiktoken
        self.codec = tiktoken.get_encoding("gpt2")
        self.plain = plain
        if plain:
            # Keep evaluation masks identical without loading Potion, decoding
            # any token stream, or allocating the sentence-level text.
            self.model = None
            self.is_boundary = np.zeros(VOCAB_SIZE, dtype=bool)
            for piece in self.codec.token_byte_values():
                if b"." in piece or b"!" in piece or b"?" in piece:
                    self.is_boundary[self.codec.encode_single_token(piece)] = True
            return
        self.model = model if model is not None else _load_potion(potion_dir)
        self.token_bytes = [self.codec.decode_single_token_bytes(i) for i in range(BOS)] + [b""]
        self.byte_counts = np.array([len(t) for t in self.token_bytes], dtype=np.int32)
        self.is_boundary = np.array([bool(b"." in t or b"!" in t or b"?" in t)
                                     for t in self.token_bytes])

    def decode(self, ids):
        return self.codec.decode([int(i) for i in ids if i != BOS])

    def encode_prompt(self, text):
        return self.encode_docs([text])

    def encode_tokens(self, ids):
        """Preserve the actual sampled IDs, including any noncanonical BPE breaks."""
        a = np.asarray(ids)
        if a.ndim != 1 or not len(a) or a[0] != BOS or a.min() < 0 or a.max() >= VOCAB_SIZE:
            raise ValueError("Provide 1-D GPT-2 IDs with BOS (50256) at index 0")
        raw = None if self.plain else b"".join(self.token_bytes[i] for i in a)
        return self._align(a.astype(np.uint16), raw)

    def encode_docs(self, docs):
        if not docs:
            raise ValueError("Empty document batch")
        ids = [self.codec.encode_to_numpy(d, disallowed_special=()) for d in docs]
        tokens = np.empty(sum(map(len, ids)) + len(ids), dtype=np.uint16)
        p = 0
        for seq in ids:
            tokens[p] = BOS
            tokens[p + 1:p + 1 + len(seq)] = seq
            p += 1 + len(seq)
        raw = None if self.plain else "".join(docs).encode("utf-8")
        return self._align(tokens, raw)

    def _align(self, tokens, raw):
        starts = tokens == BOS
        ends = self.is_boundary[tokens]
        # The events alternate between BOS (reset to -1) and completed sentences.
        events = np.flatnonzero(starts | ends)
        reset = starts[events]
        first = reset[:-1][~reset[1:]]
        if self.plain:
            return CorpusBatch(tokens, np.full(len(tokens), -1, dtype=np.int32),
                               np.empty((0, EMBED_DIM), dtype=np.float32), ends, starts, first)
        event_ids = np.cumsum(~reset, dtype=np.int32) - 1
        event_ids[reset] = -1
        sent_ids = np.repeat(event_ids, np.diff(events, append=len(tokens)))
        # Byte offsets work for token boundaries inside multibyte Unicode.
        offsets = self.byte_counts[tokens].cumsum(dtype=np.int64)[events]
        left, right = offsets[:-1][~reset[1:]], offsets[1:][~reset[1:]]
        sentences = [raw[a:b].decode("utf-8", "replace") for a, b in zip(left, right)]
        if sentences:
            embs = np.ascontiguousarray(self.model.encode(sentences, normalize=True, max_length=None),
                                        dtype=np.float32)
            if embs.shape != (len(sentences), EMBED_DIM):
                raise ValueError(f"Expected 256-dimensional sentence embeddings, got {embs.shape}")
        else:
            embs = np.empty((0, EMBED_DIM), dtype=np.float32)
        return CorpusBatch(tokens, sent_ids, embs, ends, starts, first)


def document_split(text, seed=91, shards=1):
    """The same exact text always lands in the same split and worker shard."""
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8,
                             person=seed.to_bytes(8, "little")).digest()
    bucket, pct = divmod(int.from_bytes(digest, "little"), 100)
    split = "test" if pct == 0 else ("memory" if pct <= 30 else "train")
    return split, bucket % shards


def _read(source, offset=0, warmed=None):
    import pyarrow.parquet as pq
    with pq.ParquetFile(source) as parquet:
        for i in range(offset, parquet.num_row_groups):
            # Jump to a fully downloaded local copy only between complete row groups.
            if warmed is not None and warmed.done() and warmed.exception() is None:
                yield from _read(warmed.result(), i)
                return
            yield parquet.read_row_group(i, columns=["text"], use_threads=False).column(0)


def _rows(paths, cache_dir, max_files, streaming, prefetch):
    """Fetch text column by byte range until the optional local cache is ready."""
    if paths is not None:
        for path in islice(paths, max_files):
            yield from _read(path)
        return
    from huggingface_hub import HfFileSystem, hf_hub_download, try_to_load_from_cache
    args = dict(repo_type="dataset", revision=REVISION, cache_dir=cache_dir)
    fetch = partial(hf_hub_download, REPO, **args)
    files = FILES[:max_files]
    fs = HfFileSystem() if streaming else None
    pool = ThreadPoolExecutor(max_workers=1)
    pending = {}
    try:
        for i, name in enumerate(files):
            path = try_to_load_from_cache(REPO, name, **args)
            if prefetch and i + 1 < len(files) and (i > 0 or isinstance(path, str) or not streaming):
                if not isinstance(path, str) and name not in pending:
                    pending[name] = pool.submit(fetch, name)
                pending[files[i + 1]] = pool.submit(fetch, files[i + 1])
            if isinstance(path, str):
                yield from _read(path)
                continue
            if prefetch and name not in pending:
                pending[name] = pool.submit(fetch, name)
            read = 0
            if streaming:
                uri = f"datasets/{REPO}@{REVISION}/{name}"
                try:
                    with fs.open(uri, "rb", block_size=8 << 20, cache_type="readahead") as stream:
                        for col in _read(stream, warmed=pending.get(name)):
                            read += 1
                            yield col
                    continue
                except Exception as err:
                    # Hub versions use different HTTP clients and exception types.
                    warnings.warn(f"Range read failed at group {read} ({type(err).__name__}). "
                                  "Resuming from local parquet cache.")
            local = pending[name].result() if name in pending else fetch(name)
            yield from _read(local, read)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _groups(rows, split, seed, shard, shards, target_tokens):
    # Approximate four characters/BPE. Grouping by raw text makes a resume
    # skip cheap and keeps every document in exactly one batch.
    size = 0
    docs = []
    for col in rows:
        for text in col.to_pylist():
            if not text or not text.strip() or document_split(text, seed, shards) != (split, shard):
                continue
            docs.append(text)
            size += len(text)
            if size >= 4 * target_tokens:
                yield docs
                docs, size = [], 0
    if docs:
        yield docs


def _ordered_map(func, groups, workers):
    if not workers:
        for docs in groups:
            yield func(docs)
        return
    # A single background producer reads parquet ahead of tokenization. A bounded
    # FIFO preserves deterministic order even when CPU workers finish out of order.
    futures = queue.Queue(maxsize=workers + 1)
    stop = threading.Event()
    pool = ThreadPoolExecutor(max_workers=workers)

    def put(item):
        while not stop.is_set():
            try:
                futures.put(item, timeout=0.25)
                return
            except queue.Full:
                pass

    def produce():
        try:
            for docs in groups:
                if stop.is_set():
                    break
                put(pool.submit(func, docs))
        except BaseException as e:
            put(e)
        finally:
            put(None)

    producer = threading.Thread(target=produce, daemon=True)
    producer.start()
    try:
        while True:
            future = futures.get()
            if future is None:
                return
            if isinstance(future, BaseException):
                raise future
            yield future.result()
    finally:
        stop.set()
        producer.join(timeout=1)
        pool.shutdown(wait=True, cancel_futures=True)


def batches(split="train", *, shard=0, shards=1, target_tokens=262144, seed=91,
            cache_dir=None, workers=0, potion_dir=None, start_batch=0, max_files=14,
            streaming=True, prefetch=True, paths=None, encoder=None):
    """Yield CorpusBatch objects. Target length is approximate, never truncate a doc.

    The cache holds raw parquet only. start_batch skips deterministic text groups
    before tokenization and embedding. Resume with identical parameters and input
    files, except worker count, which may change. Local paths bypass the Hub.
    """
    if split not in ("train", "memory", "test"):
        raise ValueError("Expected train, memory or test")
    if not (0 <= shard < shards and target_tokens > 0 and workers >= 0 and
            start_batch >= 0 and max_files > 0 and 0 <= seed < 2**64):
        raise ValueError("Invalid corpus iteration parameters")
    enc = encoder if encoder is not None else CorpusEncoder(potion_dir)
    rows = _rows(paths, cache_dir, max_files, streaming, prefetch)
    groups = _groups(rows, split, seed, shard, shards, target_tokens)
    yield from _ordered_map(enc.encode_docs, islice(groups, start_batch, None), workers)
