"""CPU integration test for the fit, shard and merge commands. No network access."""

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load

import preprocess as prep


class LocalBucket:
    """Only implement the two file methods used by the command entry point."""

    name = "fixture/reference"

    def __init__(self):
        self.data = {}

    def batch_bucket_files(self, bucket, *, add):
        if bucket != self.name:
            raise AssertionError(bucket)
        for source, remote in add:
            self.data[remote] = source if isinstance(source, bytes) else Path(source).read_bytes()

    def download_bucket_files(self, bucket, files, *, raise_on_missing_files):
        if bucket != self.name or not raise_on_missing_files:
            raise AssertionError("Expected strict file downloads from the test bucket")
        for remote, dest in files:
            Path(dest).write_bytes(self.data[remote])


class PreprocessTests(unittest.TestCase):
    def setUp(self):
        self.bucket = LocalBucket()
        self.blocks = {}
        rng = np.random.default_rng(42)
        keys = rng.standard_normal((512, 8), dtype=np.float32)
        self.keys = keys / np.linalg.norm(keys, axis=1, keepdims=True)

        def pairs(*, target_pairs, workers, bootstrap=False, shard=None, shard_count=1):
            if bootstrap:
                # The CLI checks 400,000 addresses. Repeated 8-d inputs keep this light.
                self.assertEqual(target_pairs, 400_000)
                x = np.resize(self.keys, (target_pairs, self.keys.shape[1]))
                yield x, x
                return
            self.assertEqual(shard_count, 2)
            self.assertEqual(target_pairs, 8)
            x, y = self.blocks[shard]
            yield x[:3], y[:3]
            yield x[3:], y[3:]

        def files(*, shard, shard_count):
            return (f"reference-{shard}.parquet",)

        self.enterContext(
            patch.multiple(prep, TOTAL=16, SHARDS=2, SIZE=8, pairs=pairs, files=files)
        )
        self.enterContext(patch.object(prep, "HfApi", return_value=self.bucket))
        # Exercise the actual PCA, clustering, routing and persistence at reduced width.
        real_fit = prep.Codebook.fit
        self.enterContext(
            patch.object(
                prep.Codebook,
                "fit",
                side_effect=lambda x: real_fit(x, sizes=(3, 3), threads=1, iters=2),
            )
        )
        self.command("fit")
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / prep.CODE
            f.write_bytes(self.bucket.data[prep.CODE])
            self.code = prep.Codebook.load(f, threads=1)
        routed = self.code.route(self.keys)
        self.addresses = np.unique(routed)[:2]
        self.assertEqual(len(self.addresses), 2)
        # Each cell occurs once in one shard and seven times in the other.
        # Distinct key and successor coordinates catch mixed-up sample pairs.
        for shard in range(2):
            rows = []
            for j, address in enumerate(self.addresses):
                n = 1 if shard == j else 7
                rows.extend(np.flatnonzero(routed == address)[shard * 8 : shard * 8 + n])
            vals = np.eye(8, dtype=np.float32)[np.full(8, shard)]
            self.blocks[shard] = self.keys[rows], vals
            self.command("shard", "--index", str(shard))

    def command(self, *args):
        argv = ["preprocess.py", *args, "--bucket", self.bucket.name]
        # Independent scratch directories ensure no worker can use a previous
        # worker's files without round-tripping through the object store.
        with (
            tempfile.TemporaryDirectory() as folder,
            contextlib.chdir(folder),
            patch.object(sys, "argv", argv),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            prep.main()

    def test_roundtrip(self):
        self.command("merge")
        data = self.bucket.data
        summary = json.loads(data["summary.json"])
        self.assertEqual(summary["pairs"], 16)
        self.assertEqual(summary["occupied"], 2)
        self.assertEqual(summary["slots"], 9)
        self.assertEqual(summary["empty"], 7)
        self.assertEqual(summary["target"], 16)
        self.assertEqual(summary["dim"], 8)
        self.assertEqual(summary["shards"], 2)
        self.assertEqual(summary["fingerprint"], self.code.fingerprint)
        self.assertEqual(summary["revision"], prep.REVISION)
        self.assertEqual(summary["potion"], prep.POTION_REV)
        self.assertEqual(summary["split_seed"], 91)
        self.assertIs(summary["samples"], True)
        self.assertEqual(summary["support_percentiles"]["p50"], 8)
        payload = data["merged.safetensors"]
        self.assertEqual(summary["sha256"], hashlib.sha256(payload).hexdigest())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "merged.safetensors"
            path.write_bytes(payload)
            with safe_open(path, framework="numpy") as f:
                self.assertEqual(f.metadata()["fingerprint"], summary["fingerprint"])
                self.assertEqual(f.metadata()["format"], "sentence-means-v1")
        merged = load(payload)
        parts = []
        for i in range(2):
            prefix = f"shard-{i:02d}"
            info = json.loads(data[prefix + ".json"])
            partial = data[prefix + ".safetensors"]
            digest = hashlib.sha256(partial).hexdigest()
            self.assertEqual(info["sha256"], digest)
            self.assertEqual(info["sample_seed"], 1000 + i)
            self.assertEqual(info["assigned"], [f"reference-{i}.parquet"])
            self.assertEqual(summary["shard_digests"][i], digest)
            parts.append(load(partial))
        x, y = (np.concatenate(blocks) for blocks in zip(*self.blocks.values()))
        ids = self.code.route(x)
        np.testing.assert_array_equal(merged["counts"], np.bincount(ids, minlength=9))
        for j, address in enumerate(self.addresses):
            mask = ids == address
            np.testing.assert_allclose(merged["keys"][address], x[mask].mean(0), atol=6e-4)
            np.testing.assert_array_equal(merged["values"][address], y[mask].mean(0))
            self.assertEqual(merged["values"][address, j], 1 / 8)
            chosen = max(parts, key=lambda p: p["priority"][address])
            for field in ("priority", "sample_keys", "sample_values"):
                np.testing.assert_array_equal(merged[field][address], chosen[field][address])

    def test_bad_partial_rejected_before_publication(self):
        data = self.bucket.data
        data["shard-00.safetensors"] += b"damage"
        with self.assertRaisesRegex(ValueError, "digest"):
            self.command("merge")
        self.assertNotIn("summary.json", data)
        self.assertNotIn("merged.safetensors", data)
        info = json.loads(data["shard-00.json"])
        info["fingerprint"] = "wrong"
        data["shard-00.json"] = json.dumps(info).encode()
        with self.assertRaisesRegex(ValueError, "Invalid source"):
            self.command("merge")


if __name__ == "__main__":
    unittest.main()
