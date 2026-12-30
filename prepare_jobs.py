"""Launch a single explicit CPU job. Use a fresh private bucket per experiment."""

import argparse
from huggingface_hub import HfApi, get_token
from launch import BOOT, package

SOURCE = [
    "preprocess.py",
    "corpus.py",
    "refstream.py",
    "aggregate.py",
    "requirements.txt",
]
LIMITS = dict(fit=1800, shard=8 * 3600, merge=2 * 3600)


def submit(stage, bucket, index=None, submit=False, seconds=None):
    if (stage == "shard") != (index is not None) or (
        index is not None and not 0 <= index < 16
    ):
        raise ValueError("Provide --index 0..15 only for shard")
    code, digest = package(SOURCE)
    seconds = seconds or LIMITS[stage]
    if not 60 <= seconds <= LIMITS[stage]:
        raise ValueError("Timeout exceeds stage budget")
    cmd = [
        "python",
        "-u",
        "-c",
        BOOT.replace("train.py", "preprocess.py"),
        stage,
        "--bucket",
        bucket,
    ]
    name = "dualengram-ref-" + stage
    target = {"fit": "code.safetensors", "merge": "summary.json"}.get(stage)
    if index is not None:
        cmd.extend(["--index", str(index)])
        name += f"-{index:02d}"
        target = f"shard-{index:02d}.json"
    print(
        f"{name} -> {bucket}/{target}, cpu-upgrade, {seconds}s timeout, SHA256 {digest}",
        flush=True,
    )
    if not submit:
        return
    token = get_token()
    if not token:
        raise RuntimeError("Run hf auth login first")
    api = HfApi(token=token)
    user = api.whoami()["name"]
    if not bucket.startswith(user + "/") or not api.bucket_info(bucket).private:
        raise ValueError("Expected your own private bucket")
    price = next(h for h in api.list_jobs_hardware() if h.name == "cpu-upgrade")
    if price.unit_label != "minute" or price.unit_cost_micro_usd > 500:
        raise ValueError("CPU pricing has increased")
    remote = {f.path for f in api.list_bucket_tree(bucket)}
    if target in remote or (stage != "fit" and "code.safetensors" not in remote):
        raise ValueError("Check existing files and bootstrap")
    if stage == "merge" and not all(f"shard-{i:02d}.json" in remote for i in range(16)):
        raise ValueError("Missing shards")
    if any(
        (j.labels or {}).get("name") == name
        for j in api.list_jobs(status=["RUNNING", "SCHEDULING"])
    ):
        raise ValueError("Duplicate job")
    env = dict(
        DUAL_SOURCE=code,
        DUAL_DIGEST=digest,
        RAYON_NUM_THREADS="5",
        OPENBLAS_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OMP_NUM_THREADS="2",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        HF_XET_CHUNK_CACHE_SIZE_BYTES="0",
        HF_HUB_DOWNLOAD_TIMEOUT="120",
        HF_HUB_ETAG_TIMEOUT="30",
        TOKENIZERS_PARALLELISM="true",
        PYTHONUNBUFFERED="1",
    )
    job = api.run_job(
        image="python:3.12-slim",
        command=cmd,
        env=env,
        secrets={"HF_TOKEN": token},
        flavor="cpu-upgrade",
        timeout=seconds,
        attempts=1,
        name=name,
        namespace=user,
    )
    print(job.url, flush=True)
    return job.id


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=LIMITS)
    p.add_argument("--bucket", required=True)
    p.add_argument("--index", type=int)
    p.add_argument("--seconds", type=int)
    p.add_argument("--submit", action="store_true")
    submit(**vars(p.parse_args()))
