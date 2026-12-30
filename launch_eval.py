"""Launch or fetch one private 1,024-prompt generation run on Hugging Face Jobs.

The default is a dry run. The GPU gets only the first sentence of each passage.
Group the private inputs and outputs under a fresh prefix in your own bucket.
"""

import argparse
import io
import json
import re
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi, get_token

from distribution_eval import read_input
from distribution_prompts import verify
from eight import NAMES, REPOS
from launch import BOOT, IMAGE, ROOT, package

TIMEOUT = 1800
FILES = [
    "network.py",
    "bank.py",
    "corpus.py",
    "requirements.txt",
    "cached_generation.py",
    "generate.py",
    "distribution_eval.py",
    "checkpoints.json",
]


def inputs(path):
    verify(path)
    prompts, lens, digest = read_input(path)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, prompts=prompts, prompt_lengths=lens)
    return buffer.getvalue(), digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, default=Path("distribution-input.npz"))
    parser.add_argument("--bucket", required=True, help="Your private namespace/bucket")
    parser.add_argument("--prefix", default="eval1024-v1")
    parser.add_argument("--out", type=Path, default=Path("generated-private"))
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--submit", action="store_true", help="Start a single billed H200 run"
    )
    action.add_argument(
        "--fetch", action="store_true", help="Fetch the private samples only"
    )
    args = parser.parse_args()
    if not re.fullmatch("[a-z0-9-]{3,48}", args.prefix):
        parser.error("Use a short lowercase prefix without slashes")
    manifest = json.loads((ROOT / "checkpoints.json").read_text())
    if set(manifest) != set(NAMES) or any(
        info["model"] != REPOS[name]
        or not re.fullmatch("[0-9a-f]{40}", info["revision"])
        for name, info in manifest.items()
    ):
        parser.error("Expected all eight pinned models")
    payload, h = inputs(args.prompts)
    code, digest = package(FILES)
    print(
        "One H200, maximum 30 minutes. Prompt SHA256",
        h,
        "code SHA256",
        digest,
        flush=True,
    )
    if not args.submit and not args.fetch:
        print("Dry run only. Add --submit to start billed compute.")
        return
    token = get_token()
    if not token:
        parser.error("Authenticate once with hf auth login")
    api = HfApi(token=token)
    user = api.whoami()["name"]
    bucket = api.bucket_info(args.bucket)
    if (
        not bucket.private
        or bucket.id != args.bucket
        or not args.bucket.startswith(user + "/")
    ):
        parser.error("Use your own private bucket")
    prefix = args.prefix + "/"
    if args.fetch:
        args.out.mkdir(exist_ok=True, parents=True)
        files = [(prefix + name + ".npz", args.out / (name + ".npz")) for name in NAMES]
        api.download_bucket_files(args.bucket, files, raise_on_missing_files=True)
        print("Fetched", len(files), "private continuations files")
        return
    title = "dualengram-" + args.prefix + "-final"
    if any((j.labels or {}).get("name") == title for j in api.list_jobs()):
        parser.error("This job name has already been used")
    if any(
        f.path.startswith(prefix)
        for f in api.list_bucket_tree(args.bucket, recursive=True)
    ):
        parser.error("Use a new private prefix")
    price = next(h for h in api.list_jobs_hardware() if h.name == "h200")
    if price.unit_label != "minute" or price.unit_cost_micro_usd * 60 > 5_000_000:
        parser.error("H200 pricing changed, expected at most $5 per hour")
    api.batch_bucket_files(args.bucket, add=[(payload, prefix + "prompts.npz")])
    env = {
        "DUAL_SOURCE": code,
        "DUAL_DIGEST": digest,
        "RAYON_NUM_THREADS": "7",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "HF_HUB_DOWNLOAD_TIMEOUT": "120",
        "HF_HUB_ETAG_TIMEOUT": "30",
        "TOKENIZERS_PARALLELISM": "true",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    boot = BOOT.replace('"train.py"', '"distribution_eval.py"')
    job = api.run_job(
        image=IMAGE,
        command=[
            "python",
            "-u",
            "-c",
            boot,
            "--bucket",
            args.bucket,
            "--prefix",
            args.prefix,
            "--digest",
            h,
        ],
        env=env,
        secrets={"HF_TOKEN": token},
        flavor="h200",
        timeout=TIMEOUT,
        attempts=1,
        name=title,
        namespace=user,
    )
    print(job.url, flush=True)


if __name__ == "__main__":
    main()
