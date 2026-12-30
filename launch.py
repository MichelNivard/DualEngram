"""Explicit one-job launcher. The default is a dry run. No automatic retries."""

import argparse
import base64
import hashlib
import io
import re
import subprocess
import zipfile
from pathlib import Path

from huggingface_hub import HfApi, get_token

IMAGE = "nvcr.io/nvidia/pytorch:25.06-py3"
FILES = [
    "train.py",
    "network.py",
    "expert_memory.py",
    "fast_memory.py",
    "fast_rows.py",
    "graph_fast.py",
    "fast_loss.py",
    "bank.py",
    "publish.py",
    "corpus.py",
    "requirements.txt",
]
ROOT = Path(__file__).resolve().parent
BOOT = """
import os, base64, hashlib, io, subprocess, sys, tempfile, time, zipfile
os.environ["DUAL_START"] = str(time.time())
os.chdir(tempfile.mkdtemp(prefix="dualengram-"))
raw = base64.b64decode(os.environ.pop("DUAL_SOURCE"))
if hashlib.sha256(raw).hexdigest()!=os.environ["DUAL_DIGEST"]:
    raise RuntimeError("Training source checksum mismatch")
with zipfile.ZipFile(io.BytesIO(raw)) as archive:
    archive.extractall()
print("Installing DualEngram dependencies",flush=True)
setup = dict(os.environ)
setup.pop("HF_TOKEN",None)
setup.pop("PIP_CONSTRAINT", None)
setup["PIP_CONFIG_FILE"] = os.devnull
local = os.path.abspath("deps")
subprocess.run([sys.executable,"-m","pip","install","--disable-pip-version-check",
                "--no-input","-q","--target",local,"-r","requirements.txt"],check=True,env=setup)
os.environ["PYTHONPATH"] = local + os.pathsep + os.environ.get("PYTHONPATH","")
if sys.argv[1:] == ["--check-e"]:
    for opt in ("--model-e", "--layer2"):
        print("Full-dimension setup test",opt,flush=True)
        os.environ["DUAL_START"] = str(time.time())
        subprocess.run([sys.executable,"-u","train.py","--arm","token",opt,"--steps","26",
                        "--val-tokens","131072","--out","temporary"],check=True)
else:
    os.execv(sys.executable,[sys.executable,"-u","train.py",*sys.argv[1:]])
"""


def package(files=FILES):
    # Use an explicit allowlist to keep inputs, outputs and credentials out.
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in files:
            z = zipfile.ZipInfo(name)
            z.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(z, (ROOT / name).read_bytes())
    raw = buffer.getvalue()
    return base64.b64encode(raw).decode(), hashlib.sha256(raw).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--arm", choices=["plain", "token", "sentence", "both"], required=True
    )
    p.add_argument(
        "--repo",
        required=True,
        help="Existing public model repository under your HF account",
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--bank-repo", help="Pin and reuse bank.pt from this public model"
    )
    group.add_argument("--reference-bucket", help="Read a shared merged reference")
    p.add_argument("--strategy", choices=["mean", "sampled"], default="mean")
    p.add_argument(
        "--learned", action="store_true", help="Learn values at fixed mean addresses"
    )
    p.add_argument("--seconds", type=int, default=7200)
    p.add_argument(
        "--outer-timeout",
        type=int,
        help="Shorten only the upload buffer after an interrupted setup",
    )
    p.add_argument("--revision", help="Git SHA corresponding to the checkout")
    p.add_argument(
        "--submit", action="store_true", help="Submit one paid job, otherwise dry run"
    )
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--layer2", action="store_true")
    p.add_argument("--model-e", action="store_true")
    p.add_argument(
        "--steps",
        type=int,
        default=0,
        help="Common training step target. Time is still capped.",
    )
    p.add_argument("--micro-batch", type=int, choices=[16, 32, 64, 128], default=16)
    p.add_argument("--fused-rows", action="store_true")
    p.add_argument("--graph-fast", action="store_true")
    p.add_argument(
        "--expert-balance",
        type=float,
        default=0.0,
        help="Model E only. Marginal router bias update rate per optimizer step.",
    )
    p.add_argument(
        "--restart-revision",
        help="Exact prior public revision with only interrupted metrics and no weights",
    )
    args = p.parse_args()
    if args.steps < 0:
        p.error("Expected a nonnegative step count")
    if (args.steps or args.fused_rows or args.micro_batch != 16) and not (
        args.model_e or args.layer2
    ):
        p.error("These settings require the layer-2 experiments")
    if args.graph_fast and not args.model_e:
        p.error("Only Model E has fast document memory")
    if not 0 <= args.expert_balance <= 1 or (args.expert_balance and not args.model_e):
        p.error("--expert-balance requires --model-e and a rate in [0,1]")
    if (args.layer2 or args.model_e) and args.arm != "token":
        p.error("--layer2 and --model-e require --arm token")
    no_sentence = args.arm in ("plain", "token")
    if args.learned and (no_sentence or args.strategy != "mean" or not args.bank_repo):
        p.error(
            "Learned sentence memory requires sentence or both and a shared mean --bank-repo"
        )
    if no_sentence and (
        args.bank_repo or args.reference_bucket or args.strategy != "mean"
    ):
        p.error("This arm does not use a sentence bank")
    if not 600 <= args.seconds <= 7200:
        p.error("Expected between ten minutes and two hours")
    reserve = min(360, args.seconds // 4)
    timeout = args.outer_timeout or args.seconds
    if not args.seconds - reserve // 2 <= timeout <= args.seconds:
        p.error("Keep at least half the final upload buffer")
    code, digest = package()
    revision = (
        args.revision
        or subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    )
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        p.error("Provide the Git commit SHA")
    cmd = [
        "python",
        "-u",
        "-c",
        BOOT,
        "--arm",
        args.arm,
        "--strategy",
        args.strategy,
        "--repo",
        args.repo,
        "--seconds",
        str(args.seconds),
        "--reserve",
        str(reserve),
    ]
    if args.no_compile:
        cmd += ["--no-compile"]
    if args.model_e:
        cmd += ["--model-e"]
    elif args.layer2:
        cmd += ["--layer2"]
    if args.steps:
        cmd += ["--steps", str(args.steps)]
        print(
            f"Common target {args.steps} steps / {args.steps * 131072:,} tokens, microbatch {args.micro_batch}"
        )
    if args.micro_batch != 16:
        cmd += ["--micro-batch", str(args.micro_batch)]
    if args.fused_rows:
        cmd += ["--fused-rows"]
    if args.graph_fast:
        cmd += ["--graph-fast"]
    if args.expert_balance:
        cmd += ["--expert-balance", str(args.expert_balance)]
    if args.learned:
        cmd += ["--learned"]
    if args.reference_bucket:
        cmd += ["--reference-bucket", args.reference_bucket]
    if not (args.reference_bucket or args.bank_repo) and args.strategy == "sampled":
        p.error("Sampled mode needs a reference bucket or a shared bank")
    env = {
        "DUAL_SOURCE": code,
        "DUAL_DIGEST": digest,
        "DUAL_REVISION": revision,
        "RAYON_NUM_THREADS": "7",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "HF_HUB_DOWNLOAD_TIMEOUT": "120",
        "HF_HUB_ETAG_TIMEOUT": "30",
        "TOKENIZERS_PARALLELISM": "true",
        "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    print(
        f"{args.arm} ({'E' if args.model_e else 'layer2' if args.layer2 else 'learned' if args.learned else args.strategy if not no_sentence else 'none'}) -> {args.repo}, one H200, {args.seconds - reserve}s cutoff, {timeout}s timeout, SHA256 {digest}",
        flush=True,
    )
    if not args.submit:
        print("Dry run only. Add --submit to start billed compute.")
        return
    token = get_token()
    if not token:
        p.error("Authenticate once with hf auth login")
    api = HfApi(token=token)
    user = api.whoami()["name"]
    dest = api.model_info(args.repo, files_metadata=True)
    if dest.private or not dest.id.startswith(user + "/") or dest.id != args.repo:
        p.error("Expected your own public destination")
    names = {f.rfilename for f in dest.siblings}
    if args.restart_revision:
        if (
            not args.steps
            or dest.sha != args.restart_revision
            or names - {"metrics.json", ".gitattributes"}
            or "metrics.json" not in names
        ):
            p.error(
                "Restart requires the exact metrics-only revision without any weights"
            )
    elif names & {"model.safetensors", "metrics.json"}:
        p.error("Use a fresh destination to avoid overwriting a previous run")
    existing = next((f for f in dest.siblings if f.rfilename == "bank.pt"), None)
    if existing is not None and not args.bank_repo:
        p.error("Destination already has a bank")
    if args.bank_repo:
        bank = api.model_info(args.bank_repo, files_metadata=True)
        if bank.private or not any(f.rfilename == "bank.pt" for f in bank.siblings):
            p.error("Bank unavailable")
        if (args.arm == "both" or args.learned) and not any(
            f.rfilename == "metrics.json" for f in bank.siblings
        ):
            p.error("Wait for the first bank metrics before starting the matched run")
        if existing is not None:
            src = next(f for f in bank.siblings if f.rfilename == "bank.pt")
            if not src.lfs or not existing.lfs or existing.lfs.sha256 != src.lfs.sha256:
                p.error("The destination bank differs from the requested source")
        cmd.extend(["--bank-repo", bank.id, "--bank-revision", bank.sha])
    if args.reference_bucket:
        members = {f.path for f in api.list_bucket_tree(args.reference_bucket)}
        if not {"summary.json", "merged.safetensors"}.issubset(members):
            p.error("Reference merge is incomplete")
    price = next(h for h in api.list_jobs_hardware() if h.name == "h200")
    if price.unit_label != "minute" or price.unit_cost_micro_usd * 60 > 5_000_000:
        p.error("H200 pricing changed, expected at most $5 per hour")
    title = "dualengram-100m-" + (
        args.arm
        if no_sentence
        else ("learned" if args.learned else args.strategy) + "-" + args.arm
    )
    if args.model_e or args.layer2:
        title += "-e" if args.model_e else "-l2"
        if args.expert_balance:
            title += "-balanced"
        if args.steps:
            title += f"-s{args.steps}"
    if any(
        (getattr(job, "labels", {}) or {}).get("name") == title
        for job in api.list_jobs(status=["RUNNING", "SCHEDULING"])
    ):
        p.error("There is already an active job with this name")
    job = api.run_job(
        image=IMAGE,
        command=cmd,
        env=env,
        secrets={"HF_TOKEN": token},
        flavor="h200",
        timeout=timeout,
        attempts=1,
        name=title,
        namespace=user,
    )
    print(job.url, flush=True)


if __name__ == "__main__":
    main()
