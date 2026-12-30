"""Coupled next-sentence generation. The inference job receives only sentence 1.

Run locally on a GPU with python distribution_eval.py --input distribution-input.npz.
For an isolated job, launch_eval.py copies only prompts and lengths to private storage.
"""

import argparse
import gc
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

from cached_generation import CachedDecoder, _sample
from corpus import BOS, CorpusEncoder
from generate import load_model

SEED, STEPS, TOP_K, TEMPERATURE = 7919, 256, 40, 0.8
ROOT = Path(__file__).resolve().parent


def prompt_hash(prompts, lengths):
    h = hashlib.sha256()
    for a in (prompts, lengths):
        h.update(np.asarray(a, dtype="<i8").tobytes(order="C"))
    return h.hexdigest()


def read_input(path, expected=None, isolated=False):
    with np.load(path, allow_pickle=False) as data:
        if isolated and set(data.files) != {"prompts", "prompt_lengths"}:
            raise ValueError("Only prompt IDs and lengths are permitted")
        p, lens = data["prompts"], data["prompt_lengths"]
    if p.shape != (1024, 100) or lens.shape != (1024,):
        raise ValueError("Wrong prompt panel")
    h = prompt_hash(p, lens)
    if expected and h != expected:
        raise ValueError("Input digest mismatch")
    return p, lens, h


@torch.inference_mode()
def generate(model, bank, prompts, lengths, encoder, block=256, steps=STEPS, seed=SEED):
    """Sort by prompt length only for efficiency. Each row samples on its own clock."""
    p = torch.as_tensor(prompts, dtype=torch.long, device="cpu")
    lengths = torch.as_tensor(lengths, dtype=torch.long, device="cpu")
    if p.ndim != 2 or not len(p) or lengths.shape != (len(p),):
        raise ValueError("Expect padded prompts and length per row")
    if lengths.min() < 2 or lengths.max() > p.size(1) or steps <= 0 or block <= 0:
        raise ValueError("Invalid lengths, block or steps")
    pad = torch.arange(1, p.size(1))[None] >= lengths[:, None]
    if (
        (p[:, 0] != BOS).any()
        or not torch.equal(p[:, 1:] == BOS, pad)
        or p.min() < 0
        or p.max() > BOS
    ):
        raise ValueError("Invalid prompt or padding")
    rng = torch.Generator(device="cpu").manual_seed(seed)
    uniforms = torch.rand((len(p), steps), generator=rng, dtype=torch.float64)
    outputs = torch.full((len(p), steps), BOS, dtype=torch.long)
    for indices in lengths.argsort(stable=True).split(block):
        batch, lens, draws = p[indices], lengths[indices], uniforms[indices]
        first, stop = int(lens[0]), int(lens[-1]) + steps
        decoder = CachedDecoder(model, bank, capacity=stop, encoder=encoder)
        logits = decoder.prefill(batch[:, :first])
        rows = torch.arange(len(indices))
        for t in range(first, stop):
            u = t - lens
            token = _sample(
                logits, TEMPERATURE, TOP_K, draws[rows, u.clamp(0, steps - 1)]
            )
            if t < batch.size(1):
                token = torch.where(u < 0, batch[:, t], token)
            token.masked_fill_(decoder.finished | (u >= steps), BOS)
            active = (u >= 0) & (u < steps)
            outputs[indices[active], u[active]] = token[active]
            if t + 1 == stop or (token == BOS).all():
                break
            logits = decoder.step(token)
        del decoder, logits
    return outputs.numpy().astype("<u2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("distribution-input.npz"))
    parser.add_argument("--bucket")
    parser.add_argument("--prefix")
    parser.add_argument("--digest")
    parser.add_argument("--out", type=Path, default=Path("generated-private"))
    parser.add_argument("--batch", type=int, default=256)
    args = parser.parse_args()
    start = time.monotonic()
    if args.bucket:
        from huggingface_hub import HfApi

        api = HfApi()
        if not (args.prefix and args.digest and api.bucket_info(args.bucket).private):
            parser.error("Use a private bucket with a pinned prompt panel")
        api.download_bucket_files(
            args.bucket,
            [(args.prefix + "/prompts.npz", args.input)],
            raise_on_missing_files=True,
        )
    prompts, lens, digest = read_input(args.input, args.digest, bool(args.bucket))
    checkpoints = json.loads((ROOT / "checkpoints.json").read_text())
    args.out.mkdir(exist_ok=True, parents=True)
    encoder = CorpusEncoder()
    if not torch.cuda.is_available():
        raise RuntimeError("This runner expects a CUDA device")
    torch.set_float32_matmul_precision("highest")
    for name, info in checkpoints.items():
        if not re.fullmatch("[a-z-]+", name) or not re.fullmatch(
            "[0-9a-f]{40}", info["revision"]
        ):
            raise ValueError("Unpinned checkpoint")
        print(name, "loading", info["revision"], flush=True)
        model, bank = load_model(
            info["model"], device="cuda", revision=info["revision"]
        )
        print(name, "generating", round(time.monotonic() - start, 1), flush=True)
        ids = generate(model, bank, prompts, lens, encoder, block=args.batch)
        del bank, model
        gc.collect()
        torch.cuda.empty_cache()
        path = args.out / (name + ".npz")
        np.savez_compressed(
            path,
            ids=ids,
            model=name,
            revision=info["revision"],
            digest=digest,
            seed=SEED,
            top_k=TOP_K,
            temperature=TEMPERATURE,
        )
        if args.bucket:
            api.batch_bucket_files(
                args.bucket, add=[(path, args.prefix + "/" + path.name)]
            )
        print(
            name,
            "saved",
            hashlib.sha256(path.read_bytes()).hexdigest(),
            round(time.monotonic() - start, 1),
            "seconds",
            flush=True,
        )


if __name__ == "__main__":
    main()
