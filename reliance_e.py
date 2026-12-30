"""Audit one saved Model E checkpoint on a fixed CPU validation prefix.

Example: python reliance_e.py --revision COMMIT --out result.json
Use the revision that actually uploaded the weights, not a later metrics update.
Only summary statistics, configuration IDs and checksums are written.
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from corpus import CorpusEncoder, batches
from generate import load_model
from network import norm

REPO = "MichelNivard/DualEngram-100M-Token-E"
EXPECTED = "6e1857b80372d6251d262909b77d4593567afe01f036d2b54319e2ac327fad96"
N = 131072
MODES = ("next", "no_expert", "no_fast", "off")


def sample(cache=None):
    if cache:
        with np.load(cache, allow_pickle=False) as data:
            t = data["tokens"][: N + 1]
    else:
        stream = batches(
            split="test",
            encoder=CorpusEncoder(plain=True),
            seed=91,
            target_tokens=524288,
            prefetch=False,
            streaming=True,
            workers=0,
        )
        try:
            t = next(stream).tokens[: N + 1]
        finally:
            stream.close()
    if (
        t.shape != (N + 1,)
        or t.min() < 0
        or t.max() > 50256
        or hashlib.sha256(t.astype("<u2").tobytes()).hexdigest() != EXPECTED
    ):
        raise ValueError("Unexpected validation prefix")
    return torch.from_numpy(t.astype(np.int64))


def summarize(loss):
    # All conditions use the same windows, including the same document boundaries.
    arrays = {k: np.asarray(loss[k], dtype=np.float64) for k in MODES}
    full = arrays["next"]
    if full.ndim != 1 or len(full) < 1:
        raise ValueError("Expected one loss per window")
    out = {}
    for key, x in arrays.items():
        if x.shape != full.shape or not np.isfinite(x).all():
            raise ValueError("Missing or non-finite window scores")
        gap = float((x - full).mean())
        out[key] = {
            "nll": float(x.mean()),
            "delta_nll": gap,
            "delta_ppl_pct": 100 * math.expm1(gap),
            "windows_hurt": int(np.sum(x > full)),
        }
    return out


@torch.inference_mode()
def measure(model, tokens, verbose=False, ablate=True, probe_balance=False):
    """Eager CPU FP32 matmuls. Sparse embeddings keep their checkpoint dtype."""
    if not model.cfg.layer_e:
        raise ValueError("Expected a Model E checkpoint")
    context = model.cfg.context
    if len(tokens) < context + 1 or (len(tokens) - 1) % context:
        raise ValueError("Expected complete causal windows and a final target")
    count = (len(tokens) - 1) // context
    model.eval()
    routes, gate, loss = [], [[], [], []], {k: [] for k in MODES}
    start = time.monotonic()

    def capture_rows(module, args):
        routes.append(args[0].detach().int().numpy().copy())

    def save_prefix(module, args):
        if module is model.fast or args[1] == 0:
            prefix.append(args[0])

    queries = [[], []]

    def save_queries(i):
        def hook(module, args, output):
            queries[i].append(output[:, :128].detach().clone())

        return hook

    def capture_gate(i):
        def hook(module, args, output):
            gate[i].append(output.detach().float().sigmoid().mean().item())

        return hook

    projections = [r.gate for r in model.expert.readers] + [model.fast.gate]
    cs, sn = model.cos[:, :context], model.sin[:, :context]
    for j in range(count):
        x = tokens[j * context : (j + 1) * context][None, :]
        y = tokens[j * context + 1 : (j + 1) * context + 1]
        # Capture the gates and selections of the intact model only.
        prefix = []
        hooks = [
            model.expert.slots.register_forward_pre_hook(capture_rows),
            model.expert.register_forward_pre_hook(save_prefix),
            model.fast.register_forward_pre_hook(save_prefix),
        ]
        hooks.extend(
            mod.register_forward_hook(capture_gate(i))
            for i, mod in enumerate(projections)
        )
        if probe_balance:
            hooks.extend(
                reader.project.register_forward_hook(save_queries(i))
                for i, reader in enumerate(model.expert.readers)
            )
        try:
            full = model(x, last_only=not ablate)[0]
        finally:
            for handle in hooks:
                handle.remove()
        if not ablate:
            if verbose and (j + 1 in (1, 16, 64, count)):
                print(
                    j + 1,
                    "routing windows",
                    round(time.monotonic() - start, 1),
                    "seconds",
                    flush=True,
                )
            continue
        loss["next"].append(F.cross_entropy(full, y).item())
        del full
        # All interventions share the first three blocks. Only the expert
        # switch affects blocks 4-6. Check equivalence on the first window.
        plain, with_expert = prefix
        for i in range(3, 6):
            plain = model.blocks[i](plain, cs, sn)
        for mode in MODES[1:]:
            h = with_expert if mode == "no_fast" else plain
            if mode == "no_expert":
                h = model.fast(h, x)
            for i in range(6, len(model.blocks)):
                if mode == "no_fast" and i == 7:
                    h = model.expert(h, 1)
                h = model.blocks[i](h, cs, sn)
            score = F.cross_entropy(F.linear(norm(h), model.word.weight)[0], y)
            if j == 0:
                torch.testing.assert_close(
                    score, F.cross_entropy(model(x, mode=mode)[0], y), rtol=0, atol=0
                )
            loss[mode].append(score.item())
        if verbose and (j + 1 in (1, 4, 16, 64, count)):
            print(
                j + 1,
                "windows",
                round(time.monotonic() - start, 1),
                "seconds",
                flush=True,
            )
    if len(routes) != 2 * count or any(len(x) != count for x in gate):
        raise ValueError("Unexpected number of reads")
    result = {
        "windows": count,
        "context": context,
        "scores": summarize(loss) if ablate else {},
        "mean_gate": {
            k: float(np.mean(x))
            for k, x in zip(("reader4", "reader8", "fast"), gate, strict=True)
        },
    }
    selected = [np.concatenate(routes[i::2]) for i in range(2)]
    if probe_balance:
        from balance_probe import replay

        # Skip the crossing document and resume at a new context window.
        if (
            context != 1024
            or len(tokens) != N + 1
            or not (tokens[65536:66560] == model.cfg.bos).any()
        ):
            raise ValueError("Expected the locked probe split")
        result["balance_replay"] = {
            str(layer): replay(reader, torch.cat(queries[i]), selected[i])
            for i, (layer, reader) in enumerate(
                zip((4, 8), model.expert.readers, strict=True)
            )
        }
    return result, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--local", type=Path)
    parser.add_argument(
        "--cache", type=Path, help="Optional private npz with the identical prefix"
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--ablate-all",
        action="store_true",
        help="Also run the full CPU intervention panel during cooldown. The H200 already runs a larger panel at the endpoint.",
    )
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.local:
        folder = args.local
    else:
        from huggingface_hub import snapshot_download

        folder = Path(
            snapshot_download(
                REPO,
                revision=args.revision,
                allow_patterns=["config.json", "model.safetensors", "metrics.json"],
            )
        )
    m = json.loads((folder / "metrics.json").read_text())
    if not m["stats"]["layer_e"] or "final" not in m:
        raise ValueError("Use a weight-bearing Model E commit")
    tokens = sample(args.cache)
    model, _ = load_model(folder)
    if model.cfg.context != 1024:
        raise ValueError("Wrong context length")
    ablate = args.ablate_all or m["step"] <= m["stats"]["target_steps"] * 0.65
    result, routes = measure(
        model,
        tokens,
        verbose=True,
        ablate=ablate,
        probe_balance=m["final"] and not model.cfg.expert_balance,
    )
    del model
    from route_reuse import analyze

    result.update(
        revision=args.revision,
        repo=REPO,
        validation_digest=EXPECTED,
        last_logged_step=m["step"],
        last_logged_tokens=m["tokens"],
        final=m["final"],
        route_stats={
            str(block): analyze(tokens[:-1].numpy(), rows)
            for block, rows in zip((4, 8), routes, strict=True)
        },
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        "Ablation PPL changes",
        {k: round(v["delta_ppl_pct"], 4) for k, v in result["scores"].items()},
    )


if __name__ == "__main__":
    main()
