"""Train one time-limited, single-GPU DualEngram arm. Use --smoke for a short CPU run."""

import argparse
import dataclasses
import hashlib
import json
import math
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from bank import SentenceBank
from corpus import EMBED_DIM, POTION_REV, REVISION, CorpusEncoder, batches
from network import Config, Model, RowRMS, build_optimizers


def log(**fields):
    print(json.dumps(fields, allow_nan=False), flush=True)


def collect_reference(source):
    total = 0
    progress = 250000
    for part in source:
        q, v = part.pairs()
        total += len(q)
        if total >= progress:
            log(stage="reference", pairs=total)
            progress += 250000
        yield q, v


class AggregateBank(SentenceBank):
    """Keep provenance in training reports while retaining the ordinary bank format."""

    def stats(self):
        return {
            **super().stats(),
            "strategy": self.strategy,
            "fingerprint": self.fingerprint,
        }


def load_reference(path, summary, slots, strategy, device):
    """Read only occupied addresses, without materializing the full FP32 aggregate."""
    from safetensors import safe_open

    if not isinstance(summary, dict):
        raise ValueError("Reference summary must be an object")
    required = {"pairs": 1_000_000_000, "slots": slots, "dim": EMBED_DIM}
    for key, expected in required.items():
        if type(summary.get(key)) is not int or summary[key] != expected:
            raise ValueError(f"Expected reference {key}={expected}")
    occupied = summary.get("occupied")
    if type(occupied) is not int or not 1 <= occupied <= slots:
        raise ValueError("Invalid occupied reference count")
    fingerprint = summary.get("fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint.strip():
        raise ValueError("Missing reference fingerprint")
    if summary.get("samples") is not True:
        raise ValueError("Reference must include representative samples")
    if strategy not in ("mean", "sampled"):
        raise ValueError(f"Unknown reference strategy {strategy}")
    for field, expected in (
        ("revision", REVISION),
        ("potion", POTION_REV),
        ("split_seed", 91),
    ):
        if field in summary and summary[field] != expected:
            raise ValueError(f"Reference {field} differs from training configuration")
    # The fingerprint identifies the quantizer, not the merged tensors. Check
    # the payload digest as well when provided by the preprocessing job.
    if "sha256" in summary:
        with open(path, "rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != summary["sha256"]:
                raise ValueError("Reference file digest mismatch")
    with safe_open(path, framework="numpy") as ref:
        meta = ref.metadata() or {}
        if (
            meta.get("format") != "sentence-means-v1"
            or meta.get("fingerprint") != fingerprint
        ):
            raise ValueError("Reference format or codebook fingerprint mismatch")
        specs = {
            name: ("F16", [slots, EMBED_DIM])
            for name in ("keys", "values", "sample_keys", "sample_values")
        }
        specs["counts"] = ("I32", [slots])
        if not set(specs).issubset(ref.keys()):
            raise ValueError("Reference tensors missing")
        tensors = {name: ref.get_slice(name) for name in specs}
        for name, tensor in tensors.items():
            if (tensor.get_dtype(), tensor.get_shape()) != specs[name]:
                raise ValueError(
                    f"Incorrect reference tensor shape or dtype for {name}"
                )
        counts = tensors["counts"][:]
        if (
            (counts < 0).any()
            or np.count_nonzero(counts) != occupied
            or counts.sum(dtype=np.int64) != summary["pairs"]
        ):
            raise ValueError("Reference support disagrees with summary")
        prefix = "sample_" if strategy == "sampled" else ""
        key, value = tensors[prefix + "keys"], tensors[prefix + "values"]

        def slabs():
            for i in range(0, slots, 16_384):
                block = slice(i, min(slots, i + 16_384))
                n = counts[block]
                live = n > 0
                if live.any():
                    # Preserve the selected pair. No normalization of successor means.
                    yield key[block][live], value[block][live], n[live]

        bank = AggregateBank.from_means(slabs(), slots=occupied, device=device, seed=7)
        if bank.device.type == "cuda":
            torch.cuda.synchronize(bank.device)
    if len(bank) != occupied or int(bank.counts.sum()) != summary["pairs"]:
        raise RuntimeError("Reference rows or support lost during routing")
    bank.strategy = strategy
    bank.fingerprint = fingerprint
    return bank


def make_memory(args, source, device):
    output = args.out / "bank.pt"
    if args.reference_bucket:
        from huggingface_hub import HfApi

        with TemporaryDirectory(dir=args.out) as folder:
            data, meta = (
                Path(folder) / "merged.safetensors",
                Path(folder) / "summary.json",
            )
            HfApi().download_bucket_files(
                args.reference_bucket,
                [("merged.safetensors", data), ("summary.json", meta)],
                raise_on_missing_files=True,
            )
            summary = json.loads(meta.read_text(encoding="utf-8"))
            bank = load_reference(data, summary, args.slots, args.strategy, device)
        bank.save(output)
        return bank, output
    if args.bank_repo:
        from huggingface_hub import hf_hub_download

        local = hf_hub_download(args.bank_repo, "bank.pt", revision=args.bank_revision)
        bank = AggregateBank.load(local, device=device)
        if int(bank.counts.sum()) == 1_000_000_000:
            metrics = hf_hub_download(
                args.bank_repo, "metrics.json", revision=args.bank_revision
            )
            source_stats = json.loads(Path(metrics).read_text())["stats"]["bank"]
            if source_stats["strategy"] != args.strategy or source_stats["rows"] != len(
                bank
            ):
                raise ValueError("Shared bank strategy or occupancy mismatch")
            bank.strategy = args.strategy
            bank.fingerprint = source_stats["fingerprint"]
            if not 0 < len(bank) <= args.slots:
                raise ValueError("Unexpected shared aggregate bank size")
        elif len(bank) != args.slots:
            raise ValueError("Shared bank size differs from requested row count.")
        else:
            bank.strategy, bank.fingerprint = "raw", ""
        return bank, Path(local)
    bank = SentenceBank.build(
        collect_reference(source("memory")),
        slots=args.slots,
        device=device,
        seed=7,
        page_size=256,
    )
    if len(bank) != args.slots:
        raise ValueError(
            f"Only {len(bank)} valid reference pairs for {args.slots} slots"
        )
    bank.save(output)
    return bank, output


class Packed:
    """One block of full documents. All token positions use inclusive prefix events."""

    def __init__(self, part, bank, mode, device=None, learned=False):
        device = bank.device if bank is not None else device
        self.tokens = torch.as_tensor(part.tokens.astype(np.int32), device=device)
        self.starts = torch.as_tensor(part.next_starts, device=device)
        self.routes = None
        if bank is None or (learned and mode == "off"):
            self.indices = self.features = None
            return
        if learned:
            # Only the addresses and mixing coefficients can be cached. Look
            # up fresh embedding values inside each differentiable forward.
            self.routes = bank.route(part.embeddings, mode=mode)
            self.event_ids = part.sentence_ids
            return
        self.indices = torch.as_tensor(part.sentence_ids + 1, device=bank.device)
        # 0 = no completed sentence. Row t becomes visible at the closing token of t.
        self.features = F.pad(bank.lookup(part.embeddings, mode=mode), (0, 0, 1, 0))
        if bank.device.type == "cuda":
            self.features = self.features.bfloat16()

    def chunks(self, n, context):
        width = n * context
        for start in range(0, len(self.tokens) - width, width):
            stop = start + width
            x = self.tokens[start:stop].view(n, context)
            y = self.tokens[start + 1 : stop + 1].view(n, context).long()
            first = self.starts[start:stop].view(n, context)
            if self.routes is not None:
                # Events form an ordered stream interrupted by -1 at each
                # document reset. A window may begin mid-sentence. Keep the
                # previous event even when its punctuation is outside x.
                events = self.event_ids[start:stop]
                active = events[events >= 0]
                if not active.size:
                    yield x, y, None, None, first
                    continue
                lo, hi = int(active[0]), int(active[-1]) + 1
                local = np.maximum(events - lo, -1)
                indices = torch.as_tensor(local, device=x.device).view(n, context)
                yield x, y, tuple(t[lo:hi] for t in self.routes), indices, first
                continue
            indices = (
                None
                if self.indices is None
                else self.indices[start:stop].view(n, context)
            )
            yield x, y, self.features, indices, first


def stream(source, bank, args, device=None, digest=None):
    width = args.batch * args.context
    for part in source("train"):
        # Discard only the incomplete final microbatch per preprocessing block.
        packed = Packed(part, bank, args.read, device, args.learned).chunks(
            args.batch, args.context
        )
        if digest is None:
            yield from packed
            continue
        # A packed group has 'width' input IDs and one extra final target.
        # Hash exactly the consumed groups on CPU, without synchronizing CUDA.
        for i, batch in enumerate(packed):
            ids = part.tokens[i * width : (i + 1) * width + 1]
            digest.update(np.asarray(ids, dtype="<u2").tobytes())
            yield batch


def regroup(stream, factor):
    """Concatenate whole consecutive training batches, preserving packing and order."""
    if factor == 1:
        yield from stream
        return
    buf = []
    for batch in stream:
        if batch[2] is not None or batch[3] is not None:
            raise ValueError("Regrouping requires no sentence bank")
        buf.append(batch)
        if len(buf) == factor:
            yield (
                torch.cat([b[0] for b in buf]),
                torch.cat([b[1] for b in buf]),
                None,
                None,
                None,
            )
            buf.clear()


def validation_parts(source, args):
    parts = []
    got = 0
    width = args.batch * args.context
    for part in source("test"):
        got += (len(part.tokens) - 1) // width * width
        parts.append(part)
        if got >= args.val_tokens:
            return parts
    raise RuntimeError("Too few validation tokens")


@torch.no_grad()
def evaluate(model, parts, bank, args, mode, limit):
    model.eval()
    seen = 0
    device = model.word.weight.device
    totals = torch.zeros(4, device=device, dtype=torch.float64)
    for part in parts:
        for x, y, feat, ids, first in Packed(
            part, bank, mode, device, args.learned
        ).chunks(args.batch, args.context):
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                logits = model(x, feat, ids, mode=mode)
                nll = F.cross_entropy(
                    logits.flatten(0, 1), y.flatten(), reduction="none"
                )
            totals += torch.stack(
                (
                    nll.sum(),
                    (first.flatten() * nll).sum(),
                    first.sum(),
                    (logits.argmax(-1) == y).sum(),
                )
            )
            seen += x.numel()
            del logits, nll
            if seen >= limit:
                break
        if seen >= limit:
            break
    total, initial, n_first, hits = totals.tolist()
    if seen < limit or not math.isfinite(total):
        raise RuntimeError(f"Invalid evaluation result after {seen} tokens")
    model.train()
    return dict(
        mode=mode,
        n=seen,
        nll=total / seen,
        ppl=math.exp(total / seen),
        accuracy=hits / seen,
        starts=int(n_first),
        first_nll=initial / n_first if n_first else None,
    )


def fraction(step, elapsed, budget, max_steps):
    """Linear warmup, plateau, cosine cooldown to 10% in the final 35%."""
    progress = min(1.0, step / max_steps if max_steps else elapsed / max(budget, 1))
    warmup = min(
        1.0, (step + 1) / min(180, max(1, max_steps // 12) if max_steps else 180)
    )
    return warmup * (
        0.55 + 0.45 * math.cos(math.pi * max(0.0, (progress - 0.65) / 0.35))
    )


def execute(args):
    from publish import Publisher

    started = float(os.environ.get("DUAL_START", time.time()))

    def elapsed():
        return time.time() - started

    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cpu" if args.smoke else "cuda")
    if not args.smoke:
        if not torch.cuda.is_available():
            raise RuntimeError("GPU required unless --smoke")
        log(
            stage="hardware",
            name=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
        )
    no_sentence = args.arm in ("plain", "token")
    enc = CorpusEncoder(potion_dir=args.potion_dir, plain=no_sentence)

    def source(split):
        if args.smoke and args.fixture:
            # Offline integration test with real encoder and separate tiny artificial splits.
            for j in range(12):
                yield enc.encode_docs(
                    [
                        f"{split} story {j} number {i}. She saw a dog! The dog barked. "
                        "They played together. She walked home."
                        for i in range(32)
                    ]
                )
        else:
            yield from batches(
                split=split,
                encoder=enc,
                target_tokens=args.chunk,
                workers=args.workers,
                prefetch=not args.smoke,
                streaming=True,
                seed=91,
            )

    bank, path = (None, None) if no_sentence else make_memory(args, source, device)
    if bank is not None:
        log(stage="bank_ready", **bank.stats(), elapsed_s=round(elapsed(), 2))
    torch.manual_seed(args.seed)
    cfg = Config(
        context=args.context,
        token_layer=2 if args.layer2 or args.model_e else 1,
        layer_e=args.model_e,
        expert_balance=args.expert_balance,
        token=args.arm in ("token", "both"),
        sentence=not no_sentence,
        learned_rows=len(bank) if args.learned else 0,
    )
    if args.smoke:
        cfg = dataclasses.replace(
            cfg,
            width=48,
            heads=3,
            depth=8 if args.model_e else 2,
            buckets=1024,
            token_dim=12,
            expert_side=16,
            expert_dim=16,
            fast_side=16,
            fast_dim=16,
            fast_chunk=8,
        )
    if cfg.token_layer == 2:
        # Both new runs build their common parameters first, in identical order.
        with torch.device(device):
            model = Model(cfg)
    else:
        model = Model(cfg).to(device)
    multiplier = (args.micro_batch or args.batch) // args.batch
    accum = args.accum // multiplier
    stats = dict(
        dense=sum(x.numel() for x in model.dense_parameters()),
        token_table=model.slots.weight.numel() if cfg.token else 0,
        token_layer=cfg.token_layer,
        layer_e=cfg.layer_e,
        source_sha256=os.getenv("DUAL_DIGEST", ""),
        seed=args.seed,
        torch=str(torch.__version__),
        data_revision=REVISION,
        batch=args.batch * multiplier,
        accumulation=accum,
        target_steps=args.steps,
        tokens_per_step=args.batch * args.accum * args.context,
        pack_batch=args.batch,
        context=cfg.context,
        max_seconds=args.seconds,
        slot_lr=args.slot_lr,
        muon_lr=args.muon_lr,
        adam_lr=args.adam_lr,
    )
    if bank is not None:
        stats.update(bank=bank.stats(), encoder_revision=POTION_REV)
    if cfg.layer_e:
        stats.update(
            expert_table=model.expert.slots.weight.numel(),
            fast_slots=cfg.fast_side**2,
            fast_chunk=cfg.fast_chunk,
            expert_lr=args.slot_lr * 0.5,
            expert_balance=cfg.expert_balance,
        )
    if args.learned:
        stats.update(
            learned_rows=cfg.learned_rows,
            sentence_table=model.sentence_slots.weight.numel(),
        )
    report = dict(
        arm=args.arm,
        step=0,
        tokens=0,
        elapsed_s=0,
        train_nll=None,
        stats=stats,
        evaluations=[],
        history=[],
    )
    pub = Publisher(
        repo=args.repo,
        out=args.out,
        arm=args.arm,
        cfg=cfg,
        bank_path=path,
        revision=os.environ.get("DUAL_REVISION", "local"),
    )
    val = validation_parts(source, args)
    if cfg.token_layer == 2:
        stats["validation_sha256"] = hashlib.sha256(
            b"".join(
                np.asarray(
                    v.tokens[
                        : ((len(v.tokens) - 1) // (args.batch * args.context))
                        * (args.batch * args.context)
                        + 1
                    ],
                    dtype="<u2",
                ).tobytes()
                for v in val
            )
        ).hexdigest()
    digest = hashlib.sha256() if cfg.token_layer == 2 else None
    train = regroup(stream(source, bank, args, device, digest), multiplier)
    opts = build_optimizers(
        model, muon_lr=args.muon_lr, adam_lr=args.adam_lr, token_lr=args.slot_lr
    )
    row_opts = [o for o in opts if isinstance(o, RowRMS)]
    for opt in row_opts:
        opt.use_fast = args.fused_rows
    if args.graph_fast:
        from graph_fast import graph_fast

        stats["graph_fast"] = graph_fast(
            model.fast, args.batch * multiplier, cfg.context, cfg.width
        )
    if args.compile and device.type == "cuda":
        model.compile_dense(dynamic=False)
        from torch import _dynamo

        _dynamo.config.suppress_errors = True
    log(stage="ready", elapsed_s=round(elapsed(), 2), **stats)
    base = elapsed()
    budget = args.seconds - args.reserve - base
    if budget <= 0:
        raise RuntimeError("Insufficient time left after setup")
    step = tokens = 0
    next_val = args.eval_interval
    progress_at = base + 90
    checkpoint_at = base + 900
    loss_total = torch.zeros((), device=device)
    since, last_step, last_tokens = base, 0, 0
    dense = list(model.dense_parameters())
    model.train()
    step_size = args.batch * args.context * args.accum

    def assess(modes, limit):
        for mode in modes:
            result = evaluate(model, val, bank, args, mode, limit)
            result.update(step=step, tokens=tokens, elapsed_s=round(elapsed(), 2))
            log(stage="evaluation", **result)
            report["evaluations"].append(result)

    while (not args.steps or step < args.steps) and elapsed() - base < budget:
        scale = fraction(step, elapsed() - base, budget, args.steps)
        for opt in opts:
            for g in opt.param_groups:
                g["lr"] = g["initial_lr"] * scale
        model.zero_grad(set_to_none=True)
        for micro in range(accum):
            batch = next(train, None)
            if batch is None:
                log(stage="corpus_exhausted", step=step, discarded_microbatches=micro)
                break
            x, y, feat, indices, _first = batch
            if cfg.token_layer == 2 and step == 0 and micro == 0:
                stats["first_batch_sha256"] = hashlib.sha256(
                    x[: args.batch].detach().cpu().numpy().astype("<u2").tobytes()
                ).hexdigest()
                log(
                    stage="input_check",
                    validation_sha256=stats["validation_sha256"],
                    first_batch_sha256=stats["first_batch_sha256"],
                )
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                loss = model(x, feat, indices, targets=y) / accum
            loss.backward()
            loss_total.add_(loss.detach())
        if batch is None:
            model.zero_grad(set_to_none=True)
            break
        grad = torch.nn.utils.clip_grad_norm_(dense, 1.0, foreach=True)
        for opt in opts:
            opt.step()
        if step == 0 and cfg.token_layer == 2:
            stats["fused_rows"] = all(o.fast_active for o in row_opts)
            log(
                stage="optimizer",
                fused_rows=stats["fused_rows"],
                graph_fast=stats.get("graph_fast", False),
            )
        step += 1
        tokens += step_size
        done = step == args.steps or elapsed() - base >= budget
        at_decay = bool(args.steps and step == math.ceil(args.steps * 0.65))
        record = (
            step in (1, 5, 20)
            or step % 50 == 0
            or done
            or tokens >= next_val
            or at_decay
        )
        routing = (
            model.expert.update_balance(report=record) if cfg.expert_balance else {}
        )
        if record:
            if digest is not None:
                stats["training_sha256"] = digest.hexdigest()
            train_nll = loss_total.item() / (step - last_step)
            if not math.isfinite(train_nll) or not math.isfinite(grad.item()):
                raise RuntimeError(f"Unstable loss/gradient at {step}")
            t = elapsed()
            metrics = dict(
                step=step,
                tokens=tokens,
                train_nll=round(train_nll, 6),
                elapsed_s=round(t, 2),
                tokens_s=round((tokens - last_tokens) / max(1e-6, t - since)),
                grad_norm=round(grad.item(), 4),
                lr_fraction=round(scale, 6),
            )
            if cfg.layer_e:
                metrics.update(routing)
                # RowRMS allocates one second moment per row. Positive entries
                # count distinct rows that have received nonzero gradient.
                moments = opts[-1].state[model.expert.slots.weight].get("v")
                if moments is not None:
                    metrics["expert_used"] = int(moments.count_nonzero().item())
                metrics["peak_gb"] = (
                    round(torch.cuda.max_memory_allocated() / 1e9, 3)
                    if device.type == "cuda"
                    else 0
                )
            log(stage="training", **metrics)
            report["history"].append(metrics)
            report.update(metrics)
            last_tokens, last_step, since = tokens, step, t
            loss_total.zero_()
        if (
            (tokens >= next_val or step == 25 or at_decay)
            and not done
            and elapsed() - base < budget - 20
        ):
            assess(
                ["off" if no_sentence and cfg.token_layer == 1 else "next"],
                min(args.val_tokens, 131072),
            )
            if tokens >= next_val:
                next_val += args.eval_interval
        if elapsed() >= checkpoint_at and not done and elapsed() - base < budget - 120:
            if pub.checkpoint(model, report):
                checkpoint_at = elapsed() + 1200
        elif elapsed() >= progress_at and not done and elapsed() - base < budget - 30:
            if pub.progress(report):
                progress_at = elapsed() + 120
    train.close()
    if not step:
        raise RuntimeError("No training steps completed")
    report.update(step=step, tokens=tokens)
    modes = ["off"] if no_sentence else ["next", "off", "shuffled", "key", "mean"]
    if args.learned:
        modes = ["next", "off", "shuffled"]
    if cfg.token_layer == 2:
        modes = ["next", "no_fast", "no_expert", "off"] if cfg.layer_e else ["next"]
    assess(modes, args.val_tokens)
    report.update(elapsed_s=round(elapsed(), 2))
    if device.type == "cuda":
        report["peak_bytes"] = torch.cuda.max_memory_allocated()
    pub.checkpoint(model, report, final=True)
    log(stage="finished", tokens=tokens, elapsed_s=round(elapsed(), 2))


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--arm", choices=["plain", "token", "sentence", "both"], required=True
    )
    p.add_argument("--out", type=Path, default=Path("result"))
    p.add_argument(
        "--layer2", action="store_true", help="Inject token memory before block 2"
    )
    p.add_argument(
        "--model-e",
        action="store_true",
        help="Layer-2 token memory, shared experts and fast document memory",
    )
    p.add_argument(
        "--repo", help="Pre-created Hugging Face model repo. Omit for local only."
    )
    p.add_argument("--read", choices=["next", "mean"], default="next")
    p.add_argument(
        "--learned",
        action="store_true",
        help="Train sparse sentence values at fixed addresses instead of reading successors",
    )
    reference = p.add_mutually_exclusive_group()
    reference.add_argument("--bank-repo")
    reference.add_argument(
        "--reference-bucket", help="HF bucket with final merged reference"
    )
    p.add_argument("--strategy", choices=["mean", "sampled"], default="mean")
    p.add_argument("--bank-revision")
    p.add_argument("--potion-dir")
    p.add_argument("--seconds", type=int, default=7200)
    p.add_argument("--reserve", type=int, default=360)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument(
        "--micro-batch",
        type=int,
        default=0,
        help="Merge consecutive packed batches for training only",
    )
    p.add_argument("--fused-rows", action="store_true")
    p.add_argument("--graph-fast", action="store_true")
    p.add_argument(
        "--expert-balance",
        type=float,
        default=0.0,
        help="Model E only. Marginal router bias update rate per optimizer step.",
    )
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--slots", type=int, default=2_500_000)
    p.add_argument("--val-tokens", type=int, default=1048576)
    p.add_argument("--eval-interval", type=int, default=768 * 131072)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--chunk", type=int, default=524288)
    p.add_argument("--context", type=int, default=1024)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--slot-lr", type=float, default=0.003)
    p.add_argument("--muon-lr", type=float, default=0.012)
    p.add_argument("--adam-lr", type=float, default=0.003)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--fixture", action="store_true")
    a = p.parse_args(argv)
    if a.graph_fast and not a.model_e:
        p.error("--graph-fast requires --model-e")
    if not 0 <= a.expert_balance <= 1 or (a.expert_balance and not a.model_e):
        p.error("--expert-balance requires --model-e and a rate in [0,1]")
    if a.steps < 0 or a.micro_batch < 0:
        p.error("Expected nonnegative step count and microbatch")
    if (a.layer2 or a.model_e) and a.arm != "token":
        p.error("--layer2 and --model-e require --arm token")
    if a.learned and (a.read != "next" or a.strategy != "mean"):
        p.error("Learned values use --strategy mean and --read next")
    if a.arm in ("plain", "token") and (
        a.bank_repo
        or a.reference_bucket
        or a.read != "next"
        or a.strategy != "mean"
        or a.learned
    ):
        p.error("This arm does not accept a sentence memory")
    if a.smoke:
        if a.repo or a.bank_repo or a.reference_bucket:
            p.error("Smoke tests are local only")
        a.chunk, a.slots, a.batch, a.context, a.accum, a.val_tokens, a.workers = (
            4096,
            128,
            2,
            32,
            1,
            256,
            0,
        )
        a.steps = a.steps or 3
    if a.fixture and not a.smoke:
        p.error("--fixture requires --smoke")
    if a.micro_batch and (
        a.batch <= 0
        or a.micro_batch % a.batch
        or a.batch * a.accum % a.micro_batch
        or not (a.layer2 or a.model_e)
    ):
        p.error(
            "Microbatch must combine whole packed groups and divide the optimizer batch"
        )
    if (
        min(
            a.slots, a.val_tokens, a.batch, a.accum, a.context, a.chunk, a.eval_interval
        )
        < 1
    ):
        p.error("Expected positive batch, memory, validation and sequence dimensions.")
    return a


if __name__ == "__main__":
    execute(parse())
