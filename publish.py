"""One-writer inference snapshots. Only explicit public artifacts can leave disk.

Call checkpoint(..., final=True) at training end. Periodic calls copy parameters
before returning, then serialize and transfer in a background worker. While it
is busy, additional periodic requests are dropped instead of stacking copies.
"""

import json
import math
import os
import re
import shutil
import tempfile
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from numbers import Integral, Real
from pathlib import Path

import torch
from bank import SentenceBank
from network import Config
from safetensors.torch import save_file

_WEIGHTS = ("model.safetensors", "config.json", "metrics.json", "README.md")
_FILES = {*_WEIGHTS, "bank.pt"}
_STEP = {
    "step",
    "tokens",
    "elapsed_s",
    "train_nll",
    "tokens_s",
    "grad_norm",
    "lr_fraction",
    "expert_used",
    "peak_gb",
} | {
    f"expert{layer}_{key}"
    for layer in (4, 8)
    for key in ("rows", "effective", "row_effective", "col_effective", "peak_share")
}
_STATS = {
    "dense",
    "token_table",
    "sentence_table",
    "learned_rows",
    "seed",
    "batch",
    "accumulation",
    "context",
    "max_seconds",
    "slot_lr",
    "adam_lr",
    "muon_lr",
    "token_layer",
    "layer_e",
    "expert_table",
    "fast_slots",
    "fast_chunk",
    "expert_lr",
    "expert_balance",
    "target_steps",
    "tokens_per_step",
    "pack_batch",
    "graph_fast",
    "fused_rows",
}
_BANK = {
    "rows",
    "dim",
    "pages",
    "page_size",
    "bytes",
    "transitions",
    "nonempty",
    "support_min",
    "support_median",
    "support_max",
}
_EVAL = {
    "step",
    "tokens",
    "elapsed_s",
    "n",
    "nll",
    "ppl",
    "accuracy",
    "starts",
    "first_nll",
}


def _numbers(record, names):
    """No arbitrary keys, strings, tensor values, environment or object reprs."""
    clean = {}
    for key in names.intersection(record):
        value = record[key]
        if isinstance(value, Integral):
            clean[key] = int(value)
        elif isinstance(value, Real) and math.isfinite(value):
            clean[key] = float(value)
        else:
            clean[key] = None
    return clean


def _metrics(metrics, arm):
    info = _numbers(metrics, _STEP | {"peak_bytes"})
    info["arm"] = arm
    stats = metrics.get("stats", {})
    info["stats"] = _numbers(stats, _STATS)
    if "bank" in stats and arm in {"sentence", "both"}:
        info["stats"]["bank"] = _numbers(stats["bank"], _BANK)
        bank = stats["bank"]
        if bank.get("strategy") in ("mean", "sampled"):
            info["stats"]["bank"]["strategy"] = bank["strategy"]
        if re.fullmatch(r"[a-f0-9]{64}", bank.get("fingerprint") or ""):
            info["stats"]["bank"]["fingerprint"] = bank["fingerprint"]
    for name in ("data_revision", "encoder_revision"):
        if re.fullmatch(r"[a-f0-9]{40}", stats.get(name) or ""):
            info["stats"][name] = stats[name]
    for name in (
        "validation_sha256",
        "first_batch_sha256",
        "source_sha256",
        "training_sha256",
    ):
        if re.fullmatch(r"[a-f0-9]{64}", stats.get(name) or ""):
            info["stats"][name] = stats[name]
    if re.fullmatch(
        r"[0-9]+(\.[0-9]+){1,3}(\+(cpu|cu[0-9]+|rocm[0-9.]+))?",
        stats.get("torch") or "",
    ):
        info["stats"]["torch"] = stats["torch"]
    info["evaluations"] = []
    for row in metrics.get("evaluations", []):
        entry = _numbers(row, _EVAL)
        if row.get("mode") in (
            "next",
            "off",
            "shuffled",
            "key",
            "mean",
            "no_fast",
            "no_expert",
        ) or (arm == "plain" and row.get("mode") == "plain"):
            entry["mode"] = row["mode"]
        info["evaluations"].append(entry)
    info["history"] = [_numbers(row, _STEP) for row in metrics.get("history", [])]
    return info


def _write_json(path, data):
    path.write_text(
        json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _retry(operation):
    # Hub exceptions can contain HTTP details. Never interpolate or chain them.
    for delay in (0, 1, 4):
        if delay:
            time.sleep(delay)
        try:
            return operation()
        except Exception:  # noqa: BLE001 - handle different Hub transports without leaking messages
            continue
    raise RuntimeError(
        "Hugging Face model publication failed after three attempts."
    ) from None


def _validate_bank(path, dim):
    # Read tensor descriptors without loading another multi-GB bank into RAM.
    state = torch.load(path, weights_only=True, mmap=True, map_location="meta")
    if (
        set(state) != {"format", "seed", "page_size", "tensors"}
        or state["format"] != 1
        or type(state["seed"]) is not int
        or type(state["page_size"]) is not int
    ):
        raise ValueError("Unexpected sentence bank format")
    data = state["tensors"]
    if (
        set(data) != set(SentenceBank._fields)
        or not all(isinstance(t, torch.Tensor) for t in data.values())
        or data["keys"].shape != data["values"].shape
        or data["keys"].ndim != 2
        or data["keys"].size(1) != dim
    ):
        raise ValueError("Unexpected sentence bank tensors")
    return len(data["keys"])


class Publisher:
    """Publish to the main branch of an existing public Hub model, or disk only."""

    def __init__(
        self,
        repo: str | None,
        out: Path,
        arm: str,
        cfg: Config,
        bank_path: Path | None,
        revision: str,
    ):
        if (
            arm not in {"sentence", "both", "plain", "token"}
            or cfg.sentence != (arm in {"sentence", "both"})
            or cfg.token != (arm in {"token", "both"})
            or cfg.sentence != (bank_path is not None)
        ):
            raise ValueError("Arm and model memory switches differ")
        self.config = asdict(cfg)
        if not all(
            type(v) in (int, bool)
            or (k == "expert_balance" and type(v) is float and 0 <= v <= 1)
            for k, v in self.config.items()
        ):
            raise ValueError("Expected numeric model configuration")
        if repo is not None and (
            not re.fullmatch(r"[\w.-]+/[\w.-]+", repo, re.ASCII)
            or "hf_" in repo.lower()
        ):
            raise ValueError("An owner/model ID is required")
        self.repo = repo
        self.arm = arm
        self.revision = (
            revision if re.fullmatch(r"[a-f0-9]{7,64}", revision or "") else "main"
        )
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="publish")
        self._pending = None
        self._committed_bank = False
        self._closed = False
        self.rows = 0
        if cfg.sentence:
            bank_path = Path(bank_path)
            self.rows = _validate_bank(bank_path, cfg.sentence_dim)
            if cfg.learned_rows and cfg.learned_rows != self.rows:
                raise ValueError("Address count and learned sentence table differ")
            target = self.out / "bank.pt"
            if target.is_symlink() or bank_path.resolve() != target.resolve():
                with tempfile.TemporaryDirectory(dir=self.out) as temp:
                    fresh = Path(temp) / "bank.pt"
                    shutil.copyfile(bank_path, fresh)
                    os.replace(fresh, target)
        if self.repo:
            from huggingface_hub import HfApi

            self._api = HfApi(endpoint="https://huggingface.co")
            if cfg.sentence:
                self._pending = self._pool.submit(self._bank_once)

    def _commit(self, files, message):
        from huggingface_hub import CommitOperationAdd

        if not set(files).issubset(_FILES if self.config["sentence"] else _WEIGHTS):
            raise ValueError("Unexpected publication file")
        paths = {f: self.out / f for f in files}
        if any(p.is_symlink() or not p.is_file() for p in paths.values()):
            raise ValueError("Missing or linked publication file")

        def upload():
            # A public, existing model only. No repo creation, deletion, or visibility changes.
            info = self._api.model_info(self.repo)
            if info.private is not False or info.id.lower() != self.repo.lower():
                raise ValueError("Destination is not the expected public model")
            ops = [
                CommitOperationAdd(path_in_repo=name, path_or_fileobj=path)
                for name, path in paths.items()
            ]
            self._api.create_commit(
                repo_id=self.repo,
                repo_type="model",
                operations=ops,
                commit_message=message,
                revision="main",
            )

        _retry(upload)

    def _bank_once(self):
        if self.config["sentence"] and self.repo and not self._committed_bank:
            self._commit(("bank.pt",), "Add frozen sentence memory")
            self._committed_bank = True

    def _card(self, stats, final):
        cfg = self.config
        title = "Token and sentence memory" if cfg["token"] else "Sentence memory"
        token = (
            f"Signed bigram and trigram lookups use {cfg['buckets']:,} trainable rows "
            f"per order, each {cfg['token_dim']} values wide."
            if cfg["token"]
            else "The token memory is disabled in this arm."
        )
        phase = "Final" if final else "Intermediate"
        bank = stats.get("stats", {}).get("bank", {})
        strategy = bank.get("strategy")
        kind = {"mean": "Mean pairs", "sampled": "Sampled pairs"}.get(
            strategy, "Individual pairs"
        )
        details = ""
        if strategy in ("mean", "sampled"):
            details = (
                f"The reference corpus contains {bank['transitions']:,} within-document transitions "
                "from the FineWeb-Edu 350BT sample. Product quantization groups the completed "
                "sentences into up to 2,500,000 cells. "
                + (
                    "Each occupied cell stores the normalized mean address and the mean of the next-sentence embeddings."
                    if strategy == "mean"
                    else "Each occupied cell stores a uniformly sampled address with its own observed successor."
                )
            )
        step = stats.get("step")
        tokens = stats.get("tokens")
        progress = (
            f" at step {step:,} after {tokens:,} tokens"
            if isinstance(step, int) and isinstance(tokens, int)
            else ""
        )
        if self.arm in {"plain", "token"}:
            title = "Plain Transformer baseline"
            description = (
                "Both token and sentence memory are disabled\n"
                "throughout training and generation. This provides a baseline for measuring\n"
                "the effect of training with memory."
            )
            extra = ""
            if self.arm == "token":
                title = "Token memory only"
                elements = (2 * cfg["buckets"] + 1) * cfg["token_dim"]
                description = (
                    f"{token}\n"
                    f"Including the reserved padding row, this table contains {elements:,} BF16 values\n"
                    f"({2 * elements:,} bytes) inside `model.safetensors`. Sentence memory is disabled\n"
                    "throughout training and generation. Evaluation mode `off` leaves the token table active."
                )
                extra = " --mode off"
                if cfg["token_layer"] == 2:
                    title = "Token memory at layer 2"
                    description += "\nThe gate reads the contextual states after block 1, just before block 2."
                    extra = ""
                if cfg["layer_e"]:
                    title = "Model E with token memory at layer 2"
                    description += (
                        f"\nBlocks 4 and 8 read a shared table of {cfg['expert_side'] ** 2:,} one-neuron "
                        "experts through independent product-key routers. Each reads eight rows per token. "
                        f"Before block 7, a fast-weight memory with {cfg['fast_side'] ** 2:,} slots "
                        f"updates after each {cfg['fast_chunk']}-token chunk. Its writes are local to the "
                        "current window and reset at document boundaries. Both memories learn from "
                        "FineWeb-Edu with no external knowledge bank.\n\n"
                        "Use `next` for the full model, `no_fast` or `no_expert` to skip one branch "
                        "and `off` to skip both while keeping token memory active."
                    )
            settings = stats.get("stats", {})
            if cfg.get("expert_balance"):
                description += (
                    f"\n\nThis variant uses separate row and column selection biases for each reader. "
                    f"After each training step, observed subkey loads adjust the biases at rate {cfg['expert_balance']}. "
                    "At inference the biases are frozen. Selected experts mix using their original scores."
                )
            target = settings.get("target_steps")
            if cfg["token_layer"] == 2 and target:
                total = target * settings["tokens_per_step"]
                description += (
                    f"\n\nTraining targets {target:,} identical optimizer steps ({total:,} tokens) "
                    "in both arms. Learning rate decay starts at 65% of the token target. "
                    "The two-hour budget is a safety limit. "
                    "The earlier time-scheduled trials stopped before their first weight upload."
                )
            return f"""---
language:
- en
datasets:
- HuggingFaceFW/fineweb-edu
tags:
- causal-lm
- pytorch
---

# DualEngram · {title}

{phase} research checkpoint{progress}. This model learns next-token prediction
on [FineWeb-Edu sample-10BT](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu).
It uses {cfg["depth"]} Transformer blocks, width {cfg["width"]}, a {cfg["context"]}-token
context and GPT-2 tokenization. {description}

## Run a short continuation

Install the dependencies from the [training code](https://github.com/MichelNivard/DualEngram/tree/{self.revision}).
The generation script needs only `config.json` and `model.safetensors` from this repository.

```bash
python generate.py --model {self.repo or "."} --prompt "The rain had stopped." --max-new-tokens 40{extra}
```

## Evaluation and limitations

Compare [training metrics](./metrics.json) at matched token counts across the
[experiment collection](https://huggingface.co/collections/MichelNivard/dualengram-100m).
During training the metrics can advance beyond the most recent weights.
This experimental base model has no instruction tuning. It can repeat
training text, reproduce biases or invent facts.
"""
        description = (
            "a completed sentence as the address and its successor in the same reference\n"
            "document as the value. The model retrieves an approximate nearest-neighbor\n"
            "mixture and gates the centered vector into its hidden states."
        )
        if cfg["learned_rows"]:
            kind = "Learned values"
            description = (
                "each completed sentence for a cosine search over fixed addresses. "
                "Eight retrieved indices select trainable vectors. Their softmax-weighted "
                "mixture goes through a gate after the first Transformer block."
            )
            details = (
                "This model reuses the mean bank's address index. It ignores the stored successor "
                "embeddings during both training and generation. "
                f"The {cfg['learned_rows']:,} active rows each have {cfg['sentence_dim']} "
                "BF16 coordinates in model.safetensors, plus one reserved padding row. "
                "The vectors start at zero and receive sparse RowRMS updates from the language model loss. "
                "Mode next reads the learned vectors, off bypasses them and shuffled permutes them."
            )
        return f"""---
language:
- en
datasets:
- HuggingFaceFW/fineweb-edu
tags:
- causal-lm
- pytorch
- retrieval
---

# DualEngram · {title} · {kind}

{phase} research checkpoint{progress}. This small autoregressive model is trained
for next-token prediction on [FineWeb-Edu sample-10BT](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu).
It has {cfg["depth"]} Transformer blocks, width {cfg["width"]}, a {cfg["context"]}-token
context and GPT-2 tokenization. {token}

The frozen bank holds {self.rows:,} pairs from a separate document split. {details}
[Model2Vec Potion](https://huggingface.co/minishlab/potion-base-8M) encodes
{description} Punctuation
in an observed token closes a sentence, which can also split abbreviations.

## Run a short continuation

Install the dependencies from the [training code](https://github.com/MichelNivard/DualEngram/tree/{self.revision}).
In the directory containing the generation script, run

```bash
python generate.py --model {self.repo or "."} --prompt "The rain had stopped." --max-new-tokens 40
```

Add `--mode off` to skip sentence retrieval, or `--mode shuffled` to permute the
value vectors. The custom loader reads `model.safetensors`, `config.json`
and a tensor-only `bank.pt`. The bank is several gigabytes at full scale.
Use `--revision` with a Hub commit ID to reproduce an earlier checkpoint.

## Evaluation and limitations

[Training metrics](./metrics.json) may advance beyond the most recent weights
during training. Compare matched token counts across the
[experiment collection](https://huggingface.co/collections/MichelNivard/dualengram-100m).
The model is a research prototype for text completion. It has no instruction
tuning and can repeat training text, reproduce biases or invent facts.
"""

    def _write(self, params, stats, final):
        files = _WEIGHTS if params is not None else ("metrics.json",)
        with tempfile.TemporaryDirectory(dir=self.out) as temp:
            stage = Path(temp)
            _write_json(stage / "metrics.json", stats)
            if params is not None:
                _write_json(stage / "config.json", self.config)
                (stage / "README.md").write_text(
                    self._card(stats, final), encoding="utf-8"
                )
                save_file(params, stage / "model.safetensors")
                params.clear()
            for name in files:
                os.replace(stage / name, self.out / name)
        if self.repo:
            self._bank_once()
            if final:
                message = "Publish final inference checkpoint"
            elif files == _WEIGHTS:
                message = "Publish intermediate inference checkpoint"
            else:
                message = "Update aggregate training metrics"
            self._commit(files, message)

    def _ready(self, wait=False):
        if self._closed:
            raise RuntimeError("Publisher has already finalized")
        if self._pending is not None:
            if not wait and not self._pending.done():
                return False
            try:
                self._pending.result()
            except Exception:  # noqa: BLE001 - periodic failures must not stop training
                warnings.warn(
                    "Background publication failed. The next snapshot will retry."
                )
            self._pending = None
        return True

    def progress(self, metrics: dict):
        """Asynchronously publish numeric aggregates only. Return False if busy."""
        if not self._ready():
            return False
        self._pending = self._pool.submit(
            self._write, None, _metrics(metrics, self.arm), False
        )
        return True

    @torch.no_grad()
    def checkpoint(self, model, metrics: dict, final=False):
        """Return True when accepted. A successful final call guarantees completion."""
        if not self._ready(wait=final):
            return False
        # CPU models must also copy. A detached view would change during training.
        params = {
            name: tensor.detach().to(
                device="cpu", copy=True, memory_format=torch.contiguous_format
            )
            for name, tensor in model.state_dict().items()
        }
        stats = _metrics(metrics, self.arm)
        if self.config["token_layer"] == 2:
            stats["final"] = bool(final)
        if final:
            self._closed = True
            self._pool.shutdown(wait=True)
            self._write(params, stats, True)
        else:
            self._pending = self._pool.submit(self._write, params, stats, False)
        return True
