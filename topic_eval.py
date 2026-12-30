"""One matched-sampling pass over 48 held-out prompts per final checkpoint.

First run topic_prompts.py to create topic-input.npz. Then run
python topic_eval.py --model plain and repeat with the other model names.
Each invocation saves numeric diagnostics only. By default weights are taken
from the immutable Hub revisions in checkpoints.json beside this script.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from adjacent import measure
from cached_generation import generate_batch
from corpus import CorpusEncoder
from eight import NAMES, REPOS
from generate import load_model
from topic_prompts import verify
from topic_score import TopicScorer, numeric

SEED = 7919
TEMPERATURE = 0.8
TOP_K = 40


def evaluate(
    model, bank, prompts, reference, encoder, seed=SEED, block=48, mode="next"
):
    # Fix the same inverse-CDF draws by prompt and position even after EOT.
    sampler = torch.Generator(device="cpu").manual_seed(seed)
    uniforms = torch.rand(reference.shape, generator=sampler, dtype=torch.float64)
    outputs = []
    for pos in range(0, len(prompts), block):
        part = slice(pos, pos + block)
        outputs.append(
            generate_batch(
                model,
                bank,
                torch.as_tensor(prompts[part]),
                max_new_tokens=reference.shape[1],
                mode=mode,
                encoder=encoder,
                temperature=TEMPERATURE,
                top_k=TOP_K,
                uniforms=uniforms[part],
            )
            .cpu()
            .numpy()
        )
    generated = np.concatenate(outputs)
    if generated.shape != reference.shape:
        raise ValueError("Unexpected continuation shape")
    scorer = TopicScorer(prompts, encoder)
    return {
        "sample_sha256": hashlib.sha256(generated.astype("<i8").tobytes()).hexdigest(),
        "generated": numeric(scorer.score(generated)),
        "reference": numeric(scorer.score(reference)),
        "adjacent": measure(prompts, generated, encoder),
        "natural": measure(prompts, reference, encoder),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=NAMES, required=True)
    parser.add_argument("--prompts", type=Path, default=Path("topic-input.npz"))
    parser.add_argument("--out", type=Path, default=Path("topic"))
    parser.add_argument(
        "--local",
        type=Path,
        help="Local directory with pinned weights, config and any bank",
    )
    parser.add_argument(
        "--revision", help="Use this snapshot instead of checkpoints.json"
    )
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--mode", choices=("next", "off"), default="next")
    args = parser.parse_args()
    if args.batch < 1 or args.threads < 1:
        parser.error("Use positive batch size and thread count")
    inputs = verify(args.prompts)
    with np.load(args.prompts, allow_pickle=False) as data:
        prompts, reference = data["prompts"], data["reference"]
    torch.set_num_threads(args.threads)
    name = args.model
    revision = args.revision
    if not revision:
        revision = json.loads(Path(__file__).with_name("checkpoints.json").read_text())[
            name
        ]["revision"]
    path = args.local or REPOS[name]
    if args.local and not (args.local / "config.json").is_file():
        parser.error("Missing local model config")
    model, bank = load_model(path, device="cpu", revision=revision, mode=args.mode)
    expected = (
        name not in ("token", "plain"),
        name == "token" or name.endswith("-both"),
        name.startswith("learned"),
    )
    if (model.cfg.sentence, model.cfg.token, model.cfg.learned_rows > 0) != expected:
        raise ValueError("Model configuration and arm differ")
    encoder = CorpusEncoder()
    print(name, revision, "loaded", flush=True)
    started = time.monotonic()
    report = evaluate(
        model, bank, prompts, reference, encoder, block=args.batch, mode=args.mode
    )
    report.update(
        name=name,
        repo=REPOS[name],
        revision=revision,
        panel_sha256=inputs,
        seed=SEED,
        temperature=TEMPERATURE,
        top_k=TOP_K,
        mode=args.mode,
        batch=args.batch,
        threads=args.threads,
    )
    args.out.mkdir(exist_ok=True, parents=True)
    dest = args.out / (name + ("-off" if args.mode == "off" else "") + ".json")
    temporary = dest.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(dest)
    print(
        name, "evaluated", round(time.monotonic() - started, 1), "seconds", flush=True
    )


if __name__ == "__main__":
    main()
