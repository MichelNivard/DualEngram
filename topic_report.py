"""Report the 48-prompt topic test from local topic_eval files or published scores.

python topic_report.py --local topics-final --out results
python topic_report.py --data results/topic-data.json --out reproduced
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from eight import LABELS, NAMES, REPOS
from topic_score import METRICS, numeric, paired, summarize

SENTENCE = tuple(name for name in NAMES if name not in ("plain", "token"))
RUNS = (*NAMES, *(f"{name}-off" for name in SENTENCE))
WINDOWS = ("1-64", "65-128", "129-192", "193-256")
SETTINGS = ("seed", "temperature", "top_k")
LABEL = {"human": "Human reference", **LABELS}


def _scores(source):
    scores = numeric(source)
    alive = np.asarray(scores["survival"], dtype=float)
    if alive.shape != (48, 4) or not np.isin(alive, [0, 1]).all() or (np.diff(alive) > 0).any():
        raise ValueError("Expected 48 prompts and four consecutive survival flags")
    for key in METRICS:
        if key != "survival" and not np.array_equal(
            np.isfinite(np.asarray(scores[key], dtype=float)), alive
        ):
            raise ValueError(f"{key} observations disagree with EOS survival")
    return scores


def _bundle(source):
    """Only keep the numeric score arrays and public sampling settings."""
    settings = {k: source[k] for k in SETTINGS}
    if not all(type(v) in (float, int) and np.isfinite(v) for v in settings.values()):
        raise ValueError("Invalid sampling settings")
    raw = source["scores"]
    scores = {name: _scores(raw[name]) for name in ("human", *RUNS) if name in raw}
    if "human" not in scores or not np.all(scores["human"]["survival"]):
        raise ValueError("Expected complete held-out reference continuations")
    if not any(name in scores for name in NAMES):
        raise ValueError("No normal generations available")
    if any(f"{name}-off" in scores and name not in scores for name in SENTENCE):
        raise ValueError("Missing normal read for a disabled memory run")
    return {**settings, "scores": scores}


def read(local):
    """Align the same prompt panel and sampling stream, checking on/off weights."""
    scores, revisions = {}, {}
    first = None
    for run in RUNS:
        path = Path(local) / f"{run}.json"
        if not path.is_file():
            continue
        row = json.loads(path.read_text(encoding="utf-8"))
        name = run.removesuffix("-off")
        modes = (
            ("next", "off") if name not in SENTENCE else (("next",) if name == run else ("off",))
        )
        if row["name"] != name or row["mode"] not in modes or row["repo"] != REPOS[name]:
            raise ValueError(f"Incorrect model or read mode in {path.name}")
        if revisions.setdefault(name, row["revision"]) != row["revision"]:
            raise ValueError(f"Different model revisions for {name}")
        if first is None:
            first = row
            scores["human"] = _scores(row["reference"])
        else:
            for field in ("panel_sha256", *SETTINGS):
                if row[field] != first[field]:
                    raise ValueError(f"Unmatched {field} in {path.name}")
            ref = _scores(row["reference"])
            for key in METRICS:
                if not np.allclose(scores["human"][key], ref[key], rtol=1e-6, atol=1e-8):
                    raise ValueError(f"Different human reference scores in {path.name}")
        scores[run] = row["generated"]
    if first is None:
        raise ValueError("No topic_eval records found")
    return _bundle({**{k: first[k] for k in SETTINGS}, "scores": scores})


def analyze(data):
    """Compute each contrast within prompt before estimating changes and intervals."""
    scores = data["scores"]
    results = {("level", name, ""): summarize(values) for name, values in scores.items()}
    for name in NAMES:
        if name not in scores:
            continue
        control = "token" if name.endswith("-both") else "plain"
        for kind, other in (("control", control), ("on_off", name + "-off"), ("human", "human")):
            if other in scores and other != name:
                results[kind, name, other] = paired(scores[name], scores[other])
    return results


def _csv(path, results):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ("comparison", "model", "reference", "metric", "window", "n", "mean", "lo", "hi")
        )
        for key, metrics in results.items():
            for metric, series in metrics.items():
                points = dict(zip(WINDOWS, series["blocks"]))
                points.update(early_matched=series["early_matched"], change=series["change"])
                for window, est in points.items():
                    writer.writerow(
                        (*key, metric, window, est["n"], est["mean"], est["lo"], est["hi"])
                    )


def _fmt(est, spec=".4f"):
    return "—" if est["mean"] is None else format(est["mean"], spec)


def _interval(est, signed=True):
    score = _fmt(est, "+.4f" if signed else ".4f")
    if est["lo"] is None:
        return score
    return f"{score} [{est['lo']:.4f}, {est['hi']:.4f}]"


def _contrasts(results, kind):
    rows = [(name, ref, r["clean_margin"]) for (k, name, ref), r in results.items() if k == kind]
    if not rows:
        return ["No paired results available yet."]
    changes = [
        r["change"] for name, _, r in rows if name in SENTENCE and r["change"]["lo"] is not None
    ]
    lines = []
    if changes:
        higher = sum(x["lo"] > 0 for x in changes)
        lower = sum(x["hi"] < 0 for x in changes)
        uncertain = len(changes) - higher - lower
        if uncertain == len(changes):
            lines.append(
                "Every available interval for the effect of sentence memory on change includes "
                "zero. These prompts leave the direction of that effect uncertain."
            )
        else:
            lines.append(
                f"Of the {len(changes)} intervals for the change in prompt specificity, "
                f"{higher} fell above zero, {lower} fell below and {uncertain} included zero. "
                "An interval spanning zero leaves the direction uncertain."
            )
        lines.append("")
    lines += [
        "| Model | Compared with | Pairs | Early gap | Late gap [95% CI] | Change gap [95% CI] |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for name, ref, series in rows:
        other = LABEL.get(ref, "Same model off")
        lines.append(
            f"| {LABEL[name]} | {other} | {series['change']['n']} | "
            f"{_fmt(series['early_matched'], '+.4f')} | {_interval(series['blocks'][-1])} | "
            f"{_interval(series['change'])} |"
        )
    return lines


def markdown(data, results):
    levels = {
        name: r for (kind, name, _), r in results.items() if kind == "level" and name in LABEL
    }
    n_off = sum(k == "on_off" for k, _, _ in results)
    lines = [
        "# Does sentence memory keep a continuation on topic?",
        "",
        (
            f"These results cover {len(levels) - 1} of 8 models and {n_off} of 6 memory-off runs. "
            "Each model continued the same 48 held-out FineWeb-Edu openings. "
            "Early means tokens 1–64 of the continuation. Late means tokens 193–256."
        ),
        "",
        "## Change in prompt-specific vocabulary",
        "",
        (
            "The primary score measures how much more a block shares words with its own prompt "
            "than with the other 47 prompts. It discounts common words and removes copied or "
            "repeated four-token spans. A higher score means a closer link to the original prompt."
        ),
        "",
        (
            "Change is late minus early. Each gap is the row model minus its control on prompts "
            "where both reached 256 tokens. A positive change gap means the score rose more or "
            "fell less. Check the late gap too, since a model that starts low can lose less."
        ),
        "",
        (
            "Sentence-only models use Plain as their control. Models with both memories use "
            "Token only as their control."
        ),
        "",
        *_contrasts(results, "control"),
        "",
        "## Early and late scores",
        "",
        (
            "The human reference is the next 256 tokens of each source document. The panel "
            "required that much text, so all human continuations reach the end. Each row uses "
            "its own completed continuations. Different completion rates can change which "
            "prompts contribute to each row."
        ),
        "",
        "| Source | Reached 256 | Early | Late [95% CI] | Change [95% CI] |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, row in levels.items():
        s = row["clean_margin"]
        lines.append(
            f"| {LABEL[name]} | {s['change']['n']}/48 ({_fmt(row['survival']['blocks'][-1], '.1%')}) | "
            f"{_fmt(s['early_matched'])} | {_interval(s['blocks'][-1], False)} | {_interval(s['change'])} |"
        )
    if n_off:
        lines += [
            "",
            "## Switching off sentence reads at generation time",
            "",
            (
                "These paired gaps subtract the score with sentence reads disabled from the score "
                "with reads enabled in the same checkpoint. Token memory stays active in dual models."
            ),
            "",
            *_contrasts(results, "on_off"),
        ]
    lines += [
        "",
        "## Meaning, repetition and copying",
        "",
        (
            "The secondary score uses Potion embeddings. The margin is cosine similarity to the "
            "correct prompt minus the mean similarity to the other prompts. Top 1 is the share of "
            "blocks that rank their own prompt first, with ties split evenly. Chance is 2.1%. "
            "These measures can reward copying, and Potion also supplies the models’ sentence addresses."
        ),
        "",
        (
            "Repeat and copy are shares of late four-token sequences found earlier in the "
            "continuation or in the prompt, respectively. All columns use completed continuations."
        ),
        "",
        "| Source | Early margin | Late margin | Early top 1 | Late top 1 | Late repeat | Late copy |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in levels.items():
        margins = row["margin"]
        rates = [
            row["top1"]["early_matched"],
            *(row[k]["blocks"][-1] for k in ("top1", "repeat4", "copy4")),
        ]
        lines.append(
            f"| {LABEL[name]} | {_fmt(margins['early_matched'])} | {_fmt(margins['blocks'][-1])} | "
            + " | ".join(_fmt(rate, ".1%") for rate in rates)
            + " |"
        )
    lines += [
        "",
        "## How to read the test",
        "",
        (
            "Each prompt has a start marker and 127 GPT-2 tokens. We sampled one continuation per "
            f"prompt with seed {data['seed']}, temperature {data['temperature']} and top {data['top_k']}. "
            "Models share the same random draws at each position. An end marker censors any "
            "incomplete block."
        ),
        "",
        (
            "The primary metric uses binary word TF-IDF fitted only on the prompts. It subtracts "
            "the mean distractor cosine from the correct cosine and keeps the original block norm "
            "after masking copied and repeated spans. It is independent of the Potion encoder. "
            "Paraphrasing can reduce word overlap even when the subject stays the same."
        ),
        "",
        (
            "The 95% intervals resample prompts 4,096 times with paired differences computed first. "
            "They describe uncertainty across these prompts for one seed and fixed checkpoints. "
            "They have no correction for multiple comparisons. This test cannot establish writing "
            "quality or consistency across training runs."
        ),
        "",
        (
            "[All four blocks and paired estimates](topic-summary.csv) include model-minus-human "
            "differences. [Numeric scores](topic-data.json) reproduce the tables without prompt text."
        ),
    ]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--local", type=Path, default=Path("topics-final"))
    source.add_argument("--data", type=Path, help="Rebuild from the numerical topic-data.json")
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    data = (
        read(args.local)
        if args.data is None
        else _bundle(json.loads(args.data.read_text(encoding="utf-8")))
    )
    results = analyze(data)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "topic-data.json").write_text(
        json.dumps(data, allow_nan=False) + "\n", encoding="utf-8"
    )
    (args.out / "TOPIC.md").write_text(markdown(data, results), encoding="utf-8")
    _csv(args.out / "topic-summary.csv", results)


if __name__ == "__main__":
    main()
