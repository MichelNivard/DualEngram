"""Report calibration of two adjacent sentence transitions per held-out prompt."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from adjacent import compare
from eight import LABELS, NAMES


def load(local):
    """Keep the original prompt ordering and verify the common human panel."""
    panel, records, base = {}, {}, None
    for name in NAMES:
        source = json.loads((local / (name + ".json")).read_text())
        desc = tuple(
            source[k] for k in ("panel_sha256", "seed", "temperature", "top_k", "mode")
        )
        if source["name"] != name or desc[-1] != "next":
            raise ValueError(f"Incorrect condition in {name}")
        if base is None:
            base = desc
            panel["human"] = source["natural"]
        elif base != desc or not np.allclose(
            np.array(source["natural"]["cosine"], dtype=float),
            np.array(panel["human"]["cosine"], dtype=float),
            equal_nan=True,
            atol=1e-6,
        ):
            raise ValueError("Incompatible generation panels or settings")
        panel[name] = source["adjacent"]
        records[name] = source["revision"]
    return panel, records


def fmt(x):
    return "—" if x is None else f"{x:.3f}"


def report(panel, revisions, out):
    out.mkdir(exist_ok=True, parents=True)
    (out / "adjacent-data.json").write_text(
        json.dumps(panel, indent=2, allow_nan=False) + "\n"
    )
    ref = panel["human"]
    n = len(ref["cosine"])
    lines = [
        "# Are adjacent sentences as similar as in held-out web text?",
        "",
        f"Each model continued the same {n} article openings. The corresponding passage in the original article supplied the human comparison. We scored the first three complete sentences after the prompt and retained up to two adjacent pairs per continuation. The target is the observed distribution of human cosines. Both unusually low and unusually high scores can be a mismatch.",
        "",
        "The table uses matched prompt and transition positions. The human reference row uses all available human pairs. If a model stops early, its own human mean and distribution use the smaller matched subset. The gap is model minus human. The 95% interval resamples whole prompts so the two pairs from one continuation stay together.",
        "",
        "| Model | Pairs | 1 → 2 | 2 → 3 | Mean | Human mean | Gap [95% interval] | W1 ↓ | Swap median |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    rows = []
    for name in ("human", *NAMES):
        r = compare(panel[name], ref)
        if not r["pairs"]:
            lines.append(
                f"| {LABELS.get(name, 'Human')} | 0 | — | — | — | — | — | — | — |"
            )
            continue
        lo, hi = r["bias_interval"]
        gap = (
            f"{r['bias']:+.3f} [{lo:+.3f}, {hi:+.3f}] | {r['wasserstein']:.3f} | {r['swap_median']:.3f}"
            if name != "human"
            else "— | — | —"
        )
        one, two = r["by_pair"]
        lines.append(
            f"| {LABELS.get(name, 'Human')} | {r['pairs']} | {fmt(one)} | {fmt(two)} | {r['model_mean']:.3f} | {r['human_mean']:.3f} | {gap} |"
        )
        row = {"name": name, "revision": revisions.get(name, "")}
        for key, v in r.items():
            if isinstance(v, list):
                for i, x in enumerate(v, 1):
                    row[f"{key}_{i}"] = x
            else:
                row[key] = v
        rows.append(row)
    lines += [
        "",
        "**W1** is the one-dimensional Wasserstein distance in cosine units. For each model we sort its scores and the corresponding human scores, then average the absolute gaps at matching ranks. A lower distance indicates a closer distribution. Even two small samples from the same population usually differ. For scale, the swap column gives the median distance over 4,096 random exchanges of model and human labels within each prompt. Treat this as a sampling reference, with no adjustment for multiple comparisons.",
        "",
        "## Spread and repetitions",
        "",
        "| Model | Prompts | Pairs 1 → 2 / 2 → 3 | 10th percentile | Median | 90th percentile | Exact repeats | Cosine ≥ .95 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        a, b, c = (row[f"model_quantiles_{i}"] for i in (1, 2, 3))
        lines.append(
            f"| {LABELS.get(row['name'], 'Human')} | {row['prompts']} | {row['n_by_pair_1']} / {row['n_by_pair_2']} | {a:.3f} | {b:.3f} | {c:.3f} | {row['exact_repeat']:.1%} | {row['near_repeat']:.1%} |"
        )
    lines += [
        "",
        "## Method and limitations",
        "",
        "We used 127 GPT-2 prompt tokens plus the start token, then sampled up to 256 additional tokens at temperature 0.8 from the 40 most likely tokens. We used the same random draws in probability-rank order across conditions. The human continuation supplied the next 256 tokens. We segmented the combined prompt and continuation with English pySBD, excluded any segment crossing the prompt boundary and kept punctuation-terminated segments containing at least one letter or digit. The first three eligible sentences supply pairs 1 → 2 and 2 → 3. We never compare the prompt with a continuation as part of this score.",
        "",
        "We used cosine of normalized 256-dimensional Potion-base-8M sentence embeddings. The bank uses the same encoder, so check the independent word-based measures in the [topic test](TOPIC.md) too. Exact repeats ignore case and differences in whitespace. A cosine of at least 0.95 is a similarity flag and can occur without verbatim repetition. A close match in this one statistic cannot establish discourse coherence or factual accuracy. This pilot uses one completion per prompt per run.",
        "",
        "See the [pilot figure](adjacent.png) and the [evaluation guide](EVALUATION.md). The [numeric input](adjacent-data.json) omits all text. The [table data](adjacent.csv) include model revisions and the matching human quantiles.",
    ]
    (out / "ADJACENT.md").write_text("\n".join(lines) + "\n")
    with (out / "adjacent.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("."))
    args = p.parse_args()
    report(*load(args.local), args.out)
