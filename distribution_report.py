"""Summarize matched adjacent-sentence similarities, keeping each transition separate.

python distribution_report.py --data distributions.json --out results
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import eight

TRANSITIONS = {"1→2": "", "2→3": "-23", "3→4": "-34"}
LABELS = {"human": "Human reference", **eight.LABELS}
DRAWS = 2048
SEED = 7
BATCH = 64
METRICS = (
    "mean",
    "p10",
    "p50",
    "p90",
    "fraction_ge_095",
    "exact_repeat_rate",
    "matched_human_mean",
    "mean_gap",
    "w1",
)
CONTRASTS = ("common_model_w1", "common_control_w1", "w1_delta")


def _arrays(data):
    """Match the plotting schema. A missing cosine excludes only that transition."""
    scores, repeats = {}, {}
    for name in LABELS:
        x = np.asarray(data[name]["cosine"], dtype=np.float64)
        r = np.asarray(data[name]["exact_repeat"], dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != 3 or not len(x) or (np.abs(x) > 1).any():
            raise ValueError(
                f"{name} requires [prompts, 3] cosine scores in [-1,1] or null"
            )
        if name != "human" and x.shape != scores["human"].shape:
            raise ValueError(f"Different prompt counts for {name} and corpus")
        if r.shape != x.shape or not np.isin(r[~np.isnan(r)], (0, 1)).all():
            raise ValueError(
                f"{name} requires aligned binary exact_repeat indicators or null"
            )
        scores[name], repeats[name] = x, r
    return scores, repeats


def _distance(sorted_a, sorted_b):
    """Empirical Wasserstein-1 on equal-sized 1-D samples, in cosine units."""
    return np.abs(sorted_a - sorted_b).mean(axis=-1)


def _quantile(ordered, probability):
    # Use the same linear interpolation as np.quantile, reusing the sort for W1.
    position = probability * (ordered.shape[-1] - 1)
    lo, hi = int(position), int(np.ceil(position))
    return ordered[..., lo] + (ordered[..., hi] - ordered[..., lo]) * (position - lo)


def _statistics(x, flags, human):
    ordered = np.sort(x, axis=-1)
    count = np.isfinite(flags).sum(axis=-1)
    stats = {
        "mean": x.mean(axis=-1),
        "p10": _quantile(ordered, 0.1),
        "p50": _quantile(ordered, 0.5),
        "p90": _quantile(ordered, 0.9),
        "fraction_ge_095": (x >= 0.95).mean(axis=-1),
        "exact_repeat_rate": np.nansum(flags, axis=-1)
        / np.where(count > 0, count, np.nan),
    }
    if human is not None:
        stats["matched_human_mean"] = human.mean(axis=-1)
        stats["mean_gap"] = stats["mean"] - stats["matched_human_mean"]
        stats["w1"] = _distance(ordered, np.sort(human, axis=-1))
    return stats


def _contrast(model, control, human):
    corpus = np.sort(human, axis=-1)
    a = _distance(np.sort(model, axis=-1), corpus)
    b = _distance(np.sort(control, axis=-1), corpus)
    return {"common_model_w1": a, "common_control_w1": b, "w1_delta": a - b}


def _batches(draws):
    for start in range(0, draws, BATCH):
        yield slice(start, min(start + BATCH, draws))


def _bootstrap(fn, arrays, draws, seed):
    """Resample aligned prompt rows together. Keep only scalar estimates per draw."""
    n = len(arrays[0])
    if not n:
        return {}
    point = fn(*arrays)
    estimates = {k: float(v) for k, v in point.items() if np.isfinite(v)}
    if n < 2:
        return estimates
    rng = np.random.default_rng(seed)
    samples = {key: np.empty(draws) for key in estimates}
    for block in _batches(draws):
        indices = rng.integers(n, size=(block.stop - block.start, n), dtype=np.int32)
        result = fn(*(x[indices] if x is not None else None for x in arrays))
        for key in estimates:
            samples[key][block] = result[key]
    for key, values in samples.items():
        valid = values[np.isfinite(values)]
        if len(valid) >= 2:
            estimates[key + "_lo"], estimates[key + "_hi"] = np.quantile(
                valid, [0.025, 0.975]
            )
    return estimates


def _swapped(x, human, draws, seed):
    """Randomize which member of each prompt pair is labelled generated."""
    rng = np.random.default_rng(seed)
    values = np.empty(draws)
    for block in _batches(draws):
        swap = rng.integers(2, size=(block.stop - block.start, len(x)), dtype=np.bool_)
        a = np.where(swap, x, human)
        b = np.where(swap, human, x)
        a.sort(axis=-1)
        b.sort(axis=-1)
        values[block] = _distance(a, b)
    return {
        "swap_w1_median": np.median(values),
        "swap_w1_p95": np.quantile(values, 0.95),
    }


def summarize(data, draws=DRAWS, seed=SEED):
    """Return one row per transition and source. No averaging across sentence positions."""
    if type(draws) is not int or draws < 2 or type(seed) is not int or seed < 0:
        raise ValueError("Use at least two draws and a nonnegative integer seed")
    scores, repeats = _arrays(data)
    rows = []
    for column, transition in enumerate(TRANSITIONS):
        human = scores["human"][:, column]
        # Identical panels use identical bootstrap indices within each transition.
        bootstrap_seed = [seed, column, 0]
        for name in LABELS:
            x = scores[name][:, column]
            valid = np.isfinite(x) & np.isfinite(human)
            flags = repeats[name][valid, column]
            n = int(valid.sum())
            row = {
                "transition": transition,
                "model": name,
                "possible": len(x),
                "n": n,
                "repeat_n": int(np.isfinite(flags).sum()),
                "exact_repeats": int(np.nansum(flags)),
            }
            matched = None if name == "human" else human[valid]
            row.update(
                _bootstrap(
                    _statistics, (x[valid], flags, matched), draws, bootstrap_seed
                )
            )
            if matched is not None and n:
                row.update(_swapped(x[valid], matched, draws, [seed, column, 1]))
            control = None if name == "human" else eight._reference(name)
            if control:
                baseline = scores[control][:, column]
                joint = valid & np.isfinite(baseline)
                row.update(control=control, common_n=int(joint.sum()))
                arrays = (x[joint], baseline[joint], human[joint])
                row.update(_bootstrap(_contrast, arrays, draws, bootstrap_seed))
            if row["repeat_n"] < 2:
                for suffix in ("_lo", "_hi"):
                    row.pop("exact_repeat_rate" + suffix, None)
            rows.append(row)
    return rows


def _csv(path, rows):
    fields = ["transition", "model", "possible", "n", "repeat_n", "exact_repeats"]
    for key in METRICS + CONTRASTS:
        fields.extend((key, key + "_lo", key + "_hi"))
    fields.extend(("swap_w1_median", "swap_w1_p95", "control", "common_n"))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _fmt(row, key, spec=".4f"):
    return format(row[key], spec) if key in row else "—"


def _ci(row, key):
    value = _fmt(row, key, ".4f" if key == "w1" else "+.4f")
    if key + "_lo" in row:
        value += f" [{row[key + '_lo']:.4f}, {row[key + '_hi']:.4f}]"
    return value


def markdown(rows, draws=DRAWS, seed=SEED):
    lines = [
        "# How similar are adjacent sentences?",
        "",
        (
            f"Sentence 1 is the prompt in each of {rows[0]['possible']:,} held-out FineWeb-Edu "
            "examples. The human reference follows the original document. Each model generates "
            "sentences 2, 3 and 4. We measure cosine similarity between adjacent Potion embeddings."
        ),
        "",
        (
            "The first transition measures how closely the first generated sentence relates to "
            "the prompt. Later transitions measure how closely successive generated sentences "
            "relate to one another. A model can reproduce this distribution while drifting away "
            "from the original subject."
        ),
        "",
        (
            "Each model row uses prompts with both a generated and a human score at that position. "
            "The human row uses all available reference scores. Different completion rates can "
            "change which prompts contribute. P10 and P90 are the 10th and 90th percentiles."
        ),
        "",
        (
            "The second table for each transition gives the matched human mean. A positive "
            "mean gap indicates higher similarity in the generated text. Wasserstein distance "
            "(W1) is the average absolute gap between the two sorted samples. Smaller values "
            "indicate a closer distributional match. Swap is the median W1 after randomly "
            "exchanging the generated and human labels within each prompt."
        ),
        "",
        (
            "ΔW1 subtracts the control’s W1 from the model’s W1. Both distances are recalculated "
            "using only the joint prompts available for the model, control and human. "
            "A negative difference favors the model. The bracketed ranges are 95% prompt "
            "bootstrap intervals."
        ),
    ]
    for transition, suffix in TRANSITIONS.items():
        group = [r for r in rows if r["transition"] == transition]
        lines += [
            "",
            f"## Sentences {transition}",
            "",
            f"[Scatterplots](scatter{suffix}.png) · [Histograms](histograms{suffix}.png) · [Quantile plots](quantiles{suffix}.png)",
            "",
            "| Source | Pairs | Mean | P10 | Median | P90 | ≥ 0.95 | Exact repeats |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in group:
            stats = " | ".join(
                _fmt(row, field) for field in ("mean", "p10", "p50", "p90")
            )
            repeats = "—"
            if row["repeat_n"]:
                repeats = f"{row['exact_repeats']:,}/{row['repeat_n']:,} ({row['exact_repeat_rate']:.1%})"
            lines.append(
                f"| {LABELS[row['model']]} | {row['n']:,} | {stats} | "
                f"{_fmt(row, 'fraction_ge_095', '.1%')} | {repeats} |"
            )
        lines += [
            "",
            "| Model | Matched human mean | Mean gap | W1 | Swap | Control | Joint n | ΔW1 |",
            "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
        ]
        for row in group[1:]:
            label = LABELS.get(row.get("control"), "—")
            lines.append(
                f"| {LABELS[row['model']]} | {_fmt(row, 'matched_human_mean')} | "
                f"{_ci(row, 'mean_gap')} | {_ci(row, 'w1')} | {_fmt(row, 'swap_w1_median')} | "
                f"{label} | {_fmt(row, 'common_n', ',')} | {_ci(row, 'w1_delta')} |"
            )
    lines += [
        "",
        "## Interpretation and uncertainty",
        "",
        (
            "An exact repeat matches the preceding sentence after Unicode case folding, "
            "trimming outer whitespace and collapsing internal whitespace. Punctuation counts. "
            "Very high similarity can reflect repetition. This test cannot establish writing "
            "quality. Automated sentence boundaries can also introduce errors."
        ),
        "",
        (
            f"Each transition uses {draws:,} paired bootstrap samples of prompt IDs and "
            f"{draws:,} independent sets of label swaps with seed {seed}. The intervals are "
            "percentile ranges for this prompt sample and these checkpoints. They do not "
            "account for different training runs or adjust for multiple comparisons."
        ),
        "",
        (
            "Finite samples can have positive W1 even when drawn from the same distribution. "
            "Resampling can push W1 above the observed estimate, especially near zero. "
            "A W1 interval above zero alone does not demonstrate a difference. The swap value "
            "gives a reference scale under exchangeable labels. The [full numerical summary]"
            "(distribution-summary.csv) includes the 95th percentile of swapped W1 and both "
            "distances on each joint set of prompts."
        ),
    ]
    return "\n".join(lines) + "\n"


def common_panel(data):
    """Re-estimate distances using identical prompt IDs for all models."""
    scores, _ = _arrays(data)
    lines = [
        "",
        "## Sensitivity to incomplete continuations",
        "",
        (
            "Each column uses only the prompts with a valid pair in the corpus and in all eight "
            "models at that transition. The entries are W1 in cosine units. This stricter sample "
            "holds the prompt mix constant across models but may favor easier passages."
        ),
        "",
        "| Model | 1→2 | 2→3 | 3→4 |",
        "| --- | ---: | ---: | ---: |",
    ]
    valid = np.isfinite(np.stack(list(scores.values()))).all(axis=0)
    lines.append(
        "| Prompts | " + " | ".join(f"{n:,}" for n in valid.sum(axis=0)) + " |"
    )
    for name in eight.NAMES:
        cells = []
        for j in range(3):
            human, model = (np.sort(scores[k][valid[:, j], j]) for k in ("human", name))
            cells.append(f"{_distance(model, human):.4f}" if len(human) else "—")
        lines.append(f"| {LABELS[name]} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("."))
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    data = json.loads(args.data.read_text(encoding="utf-8"))
    rows = summarize(data, args.draws, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "DISTRIBUTIONS.md").write_text(
        markdown(rows, args.draws, args.seed) + common_panel(data), encoding="utf-8"
    )
    _csv(args.out / "distribution-summary.csv", rows)


if __name__ == "__main__":
    main()
