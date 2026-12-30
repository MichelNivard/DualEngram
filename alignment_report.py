"""Direct generated vs reference cosine similarities, paired by document and position."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from eight import LABELS, NAMES, _reference

KEYS = ("second", "third", "fourth", "change")
SEED = 68911
DRAWS = 4096


def trajectory(a):
    if a.ndim != 2 or a.shape[1] != 3 or not np.isfinite(a).all() or not len(a):
        raise ValueError("Need complete three-position rows")
    return np.column_stack((a, a[:, 2] - a[:, 0]))


def paired(a, b, draws=DRAWS):
    """Estimate differences and resample whole prompts on the shared complete set."""
    if a.shape != b.shape:
        raise ValueError("Panel mismatch")
    ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    x = trajectory(a[ok]) - trajectory(b[ok])
    rng = np.random.default_rng(SEED)
    estimates = np.empty((draws, 4))
    for k in range(0, draws, 128):
        indices = rng.integers(len(x), size=(min(128, draws - k), len(x)))
        estimates[k : k + len(indices)] = x[indices].mean(axis=1)
    lo, hi = np.quantile(estimates, [0.025, 0.975], axis=0)
    out = {"paired_n": len(x)}
    for j, key in enumerate(KEYS):
        out["delta_" + key] = x[:, j].mean()
        out[key + "_lo"] = lo[j]
        out[key + "_hi"] = hi[j]
    return out


def summarize(data, draws=DRAWS):
    arrays = {name: np.asarray(data[name]["cosine"], float) for name in NAMES}
    shared = np.isfinite(np.stack(list(arrays.values()))).all(axis=(0, 2))
    results = []
    for name, a in arrays.items():
        valid = np.isfinite(a).all(axis=1)
        control = _reference(name)
        r = {
            "model": name,
            "control": control or "",
            "n": int(valid.sum()),
            "all_model_n": int(shared.sum()),
        }
        for j, key in enumerate(KEYS[:3]):
            r[key + "_n"] = int(np.isfinite(a[:, j]).sum())
            r["available_" + key] = float(np.nanmean(a[:, j]))
        for metric in ("cosine", "other", "prompt", "human_prompt"):
            v = np.asarray(data[name][metric], float)
            if v.shape != a.shape or np.nanmax(np.abs(v)) > 1:
                raise ValueError("Invalid aligned scores")
            means = trajectory(v[valid]).mean(0)
            for key, mean in zip(KEYS, means, strict=True):
                r[metric + "_" + key] = mean
        if shared.any():
            for key, mean in zip(KEYS, trajectory(a[shared]).mean(0), strict=True):
                r["all_model_" + key] = mean
        if control:
            r.update(paired(a, arrays[control], draws))
        results.append(r)
    return results


def average_effect(data, draws=100_000):
    """Equal-weight the six sentence additions and resample prompt IDs jointly."""
    scores = {name: np.asarray(data[name]["cosine"], float) for name in NAMES}
    pairs = [
        a - scores[_reference(name)]
        for name, a in scores.items()
        if name not in ("plain", "token")
    ]
    gaps = np.stack(pairs, axis=1)
    if gaps.ndim != 3 or gaps.shape[1:] != (6, 3):
        raise ValueError("Expected six contrasts at three positions")
    valid = np.isfinite(gaps).all(axis=2)
    complete = np.where(valid[:, :, None], gaps, np.nan)
    # Preserve the denominators of each comparison. As a sensitivity check
    # the last column requires only position 4 from both members of the pair.
    metrics = np.concatenate(
        [complete, complete[:, :, 2:] - complete[:, :, :1], gaps[:, :, 2:]], axis=2
    )
    n = len(gaps)
    vals = np.nan_to_num(metrics).reshape(n, -1)
    counts = np.isfinite(metrics).reshape(n, -1).astype(float)
    rng = np.random.default_rng(SEED)

    def estimate(weights):
        denom = weights @ counts
        if (denom == 0).any():
            raise ValueError("Empty comparison in prompt resample")
        return ((weights @ vals) / denom).reshape(-1, 6, 5).mean(axis=1)

    point = estimate(np.ones((1, n)))[0]
    samples = []
    for k in range(0, draws, 128):
        weights = rng.multinomial(n, np.full(n, 1 / n), min(128, draws - k))
        samples.append(estimate(weights))
    low, high = np.quantile(np.vstack(samples), [0.025, 0.975], axis=0)
    return np.column_stack((point, low, high))


def markdown(rows, average):
    lines = [
        "# Does the continuation follow the same article?",
        "",
        "Each model sees only sentence 1. We compare generated sentence 2 with the article’s actual sentence 2, generated 3 with actual 3 and generated 4 with actual 4. Each comparison uses cosine similarity of normalized Potion-base-8M sentence embeddings. The [adjacent-sentence analysis](DISTRIBUTIONS.md) instead compares successive sentences within each text.",
        "",
        "The first table follows a fixed group of complete passages for each model. Change is fourth minus second, so a less negative value means less loss of similarity to the observed continuation. A model starting from a low match may have little left to lose. Check the fourth sentence itself too.",
        "",
        "| Model | Complete prompts | Sentence 2 | Sentence 3 | Sentence 4 | Change |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {LABELS[r['model']]} | {r['n']} | {r['cosine_second']:.4f} | {r['cosine_third']:.4f} | {r['cosine_fourth']:.4f} | {r['cosine_change']:+.4f} |"
        )
    lines += [
        "",
        "## Model minus control on the same passages",
        "",
        "For each comparison we require all three sentences from both models. Positive differences favor the row model. The change column subtracts the control’s change from the model’s change. Brackets give 95% percentile intervals over 4,096 paired resamples of prompt IDs. They condition on a single training run per model and are unadjusted for multiple comparisons.",
        "",
        "| Model | Control | Pairs | Second | Third | Fourth [95% interval] | Difference in change [95% interval] |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        if r["control"]:
            lines.append(
                f"| {LABELS[r['model']]} | {LABELS[r['control']]} | {r['paired_n']} | {r['delta_second']:+.4f} | {r['delta_third']:+.4f} | {r['delta_fourth']:+.4f} [{r['fourth_lo']:+.4f}, {r['fourth_hi']:+.4f}] | {r['delta_change']:+.4f} [{r['change_lo']:+.4f}, {r['change_hi']:+.4f}] |"
            )
    lines += [
        "",
        "## Average effect of adding a sentence bank",
        "",
        "This exploratory summary gives each of the six comparisons equal weight. The controls are shared. We therefore resample the 1,024 prompt IDs jointly across all eight models and recompute each paired mean before averaging. We use 100,000 resamples for this summary because the lower bound for change is close to zero. A positive change means less loss of similarity. The last row checks whether requiring complete earlier sentences affects the endpoint.",
        "",
        "| Paired comparison | Mean difference | 95% prompt bootstrap interval |",
        "|---|---:|---:|",
    ]
    labels = (
        "Sentence 2",
        "Sentence 3",
        "Sentence 4",
        "Change from 2 to 4",
        "Sentence 4, including passages missing an earlier score",
    )
    for label, (point, lo, hi) in zip(labels, average, strict=True):
        lines.append(f"| {label} | {point:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    lines += [
        "",
        f"![All models on {rows[0]['all_model_n']} common passages](alignment.png)",
        "",
        "The figure uses only passages complete for all eight models. This keeps the prompt mix the same across curves and selects examples where all eight models produced enough valid sentences. The [CSV](alignment.csv) also gives available-case means, complete-case means, shared-panel means and intervals for every control comparison.",
        "",
        "## Interpretation",
        "",
        "The actual article is one plausible continuation. A model can remain on topic while making different choices about order or detail. This is a measure of agreement with a specific text, with no claim that a high score establishes coherence, uniqueness or factual accuracy. The frozen encoder pools subword embeddings and is also used in the sentence banks.",
        "",
        "For a comparison with unrelated articles, the other columns in the CSV average each generated sentence’s cosine with the same-position human sentences in all 1,023 other documents. The prompt and human_prompt columns compare generated and human sentences with the opening sentence. The [numeric input](alignment.json) contains no text. To reproduce, run `python alignment_report.py --data alignment.json --out .` and `python plot_alignment.py --data alignment.json --out alignment.png`. To score the original private generations again, run `python alignment.py` first, using the [evaluation guide](EVALUATION.md).",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("alignment.json"))
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args()
    data = json.loads(args.data.read_text())
    rows = summarize(data)
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "ALIGNMENT.md").write_text(markdown(rows, average_effect(data)))
    with (args.out / "alignment.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[-1]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
