"""Compare four DualEngram arms using only the Python standard library.

Run with no arguments to read the four public metrics files anonymously.
Alternatively pass four local JSON files (or directories containing metrics.json)
in this order: Sentence-Sampled, Both-Sampled, Sentence, Both.
Use --csv scores.csv to export the observations and factorial contrasts.
"""

import argparse
import csv
import json
import math
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

# The order here also defines the signs of the factorial contrasts below.
CELLS = (("sampled", "sentence"), ("sampled", "both"), ("mean", "sentence"), ("mean", "both"))
LABELS = ("Sampled sentence", "Sampled both", "Mean sentence", "Mean both")
REPOS = tuple(
    "MichelNivard/DualEngram-100M-" + arm.title() + ("-Sampled" if strategy == "sampled" else "")
    for strategy, arm in CELLS
)
MODES = ("next", "off", "shuffled", "key", "mean")
CONTRASTS = {
    "token": (-0.5, 0.5, -0.5, 0.5),
    "aggregation": (-0.5, -0.5, 0.5, 0.5),
    "interaction": (1, -1, -1, 1),
}
FIELDS = (
    "phase",
    "mode",
    "strategy",
    "arm",
    "contrast",
    "tokens",
    "n",
    "nll",
    "ppl",
    "accuracy",
    "first_nll",
    "starts",
)


def read_public(repo):
    """Fixed public Hub URL, no SDK credentials, downloads or model imports."""
    request = Request(
        f"https://huggingface.co/{repo}/resolve/main/metrics.json",
        headers={"Accept": "application/json", "Cache-Control": "no-cache"},
    )
    try:
        with urlopen(request, timeout=30) as response:
            return json.load(response)
    except HTTPError as exc:
        if exc.code == 404:
            return None
        raise


def _positive(value, key):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return value


def _score(row):
    score = {"tokens": _positive(row.get("tokens"), "tokens"), "n": _positive(row.get("n"), "n")}
    for key in ("nll", "ppl", "first_nll", "accuracy", "starts"):
        value = row.get(key)
        if value is None and key != "nll":
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Bad evaluation value for {key}")
        score[key] = value
    if "ppl" not in score:
        score["ppl"] = math.exp(score["nll"])
    if score.get("accuracy", 0) > 1 or score["ppl"] < 1:
        raise ValueError("Invalid accuracy or perplexity")
    return score


def _index(report, cell):
    """Final runs report several modes at the terminal token count.

    A progress snapshot can end at its latest single-mode evaluation. That
    evaluation is still interim, even when its tokens equal report['tokens'].
    """
    if report is None:
        return {}, {}
    strategy, arm = cell
    if report.get("arm") != arm:
        raise ValueError(f"Expected {strategy} {arm}. Check the input order.")
    bank = report.get("stats", {}).get("bank", {})
    if bank.get("strategy", strategy) != strategy:
        raise ValueError(f"Incorrect reference strategy for {strategy} {arm}")
    end = _positive(report.get("tokens"), "training tokens")
    by_mode = {}
    for raw in report["evaluations"]:
        mode = raw.get("mode")
        if mode not in MODES:
            raise ValueError("Unknown evaluation mode")
        row = _score(raw)
        if row["tokens"] > end:
            raise ValueError("Evaluation beyond the reported training budget")
        key = (row["tokens"], row["n"], mode)
        if key in by_mode and by_mode[key] != row:
            raise ValueError("Conflicting evaluations at the same token count, size and mode")
        by_mode[key] = row
    final_sizes = {n for tokens, n, mode in by_mode if tokens == end and mode != "next"}
    if len(final_sizes) > 1:
        raise ValueError("Inconsistent evaluation sizes across final modes")
    interim, final = {}, {}
    for (tokens, n, mode), row in by_mode.items():
        if tokens == end and n in final_sizes:
            final[mode] = row
        elif mode == "next":
            interim[tokens, n] = row
    return interim, final


def _effects(rows):
    """Compute each contrast on its own scale, including arithmetic PPL differences."""
    if not all(rows) or len({r["n"] for r in rows}) != 1:
        return {}
    if len({r["starts"] for r in rows if "starts" in r}) > 1:
        raise ValueError("Sentence-boundary counts differ on the same evaluation length")
    tokens = {r["tokens"] for r in rows}
    return {
        name: {
            "tokens": rows[0]["tokens"] if len(tokens) == 1 else None,
            "n": rows[0]["n"],
            **{key: math.fsum(w * r[key] for w, r in zip(weights, rows)) for key in ("nll", "ppl")},
        }
        for name, weights in CONTRASTS.items()
    }


def compare(reports):
    """Return one matched group and the terminal rows grouped by read mode."""
    if len(reports) != 4:
        raise ValueError("Expected four metric files")
    stats = [r.get("stats", {}) for r in reports if r is not None]
    for key in ("data_revision", "encoder_revision"):
        if len({s[key] for s in stats if s.get(key)}) > 1:
            raise ValueError(f"Different {key} values across runs")
    fingerprints = {s.get("bank", {}).get("fingerprint") for s in stats}
    if len(fingerprints - {None}) > 1:
        raise ValueError("Reference codebook fingerprints differ")
    indexed = [_index(r, cell) for r, cell in zip(reports, CELLS)]
    common = set.intersection(*(set(interim) for interim, _ in indexed))
    # Lexicographic (training tokens, evaluation n). No interpolation or nearest steps.
    matched = [interim[max(common)] for interim, _ in indexed] if common else []
    final = {mode: [end.get(mode) for _, end in indexed] for mode in MODES}
    return [("matched", "next", matched)] + [
        ("final", mode, rows) for mode, rows in final.items() if any(rows)
    ]


def _format(row, metric, fmt):
    return format(row[metric], fmt) if row and row.get(metric) is not None else "—"


def _pair(row, sign=""):
    return f"{row['nll']:{sign}.5f} / {row['ppl']:{sign}.3f}" if row else "—"


def markdown(groups):
    lines = ["# DualEngram 2 × 2", "", "## Matched interim evaluation", ""]
    matched = groups[0][2]
    if matched:
        lines += [
            (
                f"The latest shared `next` evaluation used {matched[0]['tokens']:,} training "
                f"tokens and {matched[0]['n']:,} evaluation tokens."
            ),
            "",
            "| Bank | Model | NLL | PPL | First-token NLL | Accuracy |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for (strategy, arm), row in zip(CELLS, matched):
            lines.append(
                f"| {strategy} | {arm} | {row['nll']:.5f} | {row['ppl']:.3f} | "
                f"{_format(row, 'first_nll', '.5f')} | {_format(row, 'accuracy', '.2%')} |"
            )
    else:
        lines.append(
            "No common interim training count and evaluation size yet. No interpolation used."
        )
    lines += ["", "## Final evaluations", ""]
    if len(groups) > 1:
        lines += [
            "Each score is NLL in nats per token / perplexity. A dash means unavailable.",
            "",
            "| Read | " + " | ".join(LABELS) + " |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        ends = [next((g[2][i] for g in groups[1:] if g[2][i]), None) for i in range(4)]
        for label, key in (("Training tokens", "tokens"), ("Evaluation tokens", "n")):
            lines.append(f"| {label} | " + " | ".join(_format(r, key, ",") for r in ends) + " |")
        for _, mode, rows in groups[1:]:
            lines.append(f"| {mode} | " + " | ".join(_pair(r) for r in rows) + " |")
        lines += [
            "",
            (
                "The `mean` read blends routing-page means. The Mean columns use "
                "a bank of cluster averages. These are separate choices."
            ),
        ]
        if len({row["tokens"] for row in ends if row}) > 1:
            lines += [
                "",
                (
                    "**Final training totals differ.** Final contrasts also reflect "
                    "differences in training exposure."
                ),
            ]
    else:
        lines.append("No terminal multi-mode evaluations available yet.")
    effects = [(phase, mode, _effects(rows)) for phase, mode, rows in groups]
    if any(values for _, _, values in effects):
        lines += [
            "",
            "## Factorial differences",
            "",
            (
                "Each cell gives ΔNLL / ΔPPL. Token is both minus sentence. Aggregation is "
                "mean minus sampled. Each averages equally over the other factor. Interaction "
                "is the token difference under mean minus the token difference under sampled."
            ),
            "",
            "| Evaluation | Token | Aggregation | Interaction |",
            "| --- | ---: | ---: | ---: |",
        ]
        for phase, mode, values in effects:
            if values:
                lines.append(
                    f"| {phase} {mode} | "
                    + " | ".join(_pair(values[name], "+") for name in CONTRASTS)
                    + " |"
                )
        lines += [
            "",
            (
                "Negative main differences favor the added token memory or averaging. "
                "Contrasts require all four cells and equal evaluation lengths. "
                "These are descriptive single-run differences."
            ),
        ]
    return "\n".join(lines)


def write_csv(path, groups):
    """Raw scores and signed differences. Empty contrast tokens mean unequal totals."""
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for phase, mode, rows in groups:
            for (strategy, arm), row in zip(CELLS, rows):
                if row:
                    writer.writerow(dict(phase=phase, mode=mode, strategy=strategy, arm=arm, **row))
            for name, row in _effects(rows).items():
                writer.writerow(dict(phase=phase, mode=mode, contrast=name, **row))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "files", nargs="*", type=Path, help="Four local JSON files or run directories"
    )
    parser.add_argument(
        "--csv", type=Path, help="Optional long-form CSV of metrics and differences"
    )
    args = parser.parse_args(argv)
    if len(args.files) not in (0, 4):
        parser.error("Pass either four local paths or no paths for the public runs")
    try:
        if args.files:
            paths = [p / "metrics.json" if p.is_dir() else p for p in args.files]
            if args.csv and any(args.csv.resolve() == p.resolve() for p in paths):
                parser.error("CSV would overwrite an input file")
            reports = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
        else:
            reports = [read_public(repo) for repo in REPOS]
        groups = compare(reports)
        text = markdown(groups)
        missing = [label for label, report in zip(LABELS, reports) if report is None]
        if missing:
            text += "\n\nAwaiting public metrics for " + ", ".join(missing) + "."
        if args.csv:
            write_csv(args.csv, groups)
        print(text)
    except (OSError, URLError, ValueError, KeyError, TypeError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
