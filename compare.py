"""Compare four DualEngram runs with optional Plain and Token controls.

Run with no arguments to read four public reports anonymously. Use --plain
and/or --token to include controls. Alternatively pass four to six local
JSON files or directories containing metrics.json in this order.

  Sentence-Sampled  Both-Sampled  Sentence  Both  [Plain]  [Token]

Use --csv scores.csv to export observations and contrasts.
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
CONTROL_NAMES = {"plain": "Plain", "token": "Token only"}
CONTROL_REPOS = {arm: f"MichelNivard/DualEngram-100M-{arm.title()}" for arm in CONTROL_NAMES}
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
    "ppl_pct",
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


def add_inputs(parser):
    parser.add_argument(
        "files", nargs="*", type=Path, help="Four local paths and optional Plain and Token paths"
    )
    parser.add_argument("--plain", action="store_true", help="Include the public Plain baseline")
    parser.add_argument("--token", action="store_true", help="Include the public Token baseline")


def read_reports(files, plain=False, token=False):
    """Use only the supplied files in local mode, even when one is missing."""
    requested = [arm for arm, enabled in (("plain", plain), ("token", token)) if enabled]
    if not files:
        return [read_public(repo) for repo in (*REPOS, *(CONTROL_REPOS[a] for a in requested))]
    if len(files) not in (4, 5, 6):
        raise ValueError("Provide four local paths plus optional Plain and Token paths")
    paths = [p / "metrics.json" if p.is_dir() else p for p in files]
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    if not set(requested).issubset(controls(reports)):
        raise ValueError("Provide a local path for each requested control")
    return reports


def controls(reports):
    if len(reports) == 4:
        return ()
    if len(reports) == 6:
        return ("plain", "token")
    if len(reports) == 5:
        arm = (reports[-1] or {}).get("arm", "plain")
        if arm in CONTROL_NAMES:
            return (arm,)
    raise ValueError("Expected the four memory models and optional Plain and Token controls")


def indexed_reports(reports):
    cells = (*CELLS, *(("", arm) for arm in controls(reports)))
    return [_index(report, cell) for report, cell in zip(reports, cells)]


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
    control = arm in CONTROL_NAMES
    bank = report.get("stats", {}).get("bank") or {}
    if not control and bank.get("strategy", strategy) != strategy:
        raise ValueError(f"Incorrect reference strategy for {strategy} {arm}")
    end = _positive(report.get("tokens"), "training tokens")
    by_mode = {}
    for raw in report["evaluations"]:
        mode = raw.get("mode")
        if mode not in MODES or (control and mode != "off"):
            raise ValueError(f"Unexpected evaluation mode for {arm}")
        row = _score(raw)
        if row["tokens"] > end:
            raise ValueError("Evaluation beyond the reported training budget")
        key = (row["tokens"], row["n"], mode)
        if key in by_mode and by_mode[key] != row:
            raise ValueError("Conflicting evaluations at the same token count, size and mode")
        by_mode[key] = row
    if control:
        # Both controls use off. An explicit final flag is authoritative, even
        # on short local runs. Older reports used a fixed 1 Mi-token final set.
        sizes = {n for tokens, n, _ in by_mode if tokens == end}
        final_sizes = sizes & {1_048_576}
        if "final" in report:
            final_sizes = {max(sizes)} if sizes and report["final"] is True else set()
    else:
        final_sizes = {n for tokens, n, mode in by_mode if tokens == end and mode != "next"}
    if len(final_sizes) > 1:
        raise ValueError("Inconsistent evaluation sizes across final modes")
    interim, final = {}, {}
    for (tokens, n, mode), row in by_mode.items():
        if tokens == end and n in final_sizes:
            final[mode] = row
        elif mode == ("off" if control else "next"):
            interim[tokens, n] = row
    return interim, final


def _check_boundaries(rows):
    if len({r["starts"] for r in rows if "starts" in r and r["starts"] is not None}) > 1:
        raise ValueError("Sentence-boundary counts differ on the same evaluation length")


def _effects(rows):
    """Compute each contrast on its own scale, including arithmetic PPL differences."""
    if len(rows) != 4 or not all(rows) or len({r["n"] for r in rows}) != 1:
        return {}
    _check_boundaries(rows)
    tokens = {r["tokens"] for r in rows}
    return {
        name: {
            "tokens": rows[0]["tokens"] if len(tokens) == 1 else None,
            "n": rows[0]["n"],
            **{key: math.fsum(w * r[key] for w, r in zip(weights, rows)) for key in ("nll", "ppl")},
        }
        for name, weights in CONTRASTS.items()
    }


def _latest(indexed):
    common = set.intersection(*(set(interim) for interim, _ in indexed))
    # Lexicographic (training tokens, evaluation n). No interpolation or nearest steps.
    if not common:
        return []
    key = max(common)
    rows = [interim[key] for interim, _ in indexed]
    _check_boundaries(rows)
    return rows


def _deltas(baselines, rows):
    """Model minus control. Compare both memories to Token, all models to Plain."""
    out = {}
    for j, baseline in enumerate(baselines, 4):
        base = rows[j]
        for i, row in enumerate(rows):
            if i == j or (baseline == "token" and i not in (1, 3)):
                continue
            out[i, baseline] = {
                "tokens": row["tokens"],
                "n": row["n"],
                "nll": row["nll"] - base["nll"],
                "ppl": row["ppl"] - base["ppl"],
                "ppl_pct": 100 * (row["ppl"] / base["ppl"] - 1),
            }
    return out


def compare(reports):
    """Retain the four-way match even when a control is still catching up."""
    baselines = controls(reports)
    for key, inputs in (("data_revision", reports), ("encoder_revision", reports[:4])):
        revisions = {(r.get("stats") or {}).get(key) for r in inputs if r is not None}
        if len(revisions - {None}) > 1:
            raise ValueError(f"Different {key} values across runs")
    stats = [r.get("stats", {}) for r in reports[:4] if r is not None]
    fingerprints = {(s.get("bank") or {}).get("fingerprint") for s in stats}
    if len(fingerprints - {None}) > 1:
        raise ValueError("Reference codebook fingerprints differ")
    indexed = indexed_reports(reports)
    final = {mode: [end.get(mode) for _, end in indexed[:4]] for mode in MODES}
    groups = [("matched", "next", _latest(indexed[:4]))] + [
        ("final", mode, rows) for mode, rows in final.items() if any(rows)
    ]
    if baselines:
        groups.append(("controlled", baselines, _latest(indexed)))
        for arm, (_, endpoint) in zip(baselines, indexed[4:]):
            if endpoint:
                groups.append(("control_final", arm, [endpoint["off"]]))
    return groups


def _baseline_section(baselines, rows, finals):
    lines = ["", "## Controls trained without sentence memory", ""]
    if "plain" in baselines:
        lines.append("Plain has no memory tables.")
    if "token" in baselines:
        lines.append(
            "Token only keeps its token table active. Compare each dual model "
            "with Token only to assess adding sentence memory."
        )
    if rows:
        names = [CONTROL_NAMES[a] for a in baselines]
        deltas = _deltas(baselines, rows)
        lines += [
            "",
            (
                f"All {len(rows)} models saw {rows[0]['tokens']:,} training tokens and were scored "
                f"on {rows[0]['n']:,} held-out tokens. Differences are ΔNLL / ΔPPL "
                "(relative PPL change). Negative values favor the row model."
            ),
            "",
            "| Model | NLL | PPL | " + " | ".join("vs " + s for s in names) + " |",
            "| --- | ---: | ---: |" + " ---: |" * len(names),
        ]
        for i in [*range(4, len(rows)), 0, 1, 2, 3]:
            label = LABELS[i] if i < 4 else names[i - 4]
            values = []
            for name in baselines:
                d = deltas.get((i, name))
                values.append(f"{_pair(d, '+')} ({d['ppl_pct']:+.2f}%)" if d else "—")
            lines.append(
                f"| {label} | {rows[i]['nll']:.5f} | {rows[i]['ppl']:.3f} | "
                + " | ".join(values)
                + " |"
            )
    else:
        lines += ["", "No shared interim evaluation with all requested controls yet."]
    if finals:
        lines += [
            "",
            "| Final control | Training tokens | Evaluation tokens | NLL | PPL |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for arm, row in finals.items():
            lines.append(
                f"| {CONTROL_NAMES[arm]} | {row['tokens']:,} | {row['n']:,} | "
                f"{row['nll']:.5f} | {row['ppl']:.3f} |"
            )
    return lines


def _format(row, metric, fmt):
    return format(row[metric], fmt) if row and row.get(metric) is not None else "—"


def _pair(row, sign=""):
    return f"{row['nll']:{sign}.5f} / {row['ppl']:{sign}.3f}" if row else "—"


def markdown(groups):
    extra = [(arms, rows) for phase, arms, rows in groups if phase == "controlled"]
    finals = {arm: rows[0] for phase, arm, rows in groups if phase == "control_final"}
    groups = [g for g in groups if g[0] in ("matched", "final")]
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
    for baselines, rows in extra:
        lines += _baseline_section(baselines, rows, finals)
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
            if phase == "control_final":
                writer.writerow(dict(phase="final", mode="off", arm=mode, **rows[0]))
                continue
            if phase == "controlled":
                if rows:
                    baselines = mode
                    cells = (*CELLS, *(("", arm) for arm in baselines))
                    deltas = _deltas(baselines, rows)
                    for i, ((strategy, arm), row) in enumerate(zip(cells, rows)):
                        labels = {
                            "phase": phase,
                            "mode": "next" if i < 4 else "off",
                            "strategy": strategy,
                            "arm": arm,
                        }
                        writer.writerow({**labels, **row})
                        for name in baselines:
                            if (i, name) in deltas:
                                writer.writerow(
                                    {**labels, "contrast": "minus_" + name, **deltas[i, name]}
                                )
                continue
            for (strategy, arm), row in zip(CELLS, rows):
                if row:
                    writer.writerow(dict(phase=phase, mode=mode, strategy=strategy, arm=arm, **row))
            for name, row in _effects(rows).items():
                writer.writerow(dict(phase=phase, mode=mode, contrast=name, **row))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_inputs(parser)
    parser.add_argument(
        "--csv", type=Path, help="Optional long-form CSV of metrics and differences"
    )
    args = parser.parse_args(argv)
    try:
        if args.files:
            paths = [p / "metrics.json" if p.is_dir() else p for p in args.files]
            if args.csv and any(args.csv.resolve() == p.resolve() for p in paths):
                parser.error("CSV would overwrite an input file")
        reports = read_reports(args.files, args.plain, args.token)
        # A missing optional fifth report has no arm metadata. Report the
        # requested name below and keep the four-run summary unchanged.
        groups = compare(reports[:4] if len(reports) == 5 and reports[-1] is None else reports)
        text = markdown(groups)
        labels = list(LABELS)
        if args.plain:
            labels.append("Plain")
        if args.token:
            labels.append("Token only")
        missing = [label for label, report in zip(labels, reports) if report is None]
        if missing:
            text += "\n\nAwaiting public metrics for " + ", ".join(missing) + "."
        if args.csv:
            write_csv(args.csv, groups)
        print(text)
    except (OSError, URLError, ValueError, KeyError, TypeError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
