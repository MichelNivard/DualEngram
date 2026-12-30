"""Compare the eight DualEngram models at common evaluations and at each endpoint.

Read public metrics with python eight.py --out results. For an offline comparison,
pass --local DIR containing DIR/<model>/metrics.json for the names in NAMES.
"""

import argparse
import csv
import json
from pathlib import Path

import compare

LABELS = {
    **compare.CONTROL_NAMES,
    "mean-sentence": "Mean sentence",
    "mean-both": "Mean both",
    "sampled-sentence": "Sampled sentence",
    "sampled-both": "Sampled both",
    "learned-sentence": "Learned sentence",
    "learned-both": "Learned both",
}
NAMES = tuple(LABELS)
REPOS = {
    **compare.CONTROL_REPOS,
    **{"-".join(cell): repo for cell, repo in zip(compare.CELLS, compare.REPOS)},
    "learned-sentence": "MichelNivard/DualEngram-100M-Sentence-Learned",
    "learned-both": "MichelNivard/DualEngram-100M-Both-Learned",
}
FIELDS = (
    "phase",
    "model",
    "mode",
    "tokens",
    "n",
    "starts",
    "step",
    "elapsed_s",
    "nll",
    "ppl",
    "first_nll",
    "accuracy",
    "reference",
    "reference_tokens",
    "ppl_pct",
    "nll_delta",
    "first_nll_delta",
    "frozen_mean",
    "mean_tokens",
    "ppl_pct_vs_mean",
    "first_nll_delta_vs_mean",
)


def load_reports(local=None):
    """Missing local files or public 404s represent runs with no published metrics yet."""
    if local is None:
        return {name: compare.read_public(REPOS[name]) for name in NAMES}
    reports = {}
    for name in NAMES:
        path = Path(local) / name / "metrics.json"
        reports[name] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    return reports


def normal(name):
    return "off" if name in compare.CONTROL_NAMES else "next"


def _snapshot(report):
    # train.py logs training steps 20 and 50, with the first assessment at
    # step 25. A progress upload between steps 25 and 50 can still say 20.
    rows = report.get("evaluations", [])
    if report.get("step") == 20 and len(rows) == 1 and rows[0].get("step") == 25:
        row = rows[0]
        if row.get("tokens", 0) * 20 == report["tokens"] * 25:
            return {**report, **{k: row[k] for k in ("step", "tokens", "elapsed_s") if k in row}}
    return report


def index(report, name):
    """Return all interim (training exposure, evaluation size) scores and final modes."""
    if name not in NAMES:
        raise ValueError(f"Unknown model {name}")
    if report is None:
        return {}, {}
    strategy, _, arm = name.rpartition("-")
    if report.get("arm") != arm:
        raise ValueError(f"Incorrect arm for {name}")
    if report.get("tokens") == 0 and not report.get("evaluations"):
        return {}, {}
    report = _snapshot(report)
    stats = report.get("stats", {})
    bank = stats.get("bank") or {}
    markers = [stats.get(key, 0) for key in ("learned_rows", "sentence_table")]
    if strategy == "learned":
        if not all(type(v) is int and v > 0 for v in markers) or bank.get("strategy") != "mean":
            raise ValueError(f"Expected learned values on mean addresses for {name}")
        if any(r["mode"] not in ("next", "off", "shuffled") for r in report["evaluations"]):
            raise ValueError(f"Invalid learned evaluation mode for {name}")
        strategy = "mean"
    elif any(markers):
        raise ValueError(f"Unexpected learned values in {name}")
    interim, final = compare._index(report, (strategy, arm))
    if final and (normal(name) not in final or report.get("final") is False):
        raise ValueError(f"Inconsistent terminal modes for {name}")
    for raw in report["evaluations"]:
        key, mode = (raw["tokens"], raw["n"]), raw["mode"]
        if mode == normal(name) and key in interim:
            row = interim[key]
        elif mode in final and raw["tokens"] == report["tokens"]:
            row = final[mode]
        else:
            raise ValueError(f"Unexpected ablation before the end of {name}")
        row.update({field: raw[field] for field in ("step", "elapsed_s") if field in raw})
    return interim, final


def prepare(reports):
    """Intersect all eight interim series, retaining each run's separate terminal results."""
    stats = [(reports.get(name) or {}).get("stats", {}) for name in NAMES]
    for field in ("data_revision", "encoder_revision", "context", "batch"):
        if len({s.get(field) for s in stats} - {None}) > 1:
            raise ValueError(f"Different {field} values across runs")
    if len({(s.get("bank") or {}).get("fingerprint") for s in stats} - {None}) > 1:
        raise ValueError("Reference codebook fingerprints differ")
    interim, finals, boundaries = {}, {}, {}
    for name in NAMES:
        interim[name], finals[name] = index(reports.get(name), name)
        for row in (*interim[name].values(), *finals[name].values()):
            if "starts" in row:
                compare._check_boundaries([boundaries.setdefault(row["n"], row), row])
    common = set.intersection(*(set(series) for series in interim.values()))
    matched = {key: {name: interim[name][key] for name in NAMES} for key in sorted(common)}
    return matched, finals


def _reference(name):
    if name == "plain":
        return None
    return "token" if name.endswith("-both") else "plain"


def _difference(row, other, key):
    if key in row and key in other:
        return row[key] - other[key]


def _pct(row, other):
    return 100 * (row["ppl"] / other["ppl"] - 1)


def _record(phase, name, mode, score, scores):
    row = dict(phase=phase, model=name, mode=mode, **score)
    ablation = mode != normal(name)
    ref = name if ablation else _reference(name)
    if ref in scores and scores[ref]["n"] == row["n"]:
        other = scores[ref]
        row.update(
            reference=ref,
            reference_tokens=other["tokens"],
            ppl_pct=_pct(row, other),
            nll_delta=_difference(row, other, "nll"),
            first_nll_delta=_difference(row, other, "first_nll"),
        )
    if name.startswith("learned-") and not ablation:
        mean = name.replace("learned-", "mean-")
        if mean in scores and scores[mean]["n"] == row["n"]:
            other = scores[mean]
            row.update(
                frozen_mean=mean,
                mean_tokens=other["tokens"],
                ppl_pct_vs_mean=_pct(row, other),
                first_nll_delta_vs_mean=_difference(row, other, "first_nll"),
            )
    return row


def records(matched, finals):
    """Long-form observations. Each intervention uses its own model's normal final as reference."""
    for scores in matched.values():
        for name, score in scores.items():
            yield _record("matched", name, normal(name), score, scores)
    terminal = {name: end[normal(name)] for name, end in finals.items() if end}
    for name, end in finals.items():
        for mode in compare.MODES:
            if mode in end:
                yield _record("final", name, mode, end[mode], terminal)


def _fmt(value, spec):
    return "—" if value is None else format(value, spec)


def _table(rows, ablation=False):
    heading = "Read" if ablation else "Control"
    extra = "" if ablation else " vs mean |"
    lines = [
        f"| Model | Train tokens | Eval tokens | Starts | NLL | PPL | First NLL | {heading} | ΔPPL |{extra}",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |"
        + ("" if ablation else " ---: |"),
    ]
    for row in rows:
        ref = row["mode"] if ablation else LABELS.get(row.get("reference"), "—")
        cols = [
            LABELS[row["model"]],
            f"{row['tokens']:,}",
            f"{row['n']:,}",
            _fmt(row.get("starts"), ","),
            f"{row['nll']:.5f}",
            f"{row['ppl']:.3f}",
            _fmt(row.get("first_nll"), ".5f"),
            ref,
            _percent(row.get("ppl_pct")),
        ]
        if not ablation:
            cols.append(_percent(row.get("ppl_pct_vs_mean")))
        lines.append("| " + " | ".join(cols) + " |")
    return lines


def _percent(value):
    return "—" if value is None else f"{value:+.2f}%"


def markdown(reports, matched, finals):
    lines = [
        "# DualEngram · eight-model comparison",
        "",
        (
            "Lower perplexity (PPL) and negative log likelihood (NLL, nats) are better. "
            "First NLL covers the first token after a detected sentence boundary within a document. "
            "ΔPPL is 100 × (row PPL / control PPL − 1). Negative values favor the row. "
            "The last column compares learned values with frozen means on the same address index."
        ),
        "",
        (
            "Sentence models use sentence memory alone. Both models also use token memory. "
            "Mean and sampled models read frozen successors. Learned models train values "
            "at fixed addresses. The Token only control keeps its token table active in off mode."
        ),
        "",
        "## Latest matched interim evaluation",
        "",
        (
            "Each interim comparison requires the same training token count and held-out "
            "prefix length across all eight runs. "
            "The learning-rate schedule depends on time, so rates can differ at equal exposure. "
            "These single runs give descriptive differences."
        ),
        "",
    ]
    if matched:
        key = max(matched)
        lines += _table(records({key: matched[key]}, {}))
    else:
        lines += ["No shared interim evaluation across all eight models yet."]
    final_rows = list(records({}, finals))
    normal_rows = [r for r in final_rows if r["mode"] == normal(r["model"])]
    ablations = [r for r in final_rows if r["mode"] != normal(r["model"])]
    lines += [
        "",
        "## Final evaluations",
        "",
        (
            "Final training exposures can differ under a time budget. Percentages compare only "
            "equal held-out prefix lengths. The CSV gives the exact exposure of each reference."
        ),
        "",
    ]
    lines += _table(normal_rows) if normal_rows else ["No terminal scores available yet."]
    if ablations:
        lines += [
            "",
            "## Final sentence-memory interventions",
            "",
            (
                "Each ΔPPL compares the changed read with that same checkpoint’s normal next read. "
                "Off bypasses sentence retrieval. Shuffled permutes values. Key reads addresses "
                "and mean reads page averages. Dual models keep token memory active."
            ),
            "",
        ]
        lines += _table(ablations, ablation=True)
    if matched:
        lines += [
            "",
            "## All matched interim perplexities",
            "",
            "| Train tokens | Eval tokens | " + " | ".join(LABELS.values()) + " |",
            "|" + " ---: |" * (len(NAMES) + 2),
        ]
        for (tokens, n), scores in matched.items():
            values = " | ".join(f"{scores[name]['ppl']:.3f}" for name in NAMES)
            lines.append(f"| {tokens:,} | {n:,} | {values} |")
    lines += [
        "",
        "## Report status",
        "",
        "| Model | State | Reported training tokens | Elapsed seconds | Budget seconds |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for name in NAMES:
        report = _snapshot(reports.get(name) or {})
        state = "Final" if finals[name] else "Progress" if report else "Unavailable"
        link = f"[{LABELS[name]}](https://huggingface.co/{REPOS[name]})"
        lines.append(
            f"| {link} | {state} | {_fmt(report.get('tokens'), ',')} | "
            f"{_fmt(report.get('elapsed_s'), ',.1f')} | "
            f"{_fmt(report.get('stats', {}).get('max_seconds'), ',')} |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("."))
    parser.add_argument("--local", type=Path, help="Local parent of the eight run directories")
    args = parser.parse_args(argv)
    reports = load_reports(args.local)
    matched, finals = prepare(reports)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "RESULTS.md").write_text(markdown(reports, matched, finals), encoding="utf-8")
    with (args.out / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records(matched, finals))


if __name__ == "__main__":
    main()
