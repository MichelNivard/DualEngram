"""Follow DualEngram's layer-2 token control and Model E from public or local metrics.

python compare_e.py --status
python compare_e.py --out results
python compare_e.py --local runs --out results
python compare_e.py --files control/metrics.json model_e/metrics.json --out results

Local mode reads runs/{token-l2,token-e}/metrics.json and never contacts the Hub.
Only the figure requires Matplotlib. No model weights or GPU are needed.
"""

import argparse
import csv
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import compare
from eight import _snapshot

BASE, EXTRA = MODELS = ("token-l2", "token-e")
REPOS = {
    BASE: "MichelNivard/DualEngram-100M-Token-L2",
    EXTRA: "MichelNivard/DualEngram-100M-Token-E",
}
LABELS = {BASE: "Token L2", EXTRA: "Model E"}
MODES = {
    "next": "Full model",
    "no_fast": "Fast memory disabled",
    "no_expert": "Persistent experts disabled",
    "off": "Both additions disabled",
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
    "nll_delta",
    "ppl_pct",
    "first_nll_delta",
    "accuracy_pp",
)


def load_reports(local=None, files=None):
    if local is None and not files:
        return {name: compare.read_public(repo) for name, repo in REPOS.items()}
    paths = files or [Path(local) / name / "metrics.json" for name in MODELS]
    reports = {}
    for name, path in zip(MODELS, paths, strict=True):
        path = Path(path)
        if path.is_dir():
            path /= "metrics.json"
        if not files and not path.exists():
            reports[name] = None
        else:
            reports[name] = json.loads(path.read_text(encoding="utf-8"))
    return reports


@dataclass
class Panel:
    reports: dict
    interim: dict
    finals: dict
    target_steps: int = 0
    step_tokens: int = 0

    @property
    def matched(self):
        return sorted(self.interim[BASE].keys() & self.interim[EXTRA].keys())

    @property
    def target_tokens(self):
        return self.target_steps * self.step_tokens

    @property
    def warmup(self):
        return min(180, max(1, self.target_steps // 12))

    @property
    def short(self):
        """A job can reach its wall-clock cap before its planned step count."""
        return [
            name
            for name, end in self.finals.items()
            if end and end["next"]["tokens"] < self.target_tokens
        ]


def _check_schedule(panel):
    """Audit the shared optimizer schedule without importing torch or train.py."""
    active = [r for r in panel.reports.values() if r]
    if not active:
        return
    targets = [r["stats"].get("target_steps", 0) for r in active]
    if any(type(t) is not int or t < 0 for t in targets) or len(set(targets)) != 1:
        raise ValueError("Invalid or different target_steps across runs")
    panel.target_steps = targets[0]
    if not panel.target_steps:
        return
    if len({r["tokens"] for r in active}) == 1 and len(
        {r["stats"].get("training_sha256") for r in active}
    ) != 1:
        raise ValueError("Different training streams at equal token counts")
    # Microbatch and accumulation can trade off while tokens per update stay fixed.
    for field in ("seed", "data_revision", "muon_lr", "adam_lr", "slot_lr"):
        if len({r["stats"].get(field) for r in active}) != 1:
            raise ValueError(f"Different {field} across runs")
    for report in active:
        stats = report["stats"]
        size = math.prod(
            compare._positive(stats.get(k), k)
            for k in ("batch", "accumulation", "context")
        )
        if panel.step_tokens and size != panel.step_tokens:
            raise ValueError("Different token counts per optimizer step")
        panel.step_tokens = size
        history = report.get("history", [])
        for row in [report, *report["evaluations"], *history]:
            t = row["tokens"]
            if (
                type(t) is not int
                or not 0 <= t <= panel.target_tokens
                or t % size
                or row.get("step", t // size) != t // size
            ):
                raise ValueError("Step and token counts disagree with the schedule")
        # train.py computes fraction() before each step and logs the completed
        # step number. The publisher preserves six decimal places.
        for row in history:
            if row.get("lr_fraction") is None:
                continue
            step = row["tokens"] // size
            progress = (step - 1) / panel.target_steps
            phase = max(0, (progress - 0.65) / 0.35)
            expected = min(1, step / panel.warmup) * (
                0.55 + 0.45 * math.cos(math.pi * phase)
            )
            if not math.isclose(row["lr_fraction"], expected, abs_tol=1e-6):
                raise ValueError(f"Unexpected learning rate at step {step}")


def prepare(reports):
    """Align interim rows by exposure and validation prefix, keeping endpoints separate."""
    reports = {m: _snapshot(reports[m]) if reports.get(m) else {} for m in MODELS}
    interim, finals = ({m: {} for m in MODELS} for _ in range(2))
    boundaries, shared = {}, {}
    for name, report in reports.items():
        if not report:
            continue
        stats = report["stats"]
        if (
            report.get("arm") != "token"
            or stats.get("token_layer") != 2
            or stats.get("layer_e") != (name == EXTRA)
        ):
            raise ValueError(f"Wrong model for {name}. Check layer and input order.")
        for field in ("data_revision", "context", "seed", "token_table"):
            value = stats.get(field)
            if value is not None and value != shared.setdefault(field, value):
                raise ValueError(f"Different {field} across runs")
        end = report["tokens"]
        rows = report["evaluations"]
        # The publisher puts the final flag on the report. An older endpoint
        # can be recognized by its larger validation prefix at the last step.
        sizes = [r["n"] for r in rows if r["tokens"] == end]
        is_final = report.get("final", stats.get("final", 1_048_576 in sizes))
        if is_final and not sizes:
            raise ValueError("Missing terminal evaluation")
        for raw in rows:
            mode = raw["mode"]
            row = compare._score(raw)
            for field in ("step", "elapsed_s"):
                if raw.get(field) is not None:
                    if not math.isfinite(raw[field]) or raw[field] < 0:
                        raise ValueError(f"Invalid {field}")
                    row[field] = raw[field]
            t, n = row["tokens"], row["n"]
            if t > end or mode not in MODES or (name == BASE and mode != "next"):
                raise ValueError(f"Unexpected score for {name}")
            if "starts" in row:
                compare._check_boundaries([boundaries.setdefault(n, row), row])
            if is_final and t == end and n == max(sizes):
                target, key = finals[name], mode
            elif mode == "next":
                target, key = interim[name], (t, n)
            else:
                raise ValueError(
                    "Memory interventions must use the final evaluation set"
                )
            if target.setdefault(key, row) != row:
                raise ValueError(f"Conflicting evaluations for {name} at {t} tokens")
        if is_final and "next" not in finals[name]:
            raise ValueError("Missing normal final evaluation")
    panel = Panel(reports, interim, finals)
    _check_schedule(panel)
    return panel


def _record(phase, name, mode, row, ref=None, source=BASE):
    data = dict(phase=phase, model=name, mode=mode, **row)
    if ref and ref["n"] == row["n"]:
        data.update(
            reference=source,
            reference_tokens=ref["tokens"],
            nll_delta=row["nll"] - ref["nll"],
            ppl_pct=100 * (row["ppl"] / ref["ppl"] - 1),
        )
        if "first_nll" in ref and "first_nll" in row:
            data["first_nll_delta"] = row["first_nll"] - ref["first_nll"]
        if "accuracy" in ref and "accuracy" in row:
            data["accuracy_pp"] = 100 * (row["accuracy"] - ref["accuracy"])
    return data


def records(panel):
    """Export all observed scores including unmatched observations during training."""
    for key in sorted(panel.interim[BASE].keys() | panel.interim[EXTRA].keys()):
        for name in MODELS:
            row = panel.interim[name].get(key)
            if row:
                ref = panel.interim[BASE].get(key) if name == EXTRA else None
                yield _record("interim", name, "next", row, ref)
    for name in MODELS:
        for mode in MODES:
            row = panel.finals[name].get(mode)
            if row:
                source = BASE if mode == "next" else EXTRA
                ref = panel.finals[source].get("next") if name == EXTRA else None
                if source == BASE and panel.short:
                    ref = None
                yield _record("final", name, mode, row, ref, source)


def _fmt(number, spec):
    return "—" if number is None else format(number, spec)


def _delta(row):
    return f"{row['ppl_pct']:+.2f}%" if row.get("ppl_pct") is not None else "—"


def _table(rows):
    lines = [
        "| Model | Train tokens | Eval tokens | NLL | ΔNLL | PPL | ΔPPL | Accuracy | First NLL |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        label = LABELS[row["model"]] if row["mode"] == "next" else MODES[row["mode"]]
        lines.append(
            f"| {label} | {row['tokens']:,} | {row['n']:,} | {row['nll']:.5f} | "
            f"{_fmt(row.get('nll_delta'), '+.5f')} | "
            f"{row['ppl']:.3f} | {_delta(row)} | {_fmt(row.get('accuracy'), '.2%')} | "
            f"{_fmt(row.get('first_nll'), '.5f')} |"
        )
    return lines


def markdown(panel, figure=False):
    lines = [
        "# DualEngram · Token layer 2 and Model E",
        "",
        (
            "Both models use the same token Engram in block 2. Model E adds shared persistent "
            "experts and fast document memory. The scores below come from one run per model."
        ),
    ]
    if panel.target_steps:
        lines += [
            "",
            (
                f"The training plan starts at step 0 and targets {panel.target_steps:,} updates "
                f"of {panel.step_tokens:,} tokens each ({panel.target_tokens:,} training tokens). "
                f"The step schedule uses a {panel.warmup:,}-step linear warmup, a plateau through "
                "65% of training and a cosine cooldown toward 10% of the peak rate over the last 35%."
            ),
        ]
    lines += [
        "",
        "| Model | Report | Training tokens | Elapsed seconds | Budget seconds | Tokens/s | Peak GB |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, r in panel.reports.items():
        state = (
            "Final" if panel.finals[name] else "Progress" if r else "Awaiting metrics"
        )
        if name in panel.short:
            state = "Stopped early"
        peak = r["peak_bytes"] / 1e9 if r.get("peak_bytes") else r.get("peak_gb")
        rate = r["tokens"] / r["elapsed_s"] if r.get("elapsed_s") else None
        lines.append(
            f"| [{LABELS[name]}](https://huggingface.co/{REPOS[name]}) | {state} | "
            f"{_fmt(r.get('tokens'), ',')} | {_fmt(r.get('elapsed_s'), ',.1f')} | "
            f"{_fmt(r.get('stats', {}).get('max_seconds'), ',')} | {_fmt(rate, ',.0f')} | "
            f"{_fmt(peak, '.2f')} |"
        )
    lines += [
        "",
        "Throughput includes setup and validation. Peak GB measures GPU memory allocated by PyTorch.",
    ]
    used = panel.reports[EXTRA].get("expert_used")
    if used is not None:
        lines += [
            "",
            f"Model E reports {used:,} distinct expert rows with a nonzero optimizer moment.",
        ]
    lines += [
        "",
        (
            "Negative log likelihood (NLL) is in nats per token. First NLL covers tokens "
            "immediately after sentence boundaries. Negative ΔNLL and ΔPPL favor Model E "
            "over Token L2 on the same held-out prefix."
        ),
        "",
        "## Latest shared interim evaluation",
        "",
    ]
    rows = list(records(panel))
    common = panel.matched
    if common:
        lines += _table(
            r
            for r in rows
            if r["phase"] == "interim" and (r["tokens"], r["n"]) == common[-1]
        )
        schedule_note = (
            "Both runs use the same warmup and cooldown at the same token counts."
            if panel.target_steps
            else "Learning rates can differ at equal exposure because the cooldown follows elapsed time."
        )
        lines += [
            "",
            (
                f"Matched {len(common)} evaluations exactly by training tokens and held-out length. "
                f"{schedule_note}"
            ),
        ]
    else:
        lines += ["Waiting for a common evaluation."]
    lines += ["", "## Final checkpoints", ""]
    normal = [r for r in rows if r["phase"] == "final" and r["mode"] == "next"]
    if normal:
        lines += _table(normal)
        if panel.short:
            note = "A run ended before the target. The terminal comparison is withheld."
        elif len(normal) < 2:
            note = "Waiting for the other final checkpoint."
        elif "nll_delta" not in normal[1]:
            note = (
                "Final validation lengths differ. The terminal comparison is withheld."
            )
        elif panel.target_steps:
            control, full = normal
            note = (
                f"Both models reached {panel.target_tokens:,} training tokens and were evaluated on "
                f"{full['n']:,} held-out tokens. Model E minus Token L2 gives "
                f"{full['nll_delta']:+.5f} nats per token and "
                f"{full['ppl'] - control['ppl']:+.3f} perplexity ({_delta(full)})."
            )
            if "accuracy_pp" in full:
                note += f" Top-1 accuracy changed by {full['accuracy_pp']:+.3f} percentage points."
        else:
            note = (
                "Training totals can differ under the time limit. Compare scores within each table. "
                "Final evaluations use a separate held-out prefix length."
            )
        lines += ["", note]
    else:
        lines += ["No final scores available yet."]
    ablations = [r for r in rows if r["mode"] != "next"]
    if ablations:
        lines += [
            "",
            "## Model E with memories disabled",
            "",
            (
                "Here ΔPPL is relative to the full Model E checkpoint. Token memory stays on. "
                "Changes measure reliance at inference with fixed weights."
            ),
            "",
            *_table(ablations),
        ]
    if figure:
        lines += [
            "",
            "![Interim validation loss by training tokens and time](comparison-e.png)",
        ]
    lines += ["", "[All measurements and comparisons](comparison-e.csv)"]
    return "\n".join(lines) + "\n"


def draw(panel, minimum=None):
    """Use one held-out prefix for all curves. Never join terminal and interim scores."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    sizes = Counter(n for rows in panel.interim.values() for _, n in rows)
    if not sizes:
        return None
    n = panel.matched[-1][1] if panel.matched else sizes.most_common(1)[0][0]
    common = [t for t, size in panel.matched if size == n]
    if minimum is None:
        minimum = 100_000_000 if common and common[-1] >= 100_000_000 else 0
    curves = {
        m: {
            t: r
            for (t, count), r in sorted(panel.interim[m].items())
            if count == n and t >= minimum
        }
        for m in MODELS
    }
    if not any(curves.values()):
        return None
    ink, muted, rule = "#102D43", "#456175", "#D6E1E9"
    styles = {BASE: ("#245B97", "o"), EXTRA: ("#BD511D", "s")}
    fig = Figure(figsize=(14, 8.6), facecolor="white", dpi=100)
    FigureCanvasAgg(fig)

    def label(x, y, s, size=12, color=muted, weight="normal", ha="left"):
        fig.text(x, y, s, fontsize=size, weight=weight, color=color, ha=ha, va="center")

    def divider(y, start=0.045, stop=0.958):
        fig.add_artist(
            Line2D([start, stop], [y, y], transform=fig.transFigure, color=rule)
        )

    label(0.045, 0.946, "DualEngram 100M  /  Layer 2", 23, ink, "bold")
    label(
        0.045,
        0.895,
        f"FineWeb-Edu    ·    Validation on {n:,} tokens    ·    Lower loss is better",
    )
    for x, name in zip((0.705, 0.855), MODELS):
        color, marker = styles[name]
        fig.add_artist(
            Line2D(
                [x, x + 0.022],
                [0.932] * 2,
                color=color,
                marker=marker,
                lw=2.2,
                markersize=5,
                transform=fig.transFigure,
            )
        )
        label(x + 0.031, 0.932, LABELS[name], 13, color, "bold")
    divider(0.855)
    axes = []
    end = max(max(s) for s in curves.values() if s)
    scale, unit = (1e9, "billions") if end >= 1e9 else (1e6, "millions")
    for i, (x, y, title) in enumerate(
        (
            (0.079, 0.515, "Validation loss by training tokens"),
            (0.562, 0.515, "Loss by elapsed time"),
            (0.079, 0.146, "Model E perplexity change at equal exposure"),
        )
    ):
        label(x, y + 0.288, title, 14, ink, "bold")
        ax = fig.add_axes(
            (x, y, 0.396, 0.242),
            sharey=axes[0] if i == 1 else None,
            sharex=axes[0] if i == 2 else None,
        )
        axes.append(ax)
        ax.set_axisbelow(True)
        if panel.target_steps and i != 1 and end > 0.65 * panel.target_tokens:
            ax.axvspan(
                0.65 * panel.target_tokens / scale,
                end / scale,
                color="#EDF3F8",
                linewidth=0,
                zorder=-1,
            )
        ax.grid(axis="y", color=rule, linewidth=1)
        ax.tick_params(axis="both", colors=muted, labelsize=10, length=0, pad=5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.get_major_formatter().set_useOffset(False)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.margins(x=0.036, y=0.10)
        ax.set_xlabel(
            "Elapsed minutes" if i == 1 else f"Training tokens ({unit})",
            color=muted,
            labelpad=5,
            size=11,
        )
        if i < 2:
            ax.set_ylabel("NLL  (nats/token)", size=11, color=muted, labelpad=7)
            for name in MODELS:
                color, marker = styles[name]
                pts = [
                    (r["elapsed_s"] / 60 if i else t / scale, r["nll"])
                    for t, r in curves[name].items()
                    if not i or "elapsed_s" in r
                ]
                if pts:
                    xs, ys = zip(*pts)
                    ax.plot(
                        xs,
                        ys,
                        color=color,
                        marker=marker,
                        lw=2.3,
                        markersize=4.4,
                        markerfacecolor="white" if i == 0 and name == BASE else color,
                    )
            if not ax.lines:
                ax.set_xticks([])
                ax.text(
                    0.5,
                    0.5,
                    "Elapsed times unavailable",
                    transform=ax.transAxes,
                    color=muted,
                    ha="center",
                )
    diff = axes[-1]
    diff.yaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f"{v:g}%".replace("-", "−"))
    )
    diff.axhline(0, color="#91AABD", lw=1.35)
    paired = [
        r
        for r in records(panel)
        if r["phase"] == "interim"
        and "ppl_pct" in r
        and r["n"] == n
        and r["tokens"] >= minimum
    ]
    if paired:
        diff.plot(
            [r["tokens"] / scale for r in paired],
            [r["ppl_pct"] for r in paired],
            color="#007564",
            marker="o",
            markersize=4,
            lw=2.3,
        )
    else:
        diff.text(
            0.5,
            0.75,
            "Waiting for a shared checkpoint",
            color=muted,
            transform=diff.transAxes,
            ha="center",
        )

    def summary(y, title, entries):
        label(0.562, y, title, 14, ink, "bold")
        positions = (0.562, 0.771, 0.83, 0.894, 0.958)
        for x, s in zip(positions, ("Model", "Tokens", "NLL", "PPL", "ΔPPL")):
            label(x, y - 0.041, s, 11, ha="left" if x == positions[0] else "right")
        divider(y - 0.063, 0.562)
        for j, name in enumerate(MODELS):
            row = entries.get(name, {})
            t = row.get("tokens")
            tokens = (
                (f"{t / 1e9:.3f}B" if t >= 1e9 else f"{t / 1e6:.2f}M") if t else "—"
            )
            cells = (
                LABELS[name],
                tokens,
                _fmt(row.get("nll"), ".4f"),
                _fmt(row.get("ppl"), ".3f"),
                _delta(row),
            )
            for k, (x, s) in enumerate(zip(positions, cells)):
                label(
                    x,
                    y - 0.09 - j * 0.038,
                    s,
                    11.6,
                    styles[name][0] if k == 0 else ink,
                    "bold" if k == 0 else "normal",
                    "left" if k == 0 else "right",
                )

    final = {
        r["model"]: r
        for r in records(panel)
        if r["phase"] == "final" and r["mode"] == "next"
    }
    last = paired[-1]["tokens"] if paired else None
    latest = {m: rows[max(rows)] for m, rows in curves.items() if rows}
    matched = {BASE: curves[BASE][last], EXTRA: paired[-1]} if paired else {}
    summary(0.434, "Latest shared checkpoint", matched)
    summary(
        0.254,
        "Stopped before target"
        if panel.short
        else "Final checkpoints"
        if final
        else "Latest per model",
        final or latest,
    )
    divider(0.082)
    if panel.target_steps:
        note = (
            f"Target of {panel.target_tokens:,} tokens. Warmup over {panel.warmup:,} steps. "
            "Cosine cooldown over the final 35% of steps."
        )
        if end > 0.65 * panel.target_tokens:
            note += " Shading marks cooldown."
    else:
        note = "Matched points share training token counts. The learning rate follows elapsed time."
    label(
        0.045,
        0.055,
        "Negative ΔPPL favors Model E. " + note,
        10.9,
    )
    sizes = {r["n"] for r in final.values()}
    if len(sizes) == 1:
        caption = f"Final scores use {next(iter(sizes)):,} held-out tokens."
        if not panel.target_steps:
            caption += " Training totals can differ."
        elif len(final) == 2 and not panel.short:
            caption += (
                f" Final ΔNLL is {final[EXTRA]['nll_delta']:+.5f} nats per token."
            )
    elif sizes:
        caption = "Final validation sizes differ. No paired endpoint score."
    else:
        caption = "Curves show interim evaluations only. Lines connect observed scores."
    label(0.045, 0.025, caption + " Elapsed time includes setup and validation.", 10.9)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--local", type=Path, help="Parent of token-l2 and token-e directories"
    )
    source.add_argument(
        "--files",
        type=Path,
        nargs=2,
        metavar=("TOKEN_L2", "TOKEN_E"),
        help="Metrics files or directories in control, E order",
    )
    parser.add_argument("--out", type=Path, default=Path("."))
    parser.add_argument(
        "--min-tokens",
        type=int,
        help="First training count shown in plots. Use 0 for warmup.",
    )
    parser.add_argument(
        "--status", action="store_true", help="Print status only, without writing files"
    )
    parser.add_argument("--no-plot", action="store_true", help="Skip Matplotlib")
    args = parser.parse_args(argv)
    panel = prepare(load_reports(args.local, args.files))
    if args.status:
        print(markdown(panel).split("[All measurements")[0].rstrip())
        return
    args.out.mkdir(parents=True, exist_ok=True)
    fig = None if args.no_plot else draw(panel, args.min_tokens)
    if fig is not None:
        fig.savefig(args.out / "comparison-e.png", dpi=180)
    report = markdown(panel, fig is not None)
    (args.out / "RESULTS-E.md").write_text(report, encoding="utf-8")
    with (args.out / "comparison-e.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records(panel))
    print(report, end="")


if __name__ == "__main__":
    main()
