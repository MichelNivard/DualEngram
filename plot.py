"""One publication figure for DualEngram and the optional controls.

python plot.py --out comparison.png
python plot.py --plain --token --out six-runs.png
python plot.py sentence-sampled both-sampled sentence both plain token --out comparison.svg

Uses the public reports when no paths are given. Local arguments accept
directories or JSON files in compare.py order. Requires Matplotlib.
"""

import argparse
from pathlib import Path

import compare
import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator

# One visual grammar across the curves, legend and table columns.
INK, MUTED, RULE = "#132D3F", "#496075", "#D9E2EA"
BLUE, RUST = "#125E9E", "#AE4E14"
BETTER, WORSE = "#65BFBD", "#F19873"
MODES = {
    "off": "Retrieval off",
    "shuffled": "Shuffle values",
    "key": "Read keys",
    "mean": "Page means",
}


def _style(i, controls):
    if i >= 4:
        plain = controls[i - 4] == "plain"
        return {
            "color": "#344151" if plain else "#147C68",
            "linewidth": 1.8,
            "linestyle": (0, (1.2, 1.7)) if plain else (0, (4, 1.6, 1.2, 1.6)),
            "marker": "^" if plain else "D",
            "markersize": 5.5,
            "markeredgewidth": 1.0,
        }
    strategy, arm = compare.CELLS[i]
    color = BLUE if strategy == "sampled" else RUST
    dual = arm == "both"
    return {
        "color": color,
        "linewidth": 2.1,
        "linestyle": "-" if dual else (0, (4, 2.4)),
        "marker": "s" if dual else "o",
        "markersize": 5.0 if dual else 7.3,
        "markerfacecolor": color if dual else "none",
        "markeredgecolor": color,
        "markeredgewidth": 1.6,
    }


def prepare(reports, minimum):
    """Align the same validation prefix at common training checkpoints.

    Favor the evaluation size covering the most matched checkpoints, breaking
    ties by the latest training count and then the largest validation size.
    """
    if any(r is None for r in reports):
        raise ValueError("Waiting for metrics from all requested runs")
    groups = compare.compare(reports)
    indices = [index for index, _ in compare.indexed_reports(reports)]
    common = set.intersection(*(set(i) for i in indices))
    by_n = {}
    for tokens, n in sorted(common):
        if tokens >= minimum:
            by_n.setdefault(n, []).append(tokens)
    if not by_n:
        raise ValueError(
            f"No common interim evaluation at or above {minimum:,} tokens. "
            "For a short run, try --min-tokens 0."
        )
    size = max(by_n, key=lambda n: (len(by_n[n]), by_n[n][-1], n))
    tokens = by_n[size]
    matched = [[idx[t, size] for idx in indices] for t in tokens]
    for rows in matched:
        compare._check_boundaries(rows)
    nll = np.array([[r["nll"] for r in rows] for rows in matched])
    ppl = np.array([[r["ppl"] for r in rows] for rows in matched])
    final = {mode: rows for phase, mode, rows in groups if phase == "final"}
    normal = final.get("next", [None] * 4)
    deltas = np.full((len(MODES), 4), np.nan)
    for j, mode in enumerate(MODES):
        for i, (base, row) in enumerate(zip(normal, final.get(mode, [None] * 4))):
            if not base or not row:
                continue
            if (base["tokens"], base["n"], base.get("starts")) != (
                row["tokens"],
                row["n"],
                row.get("starts"),
            ):
                raise ValueError(f"Different evaluation sets for next and {mode}")
            deltas[j, i] = 100 * (row["ppl"] / base["ppl"] - 1)
    # For six runs match on presence of token memory. A single control
    # supplies the common baseline. With four runs use Sampled sentence.
    if len(reports) == 6:
        baseline = ppl[:, [4, 5, 4, 5]]
    elif len(reports) == 5:
        baseline = ppl[:, 4:5]
    else:
        baseline = ppl[:, :1]
    return np.array(tokens), size, nll, 100 * (ppl[:, :4] / baseline - 1), normal, deltas


def _heading(fig, x, y, letter, title):
    fig.text(x, y, letter, fontsize=15, color=BLUE, weight="bold", va="center")
    fig.text(x + 0.024, y, title, fontsize=16, color=INK, weight="bold", va="center")


def _style_axes(ax):
    ax.set_axisbelow(True)
    ax.grid(which="major", axis="y", color=RULE, linewidth=0.9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color("#BDCCD7")
    ax.tick_params(axis="both", colors=MUTED, labelsize=12, length=0, pad=8)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    ax.yaxis.get_major_formatter().set_useOffset(False)


def _token_scale(tokens):
    if tokens[-1] >= 1_000_000_000:
        return 1e9, "billions", "B"
    if tokens[-1] >= 1_000_000:
        return 1e6, "millions", "M"
    return 1e3, "thousands", "k"


def _curves(fig, tokens, nll, delta, controls):
    _heading(fig, 0.041, 0.756, "A", "Held-out negative log-likelihood")
    if len(controls) == 2:
        _heading(fig, 0.041, 0.436, "B", "Perplexity change with sentence memory")
        fig.text(
            0.065,
            0.400,
            "Sentence vs. Plain     /     Both vs. Token only",
            va="center",
            color=MUTED,
            fontsize=12.8,
        )
    else:
        baseline = compare.CONTROL_NAMES[controls[0]] if controls else "sampled sentence only"
        _heading(fig, 0.041, 0.430, "B", f"Perplexity change vs. {baseline}")
    top = fig.add_axes((0.084, 0.488, 0.385, 0.230))
    height = 0.185 if len(controls) == 2 else 0.209
    low = fig.add_axes((0.084, 0.174, 0.385, height), sharex=top)
    scale, units, _ = _token_scale(tokens)
    x = tokens / scale
    for ax in (top, low):
        _style_axes(ax)
        ax.margins(x=0.026, y=0.13)
    # Draw open circles last. Overlapping curves still show both markers.
    stride = max(1, len(tokens) // 16)
    marks = list(range(0, len(x), stride))
    if marks[-1] != len(x) - 1:
        marks.append(len(x) - 1)
    for i in (1, 3, 0, 2, *range(4, nll.shape[1])):
        top.plot(x, nll[:, i], markevery=marks, **_style(i, controls))
        if i < 4:
            low.plot(x, delta[:, i], markevery=marks, **_style(i, controls))
    low.axhline(0, color="#8FA3B2", lw=1.4, zorder=1)
    top.set_ylabel("Nats per token", labelpad=10, color=MUTED)
    low.set_xlabel(f"Training tokens ({units})", labelpad=9, color=MUTED)
    low.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}%"))
    if len(tokens) < 6:
        low.set_xticks(x, [f"{v:.3g}" for v in x])
    else:
        low.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    top.tick_params(labelbottom=False)
    if not np.any(delta):
        low.set_ylim(-0.1, 0.1)


def _change(value):
    if not np.isfinite(value):
        return "—"
    if abs(value) < 0.0005:
        return "0.00%" if value == 0 else "≈0%"
    precision = 3 if abs(value) < 0.01 else 2 if abs(value) < 100 else 1
    return f"{value:+.{precision}f}%".replace("-", "−")


def _finals(fig, normal, deltas):
    _heading(fig, 0.515, 0.756, "C", "Final sentence-memory ablations")
    fig.text(
        0.515,
        0.710,
        "Perplexity change from each model’s normal retrieval",
        fontsize=13.0,
        color=MUTED,
        va="center",
    )
    # Table cells use a common zero-centered linear intensity scale.
    table = fig.add_axes((0.515, 0.178, 0.450, 0.502))
    table.set_xlim(-1.65, 4)
    table.set_ylim(6.32, -1.60)
    table.axis("off")
    for start, label, color in ((0, "Sampled pair", BLUE), (2, "Cluster mean", RUST)):
        table.text(
            start + 1,
            -1.20,
            label,
            va="center",
            ha="center",
            fontsize=14,
            weight="bold",
            color=color,
        )
        table.plot([start + 0.04, start + 1.96], [-0.81, -0.81], color=color, lw=2.1)
    for i, (_, arm) in enumerate(compare.CELLS):
        table.text(
            i + 0.5,
            -0.38,
            "Sentence" if arm == "sentence" else "Both",
            fontsize=12.4,
            color=INK,
            ha="center",
            va="center",
            weight="bold",
        )
    for j, label in enumerate(["Training tokens", "Normal PPL", *MODES.values()]):
        table.text(
            -0.09,
            j + 0.5,
            label,
            ha="right",
            va="center",
            fontsize=12.9,
            weight="semibold" if j >= 2 else "normal",
            color=INK if j >= 2 else MUTED,
        )
    limits = max(1e-10, np.nanmax(np.abs(deltas), initial=0))
    finite = [r for r in normal if r]
    scale, _, suffix = _token_scale(sorted(r["tokens"] for r in finite) or [1e9])
    for i, base in enumerate(normal):
        counts = f"{base['tokens'] / scale:.4g}{suffix}" if base else "—"
        for j, text in enumerate((counts, f"{base['ppl']:.2f}" if base else "—")):
            table.text(i + 0.5, j + 0.5, text, fontsize=13, ha="center", va="center", color=INK)
        for j, value in enumerate(deltas[:, i]):
            neutral = np.array(to_rgb("#F1F4F7"))
            color = to_rgb(BETTER if value < 0 else WORSE)
            pct = abs(value) / limits if np.isfinite(value) else 0
            fill = (1 - pct) * neutral + pct * np.array(color)
            table.add_patch(Rectangle((i + 0.015, j + 2.015), 0.97, 0.97, color=fill, linewidth=0))
            table.text(
                i + 0.5,
                j + 2.5,
                _change(value),
                ha="center",
                va="center",
                color=INK,
                weight="semibold",
                fontsize=12.8,
            )
    table.plot([-1.65, 4], [0.04, 0.04], lw=0.9, color=RULE)
    table.plot([2, 2], [-0.6, 1.83], lw=1.0, color=RULE)
    for x, color, label in (
        (0.515, BETTER, "Lower perplexity"),
        (0.698, WORSE, "Higher perplexity"),
    ):
        fig.add_artist(
            Rectangle(
                (x, 0.143),
                0.012,
                0.021,
                transform=fig.transFigure,
                facecolor=color,
                edgecolor="none",
            )
        )
        fig.text(x + 0.019, 0.154, label, va="center", fontsize=12.2, color=MUTED)
    if not np.all(np.isfinite(deltas)):
        fig.text(0.964, 0.154, "—  Pending", ha="right", va="center", fontsize=12.2, color=MUTED)


def draw(reports, minimum=100_000_000):
    tokens, size, nll, relative, normal, deltas = prepare(reports, minimum)
    controls = compare.controls(reports)
    fig = Figure(figsize=(17.4, 9.8), facecolor="white", dpi=110)
    FigureCanvasAgg(fig)
    fig.text(0.04, 0.944, "DualEngram 100M", va="center", color=INK, fontsize=27, weight="bold")
    seeds = {r.get("stats", {}).get("seed") for r in reports}
    seed_note = "   /   1 shared seed" if len(seeds) == 1 and None not in seeds else ""
    fig.text(
        0.96,
        0.944,
        f"FineWeb-Edu   /   {len(reports)} runs{seed_note}",
        va="center",
        ha="right",
        fontsize=13,
        color=MUTED,
    )
    subtitle = (
        "Each cluster stores one observed sentence pair or the average of all pairs. "
        "Each bank is tested with and without token memory."
    )
    fig.text(
        0.041,
        0.889,
        subtitle,
        va="center",
        color=MUTED,
        fontsize=14,
    )
    labels = [label.replace(" ", " · ") for label in compare.LABELS]
    if not controls:
        labels = [
            label.replace("sentence", "sentence only").replace("both", "both memories")
            for label in labels
        ]
    labels.extend(compare.CONTROL_NAMES[arm] for arm in controls)
    handles = [Line2D([], [], **_style(i, controls)) for i in range(len(reports))]
    fig.legend(
        handles,
        labels,
        loc="center left",
        bbox_to_anchor=(0.040, 0.837, 0.919, 0.001),
        ncol=len(reports),
        frameon=False,
        handlelength=2.35 if controls else 3.0,
        mode="expand",
        borderaxespad=0,
        borderpad=0,
        handletextpad=0.7,
        labelcolor=INK,
        fontsize=12.7 if controls else 13.4,
    )
    for h in (0.797, 0.096):
        fig.add_artist(
            Line2D([0.040, 0.961], [h, h], lw=1.2, color=RULE, transform=fig.transFigure)
        )
    fig.add_artist(
        Line2D([0.491, 0.491], [0.130, 0.77], lw=1, color=RULE, transform=fig.transFigure)
    )
    _curves(fig, tokens, nll, relative, controls)
    _finals(fig, normal, deltas)
    span = (
        f"{len(tokens)} matched checkpoints from {tokens[0]:,} to {tokens[-1]:,} training tokens"
        if len(tokens) > 1
        else f"One matched checkpoint at {tokens[0]:,} training tokens"
    )
    fig.text(
        0.041,
        0.064,
        f"A–B   {span}, scored on {size:,} held-out tokens.",
        fontsize=12.1,
        color=MUTED,
        va="center",
    )
    final_sizes = {r["n"] for r in normal if r}
    size_note = f" on {next(iter(final_sizes)):,} held-out tokens" if len(final_sizes) == 1 else ""
    fig.text(
        0.041,
        0.029,
        f"C      Each intervention uses fixed final weights{size_note}. "
        "Final training totals may differ.",
        va="center",
        fontsize=12.1,
        color=MUTED,
    )
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    compare.add_inputs(parser)
    parser.add_argument(
        "--out", type=Path, default=Path("comparison.png"), help="PNG, SVG or PDF figure"
    )
    parser.add_argument(
        "--min-tokens", type=int, default=100_000_000, help="Skip earlier interim evaluations"
    )
    args = parser.parse_args(argv)
    if args.out.suffix.lower() not in (".png", ".pdf", ".svg"):
        parser.error("Expected --out PATH ending in .png, .pdf or .svg")
    try:
        reports = compare.read_reports(args.files, args.plain, args.token)
        with mpl.rc_context(
            {
                "font.family": "sans-serif",
                "font.sans-serif": ["Inter", "DejaVu Sans"],
                "font.size": 13,
                "axes.unicode_minus": True,
                "pdf.fonttype": 42,
            }
        ):
            fig = draw(reports, args.min_tokens)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(args.out, dpi=190)
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
