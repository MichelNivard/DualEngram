"""Matched histograms, Q–Q plots and scatterplots for sentence transitions.

python plot_distributions.py --data distributions.json --out figures
python plot_distributions.py --data distributions.json --out later --pair successors

Sentence 1 is the prompt. Sentence 2 is the first generated sentence or its
true counterpart in the same document. Sentences 3 and 4 follow in order.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter

import eight

INK = "#143149"
SECONDARY = "#425B70"
MODEL = "#0B5FA1"
FILL = "#A4CCE9"
CORPUS = "#AB4610"
GRID = "#DCE6ED"
PANELS = (
    ("plain", "Plain decoder"),
    ("mean-sentence", "Mean sentence"),
    ("sampled-sentence", "Sampled sentence"),
    ("learned-sentence", "Learned sentence"),
    ("token", "Token only"),
    ("mean-both", "Mean + token"),
    ("sampled-both", "Sampled + token"),
    ("learned-both", "Learned + token"),
)
PAIRS = {
    "0": ("Sentences 1→2", [0]),
    "1": ("Sentences 2→3", [1]),
    "2": ("Sentences 3→4", [2]),
    "successors": ("Sentences 2→3 and 3→4", [1, 2]),
}


@dataclass
class Matched:
    corpus: np.ndarray
    model: np.ndarray
    possible: int


def prepare(data, pair="0"):
    """Match by original prompt index and ordinal transition before pooling."""
    columns = PAIRS[str(pair)][1]
    result = {}
    for name in ("human", *eight.NAMES):
        a = np.asarray(data[name]["cosine"], dtype=np.float64)
        if a.ndim != 2 or a.shape[1] != 3 or (np.abs(a) > 1).any():
            raise ValueError(f"{name} requires [prompts, 3] cosine scores in [-1,1] or null")
        scores = a[:, columns]
        if name == "human":
            corpus = scores
            continue
        if scores.shape != corpus.shape:
            raise ValueError(f"Different prompt counts for {name} and corpus")
        valid = np.isfinite(scores) & np.isfinite(corpus)
        result[name] = Matched(corpus[valid], scores[valid], corpus.size)
    return result


def bins(rows):
    """Common 0.05-wide bins including the endpoint 1 and any negative scores."""
    lo = min(min(r.model.min(initial=0), r.corpus.min(initial=0)) for r in rows.values())
    start = int(np.floor(lo * 10)) * 2
    return np.arange(start, 21) / 20


def percentages(scores, edges):
    counts, _ = np.histogram(scores, bins=edges)
    return counts * (100.0 / max(1, len(scores)))


def qq(row):
    """Every empirical order statistic, including both endpoints."""
    return np.sort(row.corpus), np.sort(row.model)


def pearson(row):
    """Linear correlation of the original pairs, undefined without variation."""
    x, y = row.corpus, row.model
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _plot_hist(ax, row, edges):
    generated = percentages(row.model, edges)
    corpus = percentages(row.corpus, edges)
    ax.bar(
        edges[:-1],
        generated,
        width=np.diff(edges),
        align="edge",
        facecolor=FILL,
        edgecolor=MODEL,
        linewidth=0.85,
        zorder=2,
    )
    ax.stairs(corpus, edges, baseline=None, color=CORPUS, lw=2.1, zorder=3)


def _plot_qq(ax, row):
    x, y = qq(row)
    if len(x):
        ax.plot(x, y, color=MODEL, lw=1.65, zorder=3)
        # Interpolate at fixed probabilities for the three highlighted markers.
        points = np.quantile([x, y], [0.01, 0.5, 0.99], axis=1)
        ax.scatter(*points.T, s=35, color=MODEL, edgecolors="white", lw=0.9, zorder=4)


def _plot_scatter(ax, row):
    # Keep the pairing intact, including ties and exact repeats at cosine 1.
    n = len(row.model)
    if n:
        ax.scatter(
            row.corpus,
            row.model,
            color=MODEL,
            s=12 if n > 100 else 22,
            alpha=0.22 if n > 1200 else 0.30 if n > 100 else 0.65,
            edgecolors="none",
            zorder=3,
        )
    r = pearson(row)
    label = "r undefined" if r is None else f"r = {round(r, 3) or 0:.3f}".replace("-", "−")
    ax.text(
        1,
        1.091,
        label,
        transform=ax.transAxes,
        fontsize=11.9,
        weight="bold",
        color=MODEL,
        ha="right",
        va="center",
    )


def draw(rows, pair="0", *, quantiles=False, scatter=False):
    """Build a 2×4 figure with a single scale for all eight model conditions."""
    if quantiles and scatter:
        raise ValueError("Choose either quantiles or scatter")
    title, columns = PAIRS[str(pair)]
    edges = bins(rows)
    limit = max(
        percentages(scores, edges).max()
        for row in rows.values()
        for scores in (row.corpus, row.model)
    )
    fig = Figure(figsize=(17.6, 11), facecolor="white", dpi=100)
    FigureCanvasAgg(fig)
    kind = "Paired scatterplots" if scatter else "Q–Q plots" if quantiles else "Histograms"
    fig.text(
        0.035, 0.947, f"{title}   /   {kind}", color=INK, fontsize=23.8, weight="bold", va="center"
    )
    fig.text(
        0.965,
        0.947,
        "DualEngram 100M   /   FineWeb-Edu   /   Potion",
        color=SECONDARY,
        fontsize=14.5,
        ha="right",
        va="center",
    )
    if scatter:
        legend = [
            Line2D(
                [],
                [],
                color=MODEL,
                marker="o",
                markersize=7,
                ls="none",
                label="Same prompt and transition",
            ),
            Line2D([], [], color=CORPUS, lw=1.8, ls=(0, (4, 3)), label="Equal scores"),
        ]
        xlab, ylab = "Corpus cosine similarity", "Generated cosine similarity"
        note = (
            "The diagonal marks equal scores for a pair. Pearson r measures linear association across pairs. "
            "Q–Q plots show whether distributions match."
        )
    elif quantiles:
        legend = [
            Line2D([], [], color=MODEL, lw=2.1, label="Generated vs. corpus"),
            Line2D([], [], color=CORPUS, lw=1.8, ls=(0, (4, 3)), label="Equal quantiles"),
            Line2D(
                [],
                [],
                color=MODEL,
                marker="o",
                markersize=7,
                ls="none",
                label="1st, 50th and 99th percentiles",
            ),
        ]
        xlab, ylab = "Corpus cosine similarity", "Generated cosine similarity"
        note = (
            "Each curve pairs sorted scores from minimum to maximum. "
            "Points near the diagonal indicate similar distributions."
        )
    else:
        legend = [
            Patch(facecolor=FILL, edgecolor=MODEL, label="Generated"),
            Line2D([], [], color=CORPUS, lw=2.2, drawstyle="steps-mid", label="Corpus"),
        ]
        xlab, ylab = "Cosine similarity", "Share of matched pairs"
        note = (
            "Each 0.05-wide bin shows the percentage of matched pairs. "
            "A close match follows the corpus outline across the full distribution."
        )
    if len(columns) == 2:
        note += " Both transitions are pooled."
    fig.legend(
        handles=legend,
        loc="center left",
        bbox_to_anchor=(0.035, 0.89),
        frameon=False,
        labelcolor=INK,
        fontsize=12.3,
        ncol=len(legend),
        borderaxespad=0,
        borderpad=0,
        handlelength=2.1,
        columnspacing=1.45,
    )
    fig.text(
        0.965,
        0.89,
        "Sentence 1 is the prompt   /   Matched pairs out of all possible pairs",
        color=SECONDARY,
        fontsize=12.2,
        ha="right",
        va="center",
    )
    fig.add_artist(
        Line2D([0.035, 0.965], [0.856, 0.856], transform=fig.transFigure, color=GRID, lw=1.3)
    )
    step = 0.25 if edges[0] >= -0.5 else 0.5
    ticks = np.arange(-1, 1 + step, step)
    ticks = ticks[ticks >= edges[0]]
    for i, (name, label) in enumerate(PANELS):
        row = rows[name]
        r, c = divmod(i, 4)
        left = 0.064 + c * 0.234
        bottom = 0.485 - r * 0.38
        # These dimensions are square in physical units, so equality is 45°.
        ax = fig.add_axes((left, bottom, 0.20, 0.32))
        ax.set_axisbelow(True)
        ax.grid(axis="both" if quantiles or scatter else "y", color=GRID, lw=0.8)
        ax.tick_params(
            length=0, pad=5, labelsize=10.6, colors=SECONDARY, labelbottom=bool(r), labelleft=c == 0
        )
        for side, spine in ax.spines.items():
            spine.set_color("#B8CAD6")
            spine.set_visible(side in ("bottom", "left"))
        ax.set_xticks(ticks)
        ax.set_xlim(edges[0] - 0.02, 1.02)
        n = len(row.model)
        fig.text(left, bottom + 0.34, label, color=INK, fontsize=13.8, weight="bold", va="center")
        fig.text(
            left + 0.20,
            bottom + (0.33 if scatter else 0.34),
            f"{n:,} / {row.possible:,}",
            color=SECONDARY if n == row.possible else CORPUS,
            fontsize=11.2,
            ha="right",
            va="center",
        )
        if quantiles or scatter:
            ax.set_yticks(ticks)
            ax.set_ylim(ax.get_xlim())
            ax.plot([edges[0], 1], [edges[0], 1], color=CORPUS, lw=1.7, ls=(0, (4, 3)), zorder=2)
            if scatter:
                _plot_scatter(ax, row)
            else:
                _plot_qq(ax, row)
        else:
            ax.set_ylim(0, max(1, limit * 1.10))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
            ax.yaxis.set_major_formatter(PercentFormatter(100))
            if n:
                _plot_hist(ax, row, edges)
        if not n:
            ax.text(
                0.5,
                0.5,
                "No matched pairs",
                ha="center",
                va="center",
                color=SECONDARY,
                transform=ax.transAxes,
                bbox={"facecolor": "white", "edgecolor": "none"},
            )
    fig.text(0.017, 0.455, ylab, rotation=90, color=INK, fontsize=14, va="center", ha="center")
    fig.text(0.515, 0.056, xlab, ha="center", va="center", fontsize=14, color=INK)
    fig.text(0.515, 0.019, note, ha="center", va="center", fontsize=11.8, color=SECONDARY)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Directory for histograms.png, quantiles.png and scatter.png",
    )
    parser.add_argument(
        "--pair",
        choices=PAIRS,
        default="0",
        help="0 for 1→2 (prompt to next), 1 for 2→3, 2 for 3→4, successors for both later pairs",
    )
    args = parser.parse_args(argv)
    try:
        data = json.loads(args.data.read_text(encoding="utf-8"))
        rows = prepare(data, args.pair)
        args.out.mkdir(parents=True, exist_ok=True)
        with mpl.rc_context(
            {"font.family": "sans-serif", "font.sans-serif": ["Inter", "DejaVu Sans"]}
        ):
            for name in ("histograms", "quantiles", "scatter"):
                fig = draw(
                    rows, args.pair, quantiles=name == "quantiles", scatter=name == "scatter"
                )
                fig.savefig(args.out / f"{name}.png", dpi=185)
    except (OSError, ValueError, TypeError, KeyError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
