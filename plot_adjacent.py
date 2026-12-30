"""Compare adjacent-sentence similarity to matched human continuations.

python plot_adjacent.py --data adjacent-data.json --out adjacent.png
"""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

import adjacent
import eight

INK = "#153149"
SECONDARY = "#425B70"
MODEL = "#075AA4"
HUMAN = "#A44814"
SWAP = "#586878"
RULE = "#CCD9E2"
LABELS = {
    "plain": "Plain decoder",
    "token": "Token only",
    "mean-sentence": "Mean sentence",
    "mean-both": "Mean sentence + token",
    "sampled-sentence": "Sampled sentence",
    "sampled-both": "Sampled sentence + token",
    "learned-sentence": "Learned sentence",
    "learned-both": "Learned sentence + token",
}


def prepare(data):
    """Match within each arm so both distributions use the same available pairs."""
    for name in ("human", *eight.NAMES):
        cosine = np.asarray(data[name]["cosine"], dtype=float)
        repeat = np.asarray(data[name]["exact_repeat"], dtype=float)
        if (
            cosine.ndim != 2
            or cosine.shape[1] != 2
            or not len(cosine)
            or repeat.shape != cosine.shape
        ):
            raise ValueError(f"{name} needs cosine and exact_repeat arrays shaped [prompts, 2]")
        if (np.abs(cosine) > 1).any() or not np.isin(repeat[np.isfinite(cosine)], [0, 1]).all():
            raise ValueError(f"Invalid cosine or repeat flag for {name}")
    human = data["human"]
    n = len(human["cosine"])
    available = int(np.isfinite(np.asarray(human["cosine"], dtype=float)).sum())
    scores = {name: adjacent.compare(data[name], human) for name in eight.NAMES}
    return n, available, scores


def _panel(fig, left, width, n):
    ax = fig.add_axes((left, 0.165, width, 0.563))
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_yticks([])
    ax.set_facecolor("none")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="x", colors=SECONDARY, length=0, pad=7, labelsize=11.4)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DFE8EF", lw=0.9)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    return ax


def _key(fig, x, text, color, marker):
    line = marker != "|"
    fig.add_artist(
        Line2D(
            [x, x + 0.014, x + 0.028],
            [0.762] * 3,
            transform=fig.transFigure,
            color=color,
            marker=marker,
            markersize=6.8 if line else 12,
            markeredgewidth=1.6,
            lw=2.3 if line else 0,
            markevery=[1],
            solid_capstyle="round",
        )
    )
    fig.text(x + 0.036, 0.762, text, fontsize=11.9, color=INK, va="center")


def draw(data):
    n, available, scores = prepare(data)
    valid = [s for s in scores.values() if s["pairs"]]
    if not valid:
        raise ValueError("No matched sentence pairs")
    fig = Figure(figsize=(16.4, 9.1), facecolor="white", dpi=100)
    FigureCanvasAgg(fig)
    left, right = 0.034, 0.966
    quant = _panel(fig, 0.309, 0.257, len(scores))
    dist = _panel(fig, 0.675, 0.215, len(scores))
    endpoints = [q for s in valid for key in ("model_quantiles", "human_quantiles") for q in s[key]]
    span = max(0.1, max(endpoints) - min(endpoints))
    quant.set_xlim(min(endpoints) - 0.06 * span, max(endpoints) + 0.06 * span)
    limit = max(0.01, max(max(s["wasserstein"], s["swap_median"]) for s in valid))
    dist.set_xlim(-0.045 * limit, 1.075 * limit)
    quant.set_xlabel("Potion cosine similarity", fontsize=12, color=SECONDARY, labelpad=5)
    dist.set_xlabel(
        "Wasserstein distance  ·  lower is closer", fontsize=12, color=SECONDARY, labelpad=5
    )

    def label(x, y, text, size, color=INK, align="left", weight="normal"):
        fig.text(x, y, text, fontsize=size, color=color, ha=align, va="center", weight=weight)

    def rule(y):
        fig.add_artist(Line2D([left, right], [y, y], color=RULE, lw=1, transform=fig.transFigure))

    label(left, 0.938, "Similarity between consecutive sentences", 24, weight="bold")
    label(right, 0.938, "DualEngram 100M", 16.4, SECONDARY, "right", "semibold")
    label(
        left,
        0.876,
        f"FineWeb-Edu   /   {n} shared prompts   /   First three complete sentences of each continuation",
        13.2,
        SECONDARY,
    )
    label(
        right,
        0.876,
        f"Human pairs available   {available} of {2 * n}",
        13.2,
        HUMAN if available < 2 * n else SECONDARY,
        "right",
        "semibold",
    )
    rule(0.839)
    label(0.309, 0.805, "10th–90th percentile and median", 14.2, weight="bold")
    label(0.675, 0.805, "Distance from the human distribution", 14.2, weight="bold")
    _key(fig, 0.309, "Model", MODEL, "o")
    _key(fig, 0.414, "Matched human", HUMAN, "D")
    _key(fig, 0.675, "Observed", MODEL, "o")
    _key(fig, 0.794, "Swap median", SWAP, "|")
    label(left, 0.762, "Model", 12.6, weight="bold")
    label(0.248, 0.762, "Matched pairs", 12.6, align="center", weight="bold")
    label(0.610, 0.762, "Mean", 12.6, align="center", weight="bold")
    label(0.938, 0.762, "Distance", 12.6, align="center", weight="bold")
    rule(0.728)
    row_height = quant.get_position().height / len(scores)
    for i, (name, s) in enumerate(scores.items()):
        y = 0.728 - (i + 0.5) * row_height
        if i and i % 2 == 0:
            rule(y + row_height / 2)
        label(left, y, LABELS[name], 12.6, weight="medium")
        count = s["pairs"]
        label(
            0.248,
            y,
            f"{count} / {2 * n}",
            12.3,
            HUMAN if count < available else SECONDARY,
            "center",
        )
        if not count:
            label(0.436, y, "No matched transitions", 11.8, SECONDARY, "center")
            continue
        for key, color, marker, offset in (
            ("model", MODEL, "o", -0.17),
            ("human", HUMAN, "D", 0.17),
        ):
            lo, med, hi = s[key + "_quantiles"]
            quant.plot([lo, hi], [i + offset] * 2, color=color, lw=2.6, solid_capstyle="round")
            quant.plot(
                med,
                i + offset,
                color=color,
                marker=marker,
                markersize=7.1 if key == "model" else 6.1,
            )
            label(0.610, y - offset * row_height, f"{s[key + '_mean']:.3f}", 11.7, color, "center")
        d = s["wasserstein"]
        dist.plot([0, d], [i, i], color=MODEL, lw=2.6, solid_capstyle="round")
        dist.plot(s["swap_median"], i, marker="|", color=SWAP, markeredgewidth=2.3, markersize=19)
        dist.plot(
            d, i, marker="o", color=MODEL, markeredgecolor="white", markeredgewidth=1, markersize=9
        )
        label(0.938, y, f"{d:.4f}", 12.4, MODEL, "center", "semibold")
    rule(0.086)
    label(
        left,
        0.057,
        "Each row matches human and generated sentences by prompt and position (1→2 and 2→3). Counts show matched pairs out of all possible pairs.",
        11.7,
        SECONDARY,
    )
    label(
        left,
        0.026,
        "The swap median shows the typical distance after 4,096 random exchanges of model and human labels within prompts. Both transitions swap together.",
        11.7,
        SECONDARY,
    )
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("adjacent.png"))
    args = parser.parse_args(argv)
    try:
        data = json.loads(args.data.read_text(encoding="utf-8"))
        with mpl.rc_context(
            {
                "font.family": "sans-serif",
                "font.sans-serif": ["Inter", "DejaVu Sans"],
                "pdf.fonttype": 42,
            }
        ):
            fig = draw(data)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(args.out, dpi=190)
    except (OSError, KeyError, ValueError, TypeError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
