"""Direct generated-to-corpus similarity at each sentence position.

python plot_alignment.py --data alignment.json --out alignment.png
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

import eight
from plot_eight import COLUMNS, INK, MUTED, RULE, STYLES, _line


def prepare(data):
    """Keep the same prompts across all eight arms and all three positions."""
    arrays = {}
    for name in eight.NAMES:
        a = np.asarray(data[name]["cosine"], dtype=float)
        if a.ndim != 2 or a.shape[1] != 3 or (np.abs(a) > 1).any():
            raise ValueError(f"{name} requires [prompts, 3] cosine scores in [-1,1] or null")
        arrays[name] = a
    if len({len(a) for a in arrays.values()}) != 1:
        raise ValueError("Different prompt counts across models")
    keep = np.logical_and.reduce([np.isfinite(a).all(axis=1) for a in arrays.values()])
    if not keep.any():
        raise ValueError("No complete prompts shared by all eight models")
    means = {name: a[keep].mean(axis=0) for name, a in arrays.items()}
    return int(keep.sum()), len(keep), means


def changes(means, names):
    """Signed 4 minus 2 change, and its difference from this column's control."""
    base = means[names[0]][2] - means[names[0]][0]
    for name in names:
        delta = means[name][2] - means[name][0]
        yield delta, delta - base if name != names[0] else None


def _signed(x):
    if x is None:
        return "—"
    if abs(x) < 0.00005:
        return "0.0000"
    return f"{x:+.4f}".replace("-", "−")


def draw(data):
    n, total, means = prepare(data)
    fig = Figure(figsize=(16.8, 9.6), facecolor="white", dpi=100)
    FigureCanvasAgg(fig)

    def label(x, y, text, size, color=INK, align="left", weight="normal"):
        fig.text(x, y, text, fontsize=size, color=color, va="center", ha=align, weight=weight)

    def line(x1, x2, y):
        fig.add_artist(Line2D([x1, x2], [y, y], color=RULE, lw=1, transform=fig.transFigure))

    label(0.035, 0.943, "How closely does generation follow the corpus?", 23.5, weight="bold")
    label(0.963, 0.943, "DualEngram 100M   /   FineWeb-Edu", 14, MUTED, "right")
    label(
        0.035,
        0.883,
        "Each generated sentence is compared with the human sentence at the same position.",
        13.5,
        MUTED,
    )
    label(
        0.963,
        0.883,
        f"{n:,} of {total:,} prompts complete across all eight models",
        13,
        INK,
        "right",
        "semibold",
    )
    fig.legend(
        [Line2D([], [], **_line(i)) for i in range(4)],
        [s[0] for s in STYLES],
        loc="center left",
        bbox_to_anchor=(0.036, 0.825, 0.925, 0.001),
        ncol=4,
        mode="expand",
        borderaxespad=0,
        borderpad=0,
        frameon=False,
        labelcolor=INK,
        handlelength=2.7,
        fontsize=13.2,
    )
    line(0.035, 0.963, 0.786)
    shared = None
    for side, names in enumerate(COLUMNS):
        x = 0.078 + side * 0.474
        title = "With token memory" if side else "Without token memory"
        label(x, 0.747, title, 16, weight="bold")
        ax = fig.add_axes((x, 0.412, 0.405, 0.294), sharey=shared)
        shared = ax
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=RULE, lw=0.95)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        ax.yaxis.get_major_formatter().set_useOffset(False)
        ax.tick_params(axis="both", colors=MUTED, length=0, labelsize=11.8, pad=6)
        ax.set_xticks([2, 3, 4], ["Sentence 2", "Sentence 3", "Sentence 4"])
        ax.set_xlim(1.81, 4.19)
        ax.margins(y=0.16)
        if not side:
            ax.set_ylabel("Mean Potion cosine similarity", labelpad=10, color=MUTED, size=12.5)
        for i, name in enumerate(names):
            style = _line(i)
            style["markersize"] += 2.7
            ax.plot([2, 3, 4], means[name], label=name, **style)

        start = 0.035 + side * 0.474
        xs = [start + z for z in (0, 0.145, 0.218, 0.291, 0.363, 0.440)]
        headers = ["Model", "Sent. 2", "Sent. 3", "Sent. 4", "Change", "vs. control"]
        line(start, start + 0.453, 0.352)
        for j, (xx, head) in enumerate(zip(xs, headers, strict=True)):
            label(xx, 0.327, head, 11.8, MUTED, "right" if j else "left", "semibold")
        line(start, start + 0.453, 0.305)
        for i, (name, (delta, diff)) in enumerate(zip(names, changes(means, names), strict=True)):
            y = 0.277 - i * 0.050
            name_label = STYLES[i][0] if i else ("Token only" if side else "Plain")
            label(start, y, name_label, 12.3, STYLES[i][1], weight="bold")
            for xx, value in zip(xs[1:4], means[name], strict=True):
                label(xx, y, f"{value:.4f}", 12.1, align="right")
            label(xs[4], y, _signed(delta), 12.1, align="right", weight="semibold")
            label(xs[5], y, _signed(diff), 12.1, MUTED if diff is None else INK, "right")
    line(0.035, 0.963, 0.096)
    label(
        0.035,
        0.065,
        "A more negative change from sentence 2 to 4 means greater drift from the corpus. The last column subtracts the control’s change.",
        12.4,
        weight="semibold",
    )
    label(
        0.035,
        0.028,
        "The controls are Plain and Token only. Sentence 1 is the prompt. The human text is one possible continuation, so a different continuation can still be coherent.",
        11.8,
        MUTED,
    )
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("alignment.png"))
    args = parser.parse_args(argv)
    try:
        data = json.loads(args.data.read_text(encoding="utf-8"))
        with mpl.rc_context(
            {"font.family": "sans-serif", "font.sans-serif": ["Inter", "DejaVu Sans"]}
        ):
            fig = draw(data)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(args.out, dpi=190)
    except (OSError, ValueError, TypeError, KeyError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
