"""Plot the eight DualEngram runs from public metrics or local files.

python plot_eight.py --out comparison-eight.png
python plot_eight.py --local runs --out comparison-eight.svg

Use one subdirectory per eight.NAMES entry, each containing metrics.json.
The default skips the early warmup check if a later shared check exists.
Pass --min-tokens 0 to include warmup. Requires Matplotlib.
"""

import argparse
import itertools
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import eight
import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator

INK = "#102D43"
MUTED = "#456175"
RULE = "#D6E1E9"
# Both columns use identical colors, markers and axes.
STYLES = (
    ("No sentence memory", "#43566B", "D", (0, (1.5, 2.3))),
    ("Cluster mean", "#AC4A0C", "s", "-"),
    ("Sampled pair", "#0E62AE", "o", (0, (5, 2))),
    ("Learned value", "#007669", "^", "-"),
)
COLUMNS = (
    ("plain", "mean-sentence", "sampled-sentence", "learned-sentence"),
    ("token", "mean-both", "sampled-both", "learned-both"),
)


@dataclass
class Summary:
    n: int
    curves: dict
    changes: dict
    matched: dict
    finals: dict

    @property
    def latest(self):
        return {name: rows[max(rows)] for name, rows in self.curves.items() if rows}


def _change(row, base):
    """Signed change in perplexity on the same held-out prefix."""
    for key in ("tokens", "n", "starts"):
        if key in row and key in base and row[key] != base[key]:
            raise ValueError(f"Different {key} in paired evaluation")
    return 100 * (row["ppl"] / base["ppl"] - 1)


def prepare(reports, minimum=None):
    """Separate individual, pairwise and all-eight matching.

    A curve reaches the last available interim evaluation in that run.
    A difference uses only exact matches with that arm's control. The lower
    summary uses a single training count shared by every run. Never join a
    larger final evaluation onto a shorter-prefix training curve.
    """
    shared, finals = eight.prepare(reports)
    series = {name: eight.index(reports.get(name), name)[0] for name in eight.NAMES}
    available = Counter(n for rows in series.values() for _, n in rows)
    if not available:
        raise ValueError("Waiting for at least one interim evaluation")
    last = max(shared, default=None)
    n = last[1] if last else max(available, key=lambda count: (available[count], count))
    if minimum is None:
        minimum = 100_000_000 if last and last[0] >= 100_000_000 else 0
    curves = {}
    for name, series_rows in series.items():
        curves[name] = {
            t: row for (t, count), row in sorted(series_rows.items()) if t >= minimum and count == n
        }
    if not any(curves.values()):
        raise ValueError("No interim points in range. Try --min-tokens 0.")
    changes = {}
    for control, *models in COLUMNS:
        base = curves[control]
        for name in models:
            changes[name] = {
                t: _change(row, base[t]) for t, row in curves[name].items() if t in base
            }
    matched = shared[last] if last and last[0] >= minimum else {}
    return Summary(n, curves, changes, matched, finals)


def _line(i):
    _, color, marker, style = STYLES[i]
    return {
        "color": color,
        "marker": marker,
        "linestyle": style,
        "markeredgewidth": 1.5,
        "markerfacecolor": "white" if i == 2 else color,
        "markersize": (3.8, 4.6, 6.1, 5.1)[i],
        "linewidth": 2.1,
    }


def _tokens(t):
    if t >= 1e9:
        return f"{t / 1e9:.3f}B"
    if t >= 1e6:
        return f"{t / 1e6:.1f}M"
    return f"{t:,}"


def _percent(delta):
    if abs(delta) < 0.0005:
        return "≈0%" if delta else "0%"
    precision = 3 if abs(delta) < 0.01 else 2 if abs(delta) < 100 else 1
    return f"{delta:+.{precision}f}%".replace("-", "−")


def _charts(fig, data):
    all_t = sorted({t for series in data.curves.values() for t in series})
    if all_t[-1] >= 1e9:
        scale, unit = 1e9, "billions"
    elif all_t[-1] >= 1e6:
        scale, unit = 1e6, "millions"
    else:
        scale, unit = 1e3, "thousands"
    top, low = [], []
    for side, names in enumerate(COLUMNS):
        x = 0.080 + side * 0.474
        title = "With token memory" if side else "Without token memory"
        baseline = "Token only" if side else "Plain"
        fig.text(x, 0.820, title, size=17.5, weight="bold", color=INK, va="center")
        fig.text(
            x,
            0.546,
            f"Perplexity change vs. {baseline}",
            size=14,
            weight="semibold",
            color=INK,
            va="center",
        )
        a = fig.add_axes(
            (x, 0.590, 0.405, 0.194), sharex=top[0] if top else None, sharey=top[0] if top else None
        )
        b = fig.add_axes((x, 0.345, 0.405, 0.167), sharex=a, sharey=low[0] if low else None)
        top.append(a)
        low.append(b)
        for ax in (a, b):
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=RULE, linewidth=0.9)
            ax.tick_params(axis="both", colors=MUTED, length=0, labelsize=11.8, pad=7)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            ax.margins(x=0.026, y=0.13)
        a.tick_params(labelbottom=False)
        a.yaxis.get_major_formatter().set_useOffset(False)
        if not side:
            a.set_ylabel("Held-out NLL  (nats/token)", labelpad=11, color=MUTED, size=12.4)
        b.set_xlabel(f"Training tokens ({unit})", labelpad=6, color=MUTED, size=12.4)
        b.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}%".replace("-", "−")))
        b.axhline(0, color="#98ABBA", linewidth=1.4, zorder=1)
        for i, name in enumerate(names):
            nll = {t: row["nll"] for t, row in data.curves[name].items()}
            for ax, series in ((a, nll), (b, data.changes.get(name, {}))):
                if not series:
                    continue
                count = len(series)
                marks = list(range(0, count, max(1, count // 14)))
                if marks[-1] != count - 1:
                    marks.append(count - 1)
                ax.plot(
                    [t / scale for t in series],
                    list(series.values()),
                    markevery=marks,
                    label=name,
                    **_line(i),
                )
        if not any(data.changes[name] for name in names[1:]):
            b.text(
                0.5,
                0.75,
                "Waiting for a matched evaluation",
                ha="center",
                transform=b.transAxes,
                color=MUTED,
            )
    ticks = [t / scale for t in all_t]
    if len(ticks) <= 5 and all(
        b - a >= 0.12 * (ticks[-1] - ticks[0]) for a, b in itertools.pairwise(ticks)
    ):
        low[0].set_xticks(ticks, [f"{t:.4g}" for t in ticks])
    else:
        low[0].xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))


def _tables(fig, data):
    """Rows are models. Color encodes the direction of a relative PPL change."""
    completed = any(data.finals.values())
    normal = {name: modes.get(eight.normal(name)) for name, modes in data.finals.items()}
    end = normal if completed else data.latest
    matched_t = data.matched.get("plain", {}).get("tokens")
    heading = f"Matched at {_tokens(matched_t)}" if matched_t else "Match pending"
    endpoint = "Final checkpoint" if completed else "Latest interim evaluation"
    for side, names in enumerate(COLUMNS):
        ax = fig.add_axes((0.035 + 0.474 * side, 0.078, 0.452, 0.201))
        ax.set_xlim(0, 1)
        ax.set_ylim(6.1, -0.1)
        ax.axis("off")
        positions = [(0.0, "Model"), (0.241, "PPL"), (0.363, "vs. ctrl")]
        if completed:
            positions += [(0.520, "Tokens"), (0.647, "PPL"), (0.779, "Off"), (0.925, "Shuffle")]
        else:
            positions += [(0.544, "Tokens"), (0.724, "NLL"), (0.911, "PPL")]
        for lo, hi, title in ((0.183, 0.429, heading), (0.451, 1.0, endpoint)):
            ax.text(
                (lo + hi) / 2,
                0.29,
                title,
                ha="center",
                va="center",
                weight="bold",
                color=INK,
                fontsize=12,
            )
            ax.plot([lo, hi], [0.78, 0.78], color="#A6BAC9", lw=1.1)
        for x, label in positions:
            ax.text(
                x,
                1.35,
                label,
                ha="center" if x else "left",
                va="center",
                color=MUTED,
                fontsize=11.5,
                weight="medium",
            )
        ax.plot([0, 1], [1.84, 1.84], color=RULE, lw=1)
        ax.plot([0.441, 0.441], [1.0, 5.96], color=RULE, lw=1)
        for i, name in enumerate(names):
            ref = data.matched.get(names[0])
            r = data.matched.get(name)
            final = end.get(name)
            label = (("Token only" if side else "Plain"), "Mean", "Sampled", "Learned")[i]
            y = 2.40 + i
            ax.text(
                0,
                y,
                label,
                ha="left",
                va="center",
                color=STYLES[i][1],
                weight="bold",
                fontsize=12.1,
            )
            fields = [
                f"{r['ppl']:.2f}" if r else None,
                _change(r, ref) if r and ref and i else None,
            ]
            fields += [_tokens(final["tokens"]) if final else None]
            if not completed:
                fields += [f"{final['nll']:.4f}" if final else None]
            fields += [f"{final['ppl']:.2f}" if final else None]
            if completed:
                modes = data.finals.get(name, {})
                for mode in ("off", "shuffled"):
                    fields.append(
                        _change(modes[mode], final) if i and final and mode in modes else None
                    )
            for (x, _), value in zip(positions[1:], fields):
                color = INK if value is not None else "#95A6B4"
                label = value if value is not None else "—"
                if isinstance(value, float):
                    color, bg = ("#046458", "#E2F3EF") if value < 0 else ("#904019", "#FBEDE5")
                    if abs(value) < 0.0005:
                        color, bg = MUTED, "#F0F4F7"
                    text_width = 0.136 if x > 0.7 else 0.133
                    ax.add_patch(
                        Rectangle(
                            (x - text_width / 2, y - 0.43),
                            text_width,
                            0.86,
                            facecolor=bg,
                            edgecolor="none",
                        )
                    )
                    label = _percent(value)
                ax.text(x, y, label, ha="center", va="center", color=color, fontsize=11.7)


def draw(reports, minimum=None):
    data = prepare(reports, minimum)
    fig = Figure(figsize=(17.6, 12.0), facecolor="white", dpi=100)
    FigureCanvasAgg(fig)
    fig.text(0.035, 0.952, "DualEngram 100M", color=INK, fontsize=26, weight="bold", va="center")
    fig.text(
        0.961,
        0.952,
        "FineWeb-Edu   /   Eight training conditions",
        ha="right",
        color=MUTED,
        fontsize=13.7,
        va="center",
    )
    fig.legend(
        [Line2D([], [], **_line(i)) for i in range(4)],
        [s[0] for s in STYLES],
        loc="center left",
        bbox_to_anchor=(0.036, 0.898, 0.923, 0.001),
        ncol=4,
        mode="expand",
        borderaxespad=0,
        borderpad=0,
        frameon=False,
        labelcolor=INK,
        handlelength=2.7,
        fontsize=13.6,
    )
    for y in (0.860, 0.067):
        fig.add_artist(
            Line2D([0.035, 0.961], [y, y], transform=fig.transFigure, color=RULE, lw=1.2)
        )
    fig.add_artist(
        Line2D([0.497, 0.497], [0.079, 0.833], transform=fig.transFigure, color=RULE, lw=1)
    )
    _charts(fig, data)
    _tables(fig, data)
    fig.text(
        0.035,
        0.044,
        f"Curves use {data.n:,} held-out tokens. Matched perplexity (PPL) changes use each column’s control at the same training token count. Lower is better.",
        fontsize=11.9,
        va="center",
        color=MUTED,
    )
    sizes = {r["n"] for modes in data.finals.values() for r in modes.values()}
    if sizes:
        amount = (
            f"{next(iter(sizes)):,} held-out tokens"
            if len(sizes) == 1
            else "each model’s final evaluation set"
        )
        caption = f"Off and Shuffle compare PPL against normal retrieval on {amount} with fixed weights. Final training totals may differ."
    else:
        caption = "The match uses the latest checkpoint shared by all eight runs. Individual curves continue to the last available evaluation."
    fig.text(0.035, 0.018, caption, fontsize=11.9, va="center", color=MUTED)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--local", type=Path, help="Local directory with a metrics.json under each model name"
    )
    parser.add_argument("--out", type=Path, default=Path("comparison-eight.png"))
    parser.add_argument(
        "--min-tokens", type=int, help="Omit earlier points. Set 0 to include warmup."
    )
    args = parser.parse_args(argv)
    if args.out.suffix.lower() not in (".png", ".pdf", ".svg"):
        parser.error("Choose a PNG, SVG or PDF destination")
    try:
        reports = eight.load_reports(args.local)
        with mpl.rc_context(
            {
                "font.family": "sans-serif",
                "font.sans-serif": ["Inter", "DejaVu Sans"],
                "axes.unicode_minus": True,
                "pdf.fonttype": 42,
            }
        ):
            fig = draw(reports, args.min_tokens)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(args.out, dpi=190)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
