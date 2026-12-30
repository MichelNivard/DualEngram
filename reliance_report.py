"""Report Model E checkpoint interventions and conditional expert reuse.

Rebuild from the published summaries with python reliance_report.py
or pass --input DIR to read one JSON per checkpoint from reliance_e.py.
"""

import argparse
import json
import math
from pathlib import Path

TOTAL = 2433600
PREFIX = 131072
MODES = ("no_expert", "no_fast", "off")
READERS = ("4", "8")


def load(path):
    if path.is_file():
        data = json.loads(path.read_text())
    else:
        data = [json.loads(p.read_text()) for p in path.glob("*.json")]
    if not data or len({r["validation_digest"] for r in data}) != 1:
        raise ValueError("Missing or unequal validation sets")
    data.sort(key=lambda r: r["last_logged_tokens"])
    if len({r["last_logged_tokens"] for r in data}) != len(data):
        raise ValueError("Duplicate training counts")
    for r in data:
        if (
            r["context"] * r["windows"] != PREFIX
            or r["last_logged_step"] * 131072 != r["last_logged_tokens"]
        ):
            raise ValueError("Invalid training or validation count")
        for mode in MODES if r["scores"] else ():
            d = r["scores"][mode]["nll"] - r["scores"]["next"]["nll"]
            if abs(100 * math.expm1(d) - r["scores"][mode]["delta_ppl_pct"]) > 1e-8:
                raise ValueError("Inconsistent perplexity change")
        for layer in READERS:
            t = r["route_stats"][layer]
            if t["selections"] != 8 * PREFIX or t["rows"] != TOTAL:
                raise ValueError("Inconsistent selection count")
    return data


def writeup(data):
    chance = TOTAL * (1 - (1 - 8 / TOTAL) ** PREFIX)
    lines = [
        "# When does Model E use the extra memory?",
        "",
        "These checks measure the effect of removing a trained branch at inference. The [training comparison](RESULTS-E.md) measures the effect of adding both branches during training. A model can rely on a branch even when another model trained without it predicts just as well.",
        "",
        "![Model E branch removal and current expert usage](reliance-e.png)",
        "",
        "## Removing memory from Model E",
        "",
        "The table gives the percentage change in perplexity relative to the intact model at that checkpoint. Positive numbers mean switching the branch off made predictions worse. The token table remains on throughout. Each row uses the same 128 held-out windows of 1,024 tokens and CPU inference with FP32 arithmetic and BF16 parameter tables. The H200 final evaluation uses a larger prefix and different arithmetic.",
        "",
        "| Training tokens¹ | Full NLL | Experts removed | Fast memory removed | Both removed |",
        "|---:|---:|---:|---:|---:|",
    ]
    for r in data:
        s = r["scores"]
        if not s:
            continue
        link = f"https://huggingface.co/{r['repo']}/tree/{r['revision']}"
        changes = " | ".join(f"{s[mode]['delta_ppl_pct']:+.3f}%" for mode in MODES)
        lines.append(
            f"| [{r['last_logged_tokens']:,}]({link}) | {s['next']['nll']:.5f} | {changes} |"
        )
    lines += [
        "",
        "¹ The number is the last logged update at or before each weight save. Intermediate snapshots can be up to 49 updates (6.42M tokens) later. The final count is exact. Each link points to a commit that saved weights.",
        "",
        "We ran the CPU interventions on snapshots before cooldown and traced routing on all snapshots. The [final interventions](RESULTS-E.md) used the H200 on 1,048,576 tokens. Use the --ablate-all option for additional CPU interventions.",
        "",
        "## Which rows get read?",
        "",
        f"Each layer selects eight of {TOTAL:,} rows per position, giving {8 * PREFIX:,} selections per layer. Distinct counts include a row once regardless of frequency. Effective rows are exp(entropy) of selection frequencies, the size of an equally used set with the same entropy. Under independent uniform top-eight selections across positions, about {chance:,.0f} distinct rows would be expected. This is a scale reference. Useful specialization can legitimately produce nonuniform counts.",
        "",
        "| Training tokens | Layer | Distinct rows | Effective rows | Mean gate |",
        "|---:|---:|---:|---:|---:|",
    ]
    for r in data:
        link = f"https://huggingface.co/{r['repo']}/tree/{r['revision']}"
        for i in READERS:
            u = r["route_stats"][i]
            lines.append(
                f"| [{r['last_logged_tokens']:,}]({link}) | {i} | {u['distinct_rows']:,} | {u['effective_rows']:,.1f} | {r['mean_gate']['reader' + i]:.4f} |"
            )
    example = data[0]["route_stats"]["4"]
    lines += [
        "",
        "The training log counts any row that ever accumulated a nonzero second moment. That cumulative count can stay high even after the set of rows selected at inference has shrunk. Gate means measure a scalar multiplier. They do not measure branch output magnitude.",
        "",
        "## Do similar documents use the same experts?",
        "",
        f"Across {example['unique_documents']} documents or document fragments we match different documents on the same last one, two or three input tokens. We exclude suffixes crossing a window or document boundary. We compare documents by TF-IDF cosine over the available text, removing every occurrence of the matched token IDs. This is an offline proxy for topic and can also reflect style and wording. Full document text never enters the router.",
        "",
        "Within each matching suffix type, compare the top and bottom fifths of document pairs by similarity. Keep ties and exclude overlapping tails. For each tail average the fraction of eight selected rows in common across occurrence pairs. Give each suffix type equal weight. The differences are in percentage points. The observations reuse documents and positions, so they cannot be treated as independent samples. This test measures co-selection at a checkpoint and cannot establish how often training examples revisited a topic.",
        "",
        "| Training tokens | Layer | Match | Types | Low similarity | High similarity | Difference |",
        "|---:|---:|---|---:|---:|---:|---:|",
    ]
    for r in data:
        for i in READERS:
            for label in ("token", "bigram", "trigram"):
                a = r["route_stats"][i][label]
                lines.append(
                    f"| {r['last_logged_tokens']:,} | {i} | {label} | {a['types']:,} | {100 * a['low_share']:.2f}% | {100 * a['high_share']:.2f}% | {a['difference_pp']:+.2f} |"
                )
    if "balance_replay" in data[-1]:
        lines += [
            "",
            "## Can feedback spread out the selections?",
            "",
            "This is a routing experiment with the final model’s saved queries. It does not evaluate loss. Each layer’s queries come from an unchanged forward pass. We adjust only selection biases on a copy of that reader. We use 256 consecutive groups of 256 queries for adjustment (65,536 positions), skip one 1,024-token window containing a document boundary, then freeze the biases and compare both selectors on the same last 64,512 positions.",
            "",
            "The feedback rate is 0.02. The small update groups are for a mechanical check and differ from the 131,072-token optimizer batch. Retained is the mean fraction of the original eight selections still present. A small retained fraction underlines why a retrofit cannot establish a predictive benefit.",
            "",
            "| Layer | Original distinct | Adjusted distinct | Original effective | Adjusted effective | Retained |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
        for layer in READERS:
            p = data[-1]["balance_replay"][layer]
            old, new = p["original"], p["balanced"]
            lines.append(
                f"| {layer} | {old['distinct']:,} | {new['distinct']:,} | {old['effective']:,.1f} | {new['effective']:,.1f} | {100 * p['retained']:.3f}% |"
            )
    lines += [
        "",
        "The [aggregates](reliance-e.json) include paired window counts, gate means and document similarities. Use [reliance_e.py](reliance_e.py) with a linked commit SHA to repeat the CPU evaluation and [route_reuse.py](route_reuse.py) for the calculation. The warmup and cooldown comparison is in [the matched curves](EQUAL-TOKENS.md).",
    ]
    return "\n".join(lines) + "\n"


def plot(data):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    fig = Figure(figsize=(13, 6.4), facecolor="white")
    FigureCanvasAgg(fig)
    dark, muted = "#123148", "#466075"
    fig.text(
        0.055,
        0.91,
        "How Model E uses its memory",
        color=dark,
        fontsize=22,
        weight="bold",
    )
    fig.text(
        0.055,
        0.851,
        "FineWeb-Edu   ·   One fixed sample of 131,072 validation tokens   ·   Token memory always on",
        color=muted,
        fontsize=12,
    )
    left = fig.add_axes([0.09, 0.255, 0.36, 0.405])
    right = fig.add_axes([0.56, 0.255, 0.385, 0.405])
    for ax, title in zip(
        (left, right),
        ("Perplexity increase on removal", "Distinct expert rows selected"),
        strict=True,
    ):
        ax.set_title(title, fontsize=14, color=dark, weight="bold", loc="left", pad=58)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce6ed")
        ax.tick_params(length=0, pad=6, labelsize=10, colors=muted)
        ax.set_xlabel(
            "Training tokens (billions)", labelpad=9, fontsize=11, color=muted
        )
        ax.yaxis.set_major_locator(MaxNLocator(5))
    for ax, grouped, series in [
        (
            left,
            [r for r in data if r["scores"]],
            [
                ("no_expert", "Experts off", "#245e9c"),
                ("no_fast", "Fast memory off", "#c75729"),
            ],
        ),
        (right, data, [("4", "Layer 4", "#096c61"), ("8", "Layer 8", "#7460a6")]),
    ]:
        for i, (key, label, color) in enumerate(series):
            heights = [
                r["scores"][key]["delta_ppl_pct"]
                if ax is left
                else r["route_stats"][key]["distinct_rows"]
                for r in grouped
            ]
            bars = ax.bar(
                [j + 0.18 * (2 * i - 1) for j in range(len(grouped))],
                heights,
                0.34,
                label=label,
                color=color,
            )
            ax.bar_label(
                bars,
                labels=[f"{v:.2f}%" if ax is left else f"{v:,}" for v in heights],
                color=dark,
                fontsize=9 if ax is left else 8,
                padding=4,
            )
        ax.set_xticks(
            range(len(grouped)),
            [f"{r['last_logged_tokens'] / 1e9:.2f}" for r in grouped],
        )
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(-0.03, 1.04),
            frameon=False,
            ncols=2,
            fontsize=10,
            labelcolor="linecolor",
        )
        ax.margins(y=0.17)
    left.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}%"))
    right.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    fig.text(
        0.055,
        0.094,
        "The removal test uses pre-cooldown snapshots. Each layer makes 1,048,576 selections from 2,433,600 rows per snapshot.",
        color=dark,
        fontsize=11,
    )
    fig.text(
        0.055,
        0.046,
        "Training counts use the last logged update at each weight save. Intermediate counts are approximate. One training run.",
        color=muted,
        fontsize=10,
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("reliance-e.json"))
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args()
    rows = load(args.input)
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "RELIANCE-E.md").write_text(writeup(rows), encoding="utf-8")
    (args.out / "reliance-e.json").write_text(
        json.dumps(rows, allow_nan=False, indent=2) + "\n"
    )
    plot(rows).savefig(args.out / "reliance-e.png", dpi=180)


if __name__ == "__main__":
    main()
