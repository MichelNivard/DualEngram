"""Compare loss at equal token counts under a shared step schedule.

Run python exposure_e.py --out results. Add --local ../runs-e for offline
reports saved as token-l2/metrics.json and token-e/metrics.json. Run
compare_e.py separately for the full final evaluations and interventions.
"""

import argparse
import csv
from pathlib import Path

from compare_e import BASE, EXTRA, MODELS, load_reports, prepare, records

PREFIX = 131_072
COOLDOWN_START = 0.65


def rows_for(reports):
    """Match measured checkpoints only. Full final evaluations stay separate."""
    panel = prepare(reports)
    if not panel.matched:
        return []
    if not panel.target_steps:
        raise ValueError("Both runs need a fixed target_steps value")
    # prepare() checks target steps, token totals and recorded LR multipliers.
    # Require the paired source, data and training settings as well.
    for field in (
        "first_batch_sha256",
        "validation_sha256",
        "source_sha256",
        "data_revision",
        "pack_batch",
        "batch",
        "accumulation",
        "context",
        "seed",
        "muon_lr",
        "slot_lr",
        "adam_lr",
    ):
        a, b = [panel.reports[k]["stats"].get(field) for k in MODELS]
        if a is None or a != b:
            raise ValueError(f"Unmatched training inputs or settings for {field}")
    for m in MODELS:
        if panel.reports[m]["stats"]["tokens_per_step"] != panel.step_tokens:
            raise ValueError("Inconsistent tokens_per_step")
    history = {m: {h["step"]: h for h in panel.reports[m]["history"]} for m in MODELS}
    out = []
    for right in records(panel):
        if (
            right["phase"] != "interim"
            or right["model"] != EXTRA
            or right.get("reference") != BASE
            or right["n"] != PREFIX
        ):
            continue
        t = right["tokens"]
        left = panel.interim[BASE][t, PREFIX]
        step = t // panel.step_tokens
        if step <= panel.warmup:
            # At step 25 the validation row may precede the next training log.
            lr = step / panel.warmup
            phase = "warmup"
        else:
            logs = [history[m].get(step, {}) for m in MODELS]
            lr = logs[0].get("lr_fraction")
            if lr is None or lr != logs[1].get("lr_fraction"):
                raise ValueError(f"Missing or inconsistent rates at step {step}")
            # The optimizer uses the pre-update step index. Avoid inferring
            # the phase from the rounded multiplier near the boundary.
            phase = (
                "cooldown"
                if step - 1 > COOLDOWN_START * panel.target_steps
                else "plateau"
            )
        out.append(
            {
                "step": step,
                "tokens": t,
                "target_tokens": panel.target_tokens,
                "warmup_steps": panel.warmup,
                "phase": phase,
                "validation_tokens": PREFIX,
                "l2_nll": left["nll"],
                "e_nll": right["nll"],
                "delta_nll": right["nll_delta"],
                "l2_ppl": left["ppl"],
                "e_ppl": right["ppl"],
                "ppl_pct": right["ppl_pct"],
                "l2_accuracy": left.get("accuracy"),
                "e_accuracy": right.get("accuracy"),
                "accuracy_pp": right.get("accuracy_pp"),
                "l2_first": left.get("first_nll"),
                "e_first": right.get("first_nll"),
                "lr_fraction": lr,
                "l2_elapsed_s": left.get("elapsed_s"),
                "e_elapsed_s": right.get("elapsed_s"),
                "e_rows_touched": history[EXTRA].get(step, {}).get("expert_used"),
            }
        )
    return out


def describe(rows):
    if not rows:
        return "Waiting for a shared validation checkpoint."
    last = rows[-1]
    return (
        f"At {last['tokens']:,} tokens, Model E scored {last['e_nll']:.5f} "
        f"vs. {last['l2_nll']:.5f} for Token L2 ({last['ppl_pct']:+.2f}% perplexity)."
    )


def report(rows):
    lines = ["# Validation loss at equal training tokens", "", describe(rows)]
    if not rows:
        return "\n".join(lines) + "\n"
    first = rows[0]
    lines += [
        "",
        (
            f"Both models target {first['target_tokens']:,} training tokens. They share a "
            f"{first['warmup_steps']:,}-step warmup and a cosine cooldown over the final 35% "
            "of steps. The rate column gives the learning rate as a fraction of its peak."
        ),
        "",
        (
            f"Each pair uses the same {PREFIX:,} validation tokens. "
            "Differences are Model E minus Token L2. Negative values favor Model E. "
            "The figure omits warmup. Each model has one training run."
        ),
        "",
        "![Loss and perplexity differences at equal training tokens](equal-tokens.png)",
        "",
        "| Training tokens | Phase | L2 loss | E loss | Δ loss | Δ PPL | Rate |",
        "|---:|:---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['tokens']:,} | {r['phase']} | {r['l2_nll']:.5f} | {r['e_nll']:.5f} | "
            f"{r['delta_nll']:+.5f} | {r['ppl_pct']:+.2f}% | {r['lr_fraction']:.4f} |"
        )
    lines += [
        "",
        "[Numeric results](equal-tokens.csv) · [Final scores and ablations](RESULTS-E.md) · [Model details](MODEL-E.md)",
    ]
    return "\n".join(lines) + "\n"


def draw(rows):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    pts = [
        r for r in rows if r["phase"] != "warmup" and r["validation_tokens"] == PREFIX
    ]
    if not pts:
        return None
    target = pts[0]["target_tokens"] / 1e6
    boundary = target * COOLDOWN_START
    xx = [r["tokens"] / 1e6 for r in pts]
    ink, muted, grid = "#112f43", "#476076", "#d9e3eb"
    fig = Figure(figsize=(12.4, 8.15), facecolor="white")
    FigureCanvasAgg(fig)

    def label(x, y, s, size=11, color=ink, weight="normal", ha="left"):
        fig.text(x, y, s, ha=ha, va="center", color=color, size=size, fontweight=weight)

    label(0.055, 0.94, "Validation loss at equal training tokens", 21, weight="bold")
    label(0.948, 0.94, "DualEngram 100M", 12, muted, ha="right")
    label(
        0.055,
        0.885,
        f"FineWeb-Edu   ·   {PREFIX:,} validation tokens   ·   Same training order and learning rate schedule",
        11,
        muted,
    )
    ax = fig.add_axes([0.09, 0.518, 0.86, 0.265])
    gap = fig.add_axes([0.09, 0.188, 0.86, 0.225], sharex=ax)
    for axes in (ax, gap):
        axes.set_axisbelow(True)
        axes.spines[:].set_visible(False)
        axes.tick_params(axis="both", length=0, labelsize=10, colors=muted, pad=8)
        axes.grid(axis="y", color=grid, linewidth=0.9)
        axes.yaxis.set_major_locator(MaxNLocator(nbins=5))
        axes.yaxis.get_major_formatter().set_useOffset(False)
        # Keep the entire planned axis even for a partial report. Shading
        # follows the shared schedule, independently of observed checkpoints.
        axes.set_xlim(0, target)
        axes.axvspan(boundary, target, color="#eaf0f6", zorder=-5)
    gap.xaxis.set_major_locator(MaxNLocator(nbins=9))
    gap.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    gap.set_xlabel("Training tokens (millions)", color=muted, labelpad=9, fontsize=11)
    ax.tick_params(labelbottom=False)
    label(0.09, 0.827, "Loss in nats per token", 13, weight="bold")
    for col, name, color, marker in (
        ("l2_nll", "Token L2", "#235e9d", "o"),
        ("e_nll", "Model E", "#b84a19", "s"),
    ):
        ax.plot(
            xx,
            [r[col] for r in pts],
            label=name,
            color=color,
            marker=marker,
            lw=2.1,
            markersize=5.7 if marker == "o" else 4.3,
            markerfacecolor="white" if marker == "o" else color,
            markeredgewidth=1.35,
        )
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(1.01, 1.055),
        ncols=2,
        frameon=False,
        fontsize=11,
        labelcolor="linecolor",
    )
    label(0.09, 0.456, "Change in perplexity relative to Token L2", 13, weight="bold")
    label(0.95, 0.456, "Below zero favors Model E", 11, muted, ha="right")
    gap.axhline(0, color=ink, linewidth=1.05)
    gap.plot(
        xx,
        [r["ppl_pct"] for r in pts],
        color="#007867",
        marker="o",
        lw=1.9,
        markersize=4.5,
    )
    gap.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}%"))
    gap.margins(y=0.14)
    label(0.055, 0.074, describe(pts), 10.6, weight="bold")
    label(
        0.055,
        0.033,
        f"Shading marks the shared cooldown from 65% of the planned {pts[0]['target_tokens']:,} tokens. Warmup omitted.",
        10,
        muted,
    )
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("."))
    parser.add_argument("--local", type=Path)
    args = parser.parse_args(argv)
    rows = rows_for(load_reports(args.local))
    print(describe(rows))
    figure = draw(rows)
    if figure is None:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "equal-tokens.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "EQUAL-TOKENS.md").write_text(report(rows), encoding="utf-8")
    figure.savefig(args.out / "equal-tokens.png", dpi=180)


if __name__ == "__main__":
    main()
