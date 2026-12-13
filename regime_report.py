"""Generate chart and uncertainty tables from the committed synthetic summaries."""

import json
from pathlib import Path
from statistics import mean

ROOT = Path("reports")
COLORS = ("#075985", "#0e7665", "#b64406")


def chart(rows):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 452" font-family="sans-serif" font-size="15" fill="#163046" role="img" aria-labelledby="title desc">',
        '<title id="title">A slower refit schedule lowered mean rank correlation at every horizon</title>',
        '<desc id="desc">Nine synthetic backtests. At the twelve-period horizon, refitting each period scored 0.049 while refitting every twelve scored minus 0.031.</desc>',
        '<rect width="880" height="452" fill="#f6f9fb"/>',
        '<text x="32" y="42" font-size="23" font-weight="bold">How often should we refit?</text>',
        '<text x="32" y="72">Mean cross-sectional rank correlation across 48 simulated paths</text>',
    ]
    for i, cadence in enumerate((1, 4, 12)):
        x = 34 + 264 * i
        title = (
            "Refit every period" if cadence == 1 else f"Refit every {cadence} periods"
        )
        parts.append(
            f'<rect x="{x}" y="99" width="15" height="15" fill="{COLORS[i]}"/><text x="{x + 23}" y="112">{title}</text>'
        )
    for i in range(-1, 5):
        y = 352 - 46 * i
        color = "#65778a" if i == 0 else "#d7e0e8"
        parts.append(
            f'<path d="M94 {y}H855" stroke="{color}"/><text x="72" y="{y + 5}" text-anchor="end">{i * 0.05:.2f}</text>'
        )
    for j, horizon in enumerate((1, 4, 12)):
        mid = 218 + 256 * j
        title = "1 period" if horizon == 1 else f"{horizon} periods"
        parts.append(
            f'<text x="{mid}" y="433" font-weight="bold" text-anchor="middle">{title} ahead</text>'
        )
        for i, cadence in enumerate((1, 4, 12)):
            x = mid + (i - 1) * 71
            value = mean(
                r["full"]
                for r in rows
                if r["horizon"] == horizon and r["refit"] == cadence
            )
            y = 352 - value * 920
            parts.append(
                f'<rect x="{x - 28}" y="{min(y, 352):.2f}" width="56" height="{abs(y - 352):.2f}" fill="{COLORS[i]}"/>'
            )
            parts.append(
                f'<text x="{x}" y="{y - 9 if value > 0 else y + 18:.2f}" text-anchor="middle">{value:.3f}</text>'
            )
    (ROOT / "regimes.svg").write_text("\n".join(parts + ["</svg>"]) + "\n")


def render(data):
    rows = data["summaries"]
    chart(rows)
    lines = [
        "# Delayed outcomes under regime changes",
        "",
        "When the relationship between a factor and its target flips sign, a new fit can still use stale evidence. This controlled simulation varies forecast horizon and retraining frequency while enforcing a fixed embargo after each label matures.",
        "",
        "![Mean rank correlation by horizon and refit interval](regimes.svg)",
        "",
        "## Forecast quality",
        "",
        "Each cell averages period-by-period cross-sectional Spearman correlations within a path, then weights the 48 independent paths equally. The periods are abstract simulation ticks. Higher is better.",
        "",
        "| Horizon | Refit interval | Full model | Stable feature | 50/50 blend | Residual score | Absolute factor exposure | Score rank correlation |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for horizon in (1, 4, 12):
        for cadence in (1, 4, 12):
            subset = [
                r for r in rows if r["horizon"] == horizon and r["refit"] == cadence
            ]
            values = [
                mean(r[k] for r in subset)
                for k in (
                    "full",
                    "stable",
                    "blend",
                    "residual",
                    "abs_exposure",
                    "score_correlation",
                )
            ]
            lines.append(
                f"| {horizon} | {cadence} | "
                + " | ".join(f"{v:.4f}" for v in values)
                + " |"
            )
    lines += [
        "",
        "Exposure is the absolute Pearson correlation of the full model score with the contemporaneous unstable feature. Score rank correlation compares full and stable predictions. The residual score removes the cross-sectional intercept and the estimated exposure to the known factor using only current features. Its measured linear exposure is zero to eight decimal places.",
        "",
        "## Paired differences",
        "",
        "All differences are in rank correlation units. Each bracket gives the 2.5th and 97.5th percentiles of 4,000 paired whole-path bootstrap draws. Outcomes overlap across adjacent dates. Resampling a complete path preserves that dependence, including regime transitions and overlapping training windows.",
        "",
        "| Comparison | 1 period | 4 periods | 12 periods |",
        "|---|---:|---:|---:|",
    ]
    labels = {
        "fast_minus_slow": "Refit every period − every 12",
        "aged_minus_fresh": "Age 11 − age 0, refit every 12",
        "settled_minus_post": "Later dates − first eight after a switch",
        "blend_minus_full": "Blend − full",
        "residual_minus_full": "Residual − full",
    }
    for name, label in labels.items():
        cells = []
        for c in data["contrasts"]:
            if c["contrast"] == name:
                delta, low, high = c["estimate_low_high"]
                cells.append(f"{delta:+.4f} [{low:+.4f}, {high:+.4f}]")
        lines.append("| " + label + " | " + " | ".join(cells) + " |")
    lines += [
        "",
        "The last three comparisons use refits at every origin. Age compares the last and first forecasts made by each twelve-period vintage. These are different dates, so the age effect also reflects the position of the switch within the schedule. The first comparison instead matches both forecasts on the same dates.",
        "",
        "## Interpretation and reproduction",
        "",
        "See the [experiment design and findings](../REGIMES.md), [source](../regimes.py) and [path-level measurements](regimes.json).",
    ]
    (ROOT / "regimes.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    render(json.loads((ROOT / "regimes.json").read_text()))
