"""Render the study reports from aggregate outputs only."""

import json
import statistics as stats
from pathlib import Path

ROOT = Path("reports")
COLORS = ["#075985", "#ae4008", "#047857"]

STUDIES = {
    1: (
        "Can loss improve while predictions remain too high?",
        "Compare the mature historical rate with a 60-iteration boosted tree. The tree reduces both losses in every year but the average prediction still exceeds the annual observed rate by 2.46 percentage points. See the [original experiment](../report.md) for permutation importance.",
    ),
    2: (
        "What does a random split hide?",
        "Keep a seeded half of each year's disbursements for testing. Compare the expanding tree with an equal-sized random training sample drawn from all years except those test rows. The random tree can see labels unavailable at forecast time, including other loans from the test cohort. Its mean Brier score looks 0.00075 better and its AUC rises by 0.027. This negative control mixes changes in cohort composition with premature label access. The difference is specific to this dataset.",
    ),
    3: (
        "When does old history hurt?",
        "Compare an expanding tree with a tree trained on only the latest four mature cohorts. The shorter history reduces mean Brier loss and brings the mean prediction closer to the observed rate. It also **increases** 2014 loss from 0.01707 to 0.01939. Window selection would require a separate validation period. These five test outcomes cannot be used to select a production window.",
    ),
    4: (
        "Can a mature calibration cohort repair drift?",
        "Freeze a tree trained through year T−8. Fit a logistic regression on its clipped log-odds for T−4 and evaluate both on T. This separates training, calibration and testing by the three-year outcome window. Mean Brier loss drops by 0.00307 and annual ranking stays unchanged. The adjusted model now slightly underpredicts on average. Compare only against the frozen tree here, whose training cutoff is four years earlier than the main baseline.",
    ),
    5: (
        "Does combining models improve stability?",
        "Fit standardized logistic regression and a boosted tree on the same mature rows. Average probabilities with fixed equal weights. The blend improves mean Brier loss versus both components and has higher mean log loss than the tree. Logistic regression ranks best by AUC. Model diversity helps one scoring rule and cannot substitute for probability calibration. The small number of cohorts limits conclusions about stability.",
    ),
}


def line_chart(name, series, labels, low, high, axis, digits=3):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 340" font-family="sans-serif" font-size="14" fill="#102a43">',
        '<rect width="800" height="340" fill="#f8fafc"/>',
        f'<text x="25" y="32" font-weight="bold">{axis}</text>',
    ]
    for i in range(5):
        y = 288 - i * 53
        parts.append(
            f'<path d="M90 {y}H755" stroke="#cbd5e1"/><text x="20" y="{y + 5}">{low + (high - low) * i / 4:.{digits}f}</text>'
        )
    for j, label in enumerate(labels):
        if len(labels) <= 10 or j == 0 or (j + 1) % 20 == 0:
            parts.append(
                f'<text x="{90 + 665 * j / (len(labels) - 1):.1f}" y="316" text-anchor="middle">{label}</text>'
            )
    for i, (title, values) in enumerate(series.items()):
        pts = [
            (90 + 665 * j / (len(values) - 1), 288 - 212 * (v - low) / (high - low))
            for j, v in enumerate(values)
        ]
        coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        color = COLORS[i]
        dash = ["", "8 4", "2 3"][i]
        parts.append(
            f'<g stroke="{color}" stroke-width="2.5" stroke-dasharray="{dash or "none"}"><path d="M{260 + 170 * i} 27h28"/><polyline fill="none" points="{coords}"/></g><text x="{295 + i * 170}" y="32" fill="{color}">{title}</text>'
        )
        if len(pts) <= 10:
            for x, y in pts:
                parts.append(
                    f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="{color}"/>'
                )
    (ROOT / name).write_text("\n".join(parts + ["</svg>"]) + "\n")


def annual(i, rows):
    title, note = STUDIES[i]
    models = list(dict.fromkeys(r["model"] for r in rows))
    series = {m: [r["brier"] for r in rows if r["model"] == m] for m in models}
    line_chart(
        f"{i:02}.svg",
        series,
        range(2014, 2019),
        0.014,
        0.026,
        "Brier loss · lower is better",
    )
    body = [
        f"# {i:02} · {title}",
        "",
        note,
        "",
        f"![Annual Brier loss]({i:02}.svg)",
        "",
        "## Equal-weight annual averages",
        "",
        "| Model | Brier | Annual SD | Log loss | ROC AUC | Predicted | Observed |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model in models:
        group = [r for r in rows if r["model"] == model]

        def mean(k, group=group):
            return stats.mean(r[k] for r in group)

        body.append(
            f"| {model} | {mean('brier'):.5f} | {stats.stdev(series[model]):.5f} | {mean('log_loss'):.5f} | {mean('auc'):.4f} | {mean('predicted'):.2%} | {mean('observed'):.2%} |"
        )
    body.extend(
        [
            "",
            "## Test cohorts",
            "",
            "| Year | Model | Rows | Observed | Predicted | Brier | Log loss | ROC AUC |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in rows:
        body.append(
            "| {year} | {model} | {n:,} | {observed:.2%} | {predicted:.2%} | {brier:.5f} | {log_loss:.5f} | {auc:.4f} |".format(
                **r
            )
        )
    if i == 4:
        curves = {
            m: [
                (b["predicted"], b["observed"])
                for r in rows
                if r["year"] == 2018 and r["model"] == m
                for b in r["bins"]
            ]
            for m in models
        }
        reliability(curves)
        body.extend(
            [
                "",
                "## 2018 reliability",
                "",
                "![Observed versus predicted probabilities](reliability.svg)",
                "",
                "Each marker summarizes one predicted-risk group. Equal predicted values stay together. The diagonal marks perfect agreement. These descriptive bins can obscure differences inside a group.",
            ]
        )
    body.extend(
        [
            "",
            "## Protocol",
            "",
            "Run `uv run --locked python studies.py` and then `uv run --locked python publish.py`. See [methods, data and caveats](../research.md) and [annual aggregates](../results.json). Annual SD measures sample dispersion in Brier loss across five years.",
            "",
        ]
    )
    (ROOT / f"{i:02}.md").write_text("\n".join(body))


def reliability(curves):
    top = max(max(p, v) for curve in curves.values() for p, v in curve) * 1.08
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 510" font-family="sans-serif" font-size="14" fill="#102a43"><rect width="520" height="510" fill="#f8fafc"/>',
        '<path d="M70 50V440H460 M70 440L460 50" fill="none" stroke="#94a3b8"/>',
        '<text x="220" y="495">Predicted rate</text><text x="20" y="24">Observed rate</text>',
    ]
    for j in range(5):
        tick = f"{j * top / 4:.1%}"
        parts.append(
            f'<text x="10" y="{445 - 390 * j / 4}">{tick}</text><text text-anchor="middle" x="{70 + 390 * j / 4}" y="462">{tick}</text>'
        )
    for i, (name, curve) in enumerate(curves.items()):
        points = " ".join(
            f"{70 + 390 * p / top:.2f},{440 - 390 * y / top:.2f}" for p, y in curve
        )
        parts.append(
            f'<text x="{205 + 120 * i}" y="24" fill="{COLORS[i]}">{name}</text><polyline points="{points}" stroke="{COLORS[i]}" fill="none"/>'
        )
        for p, y in curve:
            parts.append(
                f'<circle cx="{70 + 390 * p / top:.2f}" cy="{440 - 390 * y / top:.2f}" r="3" fill="{COLORS[i]}"/>'
            )
    (ROOT / "reliability.svg").write_text("\n".join(parts + ["</svg>"]) + "\n")


def panel(data):
    rows = data["rows"]
    series = {key: [r[key] for r in rows] for key in ("raw_ic", "residual_ic")}
    line_chart("06.svg", series, range(1, 121), -0.2, 0.8, "Rank correlation", 2)
    body = [
        "# 06 · Does removing shared exposure improve ranking?",
        "",
        "Simulated outcomes reward a common factor in 71 periods and penalize it in 49. Residualizing within each period removes nearly all linear factor exposure. It improves average rank correlation when the factor reverses and sacrifices signal when it persists.",
        "",
        "![Raw and residual rank correlations](06.svg)",
        "",
        "| Periods | Count | Raw IC | Residual IC | Raw SD | Residual SD |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, sign in [("All", None), ("Positive", 1), ("Negative", -1)]:
        selected = [r for r in rows if sign is None or r["regime"] == sign]
        values = [
            f"{func(r[key] for r in selected):.4f}"
            for func in (stats.mean, stats.stdev)
            for key in series
        ]
        body.append(f"| {label} | {len(selected)} | " + " | ".join(values) + " |")
    lo, hi = data["interval"]
    body.extend(
        [
            "",
            f"The paired change in mean rank IC was {data['mean_delta']:+.4f}. The 95% circular block bootstrap interval [{lo:+.4f}, {hi:+.4f}] includes zero. That leaves considerable uncertainty about the average gain even as the observed dispersion falls.",
            "",
            "IC is the within-period Spearman correlation. SD is its sample standard deviation across periods. Resample 2,000 sequences of 20 contiguous six-period blocks, with wraparound. Block length is a modelling choice and long regimes can span multiple blocks.",
            "",
            "Run `uv run --locked python panel.py` followed by `uv run --locked python publish.py`. See [simulation and limitations](../research.md) and [period data](../panel.json).",
            "",
        ]
    )
    (ROOT / "06.md").write_text("\n".join(body))


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    rows = json.loads(Path("results.json").read_text())
    for i in STUDIES:
        annual(i, [r for r in rows if r["experiment"] == i])
    panel(json.loads(Path("panel.json").read_text()))
