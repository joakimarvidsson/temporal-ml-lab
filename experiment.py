# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["duckdb==2.0.1", "numpy==2.5.4", "scikit-learn==1.9.1"]
# ///
"""Compare expanding-window cohort forecasts at first disbursement."""

import hashlib
import os
from pathlib import Path
from urllib.request import urlretrieve

os.environ["OMP_NUM_THREADS"] = "1"
import duckdb
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import brier_score_loss, log_loss

FILES = {
    "FY2000_FY2009": "e0122bce7e468fc1c4bb6f0a24100bfa0ead8c6065332a2b28cb01671ba5273e",
    "FY2010_FY2019": "39aa32b71fb5dbb4bfb178c9b3d597c92bb6903622027c2f8360d13e57d0abb2",
}
FEATURES = ["approval amount", "guaranteed share", "days to disbursement"]


def source(period):
    path = Path(".cache", period + ".csv")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        urlretrieve(
            "https://data.sba.gov/sites/default/files/uploaded_resources/"
            f"FOIA_7a_{period}_asof_260930.csv",
            path,
        )
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != FILES[period]:
            raise ValueError(f"Unexpected snapshot for {period}")
    return str(path)


def dataset():
    return (
        duckdb.connect(config={"threads": 1})
        .execute(
            """
        WITH loans AS (
          SELECT cast(ApprovalDate as date) approved, cast(FirstDisbursementDate as date) funded,
                 cast(ChargeOffDate as date) loss_date, cast(GrossApproval as double) amount,
                 cast(SBAGuaranteedApproval as double) guaranteed, LoanStatus status
          FROM read_csv(?, all_varchar=true)
        )
        SELECT year(funded) cohort, amount, guaranteed/amount share, funded-approved lag_days,
               coalesce(loss_date < funded + interval '3 years', false)::int outcome
        FROM loans WHERE approved <= funded AND year(funded) BETWEEN 2001 AND 2018
          AND amount > 0 AND guaranteed BETWEEN 0 AND amount
          AND (loss_date IS NULL OR loss_date >= funded)
          AND (status != 'CHGOFF' OR loss_date IS NOT NULL)
        ORDER BY ALL
    """,
            [[source(k) for k in FILES]],
        )
        .fetchnumpy()
    )


def split(years, test_year):
    train = years + 3 < test_year
    test = years == test_year
    assert train.any() and test.any()
    assert years[train].max() + 3 < years[test].min()
    return train, test


def run():
    data = dataset()
    year, y = data["cohort"], data["outcome"]
    x = np.column_stack([data[k] for k in ("amount", "share", "lag_days")])
    assert np.isfinite(x).all() and (x[:, 2] >= 0).all()
    rows, points, importance = [], [], []
    for target in range(2014, 2019):
        train, test = split(year, target)
        model = HistGradientBoostingClassifier(
            max_iter=60, max_leaf_nodes=12, early_stopping=False, random_state=42
        ).fit(x[train], y[train])
        actual = y[test]
        baseline = np.full(len(actual), y[train].mean())
        pred = model.predict_proba(x[test])[:, 1]
        scores = [
            metric(actual, p)
            for metric in (brier_score_loss, log_loss)
            for p in (baseline, pred)
        ]
        rows.append(
            f"| {target} | {train.sum():,} | {test.sum():,} | {actual.mean():.2%} | {pred.mean():.2%} | "
            + " | ".join(f"{v:.5f}" for v in scores)
            + " |"
        )
        points.append((actual.mean(), baseline.mean(), pred.mean()))
        importance.append(
            permutation_importance(
                model,
                x[test],
                actual,
                scoring="neg_brier_score",
                random_state=42,
                n_repeats=3,
                max_samples=1.0,
            ).importances_mean
        )
        print(rows[-1], flush=True)
    Path("report.md").write_text(
        """# Three-year charge-offs by first disbursement year

![Observed and predicted annual rates](rates.svg)

Each test year gets a fresh model. Lower scores are better. The gap between the observed and tree means measures calibration in the large.

| Year | Train | Test | Observed | Tree mean | Base Brier | Tree Brier | Base log loss | Tree log loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
"""
        + "\n".join(rows)
        + "\n\n## Mean increase in Brier score after permutation\n\n"
        + "\n".join(
            f"- {name}  {v:+.5f}"
            for name, v in zip(FEATURES, np.mean(importance, axis=0))
        )
        + "\n\nThree shuffles per feature on each full test year, averaged across years. Correlated inputs can share importance. See the [protocol and limits](README.md).\n"
    )
    chart(np.array(points))


def chart(points):
    top = np.ceil(points.max() * 20) / 20
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 700 290" font-family="sans-serif" font-size="15"><rect width="700" height="290" fill="#fafafa"/>'
    ]
    for i in range(5):
        y = 240 - i * 45
        svg.append(
            f'<path d="M75 {y}H640" stroke="#ddd"/><text x="10" y="{y + 5}">{top * i / 4:.1%}</text><text x="{75 + 140 * i}" y="270">{2014 + i}</text>'
        )
    for i, (name, color) in enumerate(
        zip(
            ["Observed", "Historical rate", "Boosted trees"],
            ["#111827", "#b45309", "#0369a1"],
        )
    ):
        coords = " ".join(
            f"{92 + 140 * j},{240 - v / top * 180:.2f}"
            for j, v in enumerate(points[:, i])
        )
        svg.append(
            f'<text x="{85 + i * 205}" y="30" fill="{color}" font-weight="bold">{name}</text><polyline fill="none" stroke="{color}" stroke-width="3" points="{coords}"/>'
        )
    Path("rates.svg").write_text("\n".join(svg + ["</svg>"]) + "\n")


if __name__ == "__main__":
    run()
