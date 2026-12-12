"""Matched annual tests on mature outcomes. No loan-level exports."""

import json
import os
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import experiment

SEED = 42
FEATURES = ("amount", "share", "lag_days")
HORIZON = 3


def features(data, columns=FEATURES):
    if not columns or set(columns) - set(FEATURES):
        raise ValueError("Only disbursement-time inputs allowed")
    x = np.column_stack([data[k] for k in columns])
    if not np.isfinite(x).all():
        raise ValueError("Non-finite features")
    return x


def require_mature(years, train, test):
    if not train.any() or not test.any():
        raise ValueError("Empty split")
    if years[train].max() + HORIZON >= years[test].min():
        raise ValueError("Training outcomes unavailable by test origin")


def windows(years, origin):
    test = years == origin
    eligible = years < origin - HORIZON
    rolling = eligible & (years >= origin - HORIZON - 4)
    calibration = years == origin - HORIZON - 1
    early = years < origin - 2 * HORIZON - 1
    for past, future in [
        (eligible, test),
        (rolling, test),
        (early, calibration),
        (calibration, test),
    ]:
        require_mature(years, past, future)
    return eligible, rolling, early, calibration, test


def fit_tree(x, y, train):
    return HistGradientBoostingClassifier(
        max_iter=60, max_leaf_nodes=12, early_stopping=False, random_state=SEED
    ).fit(x[train], y[train])


def logit(p):
    values = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(values / (1 - values)).reshape(-1, 1)


def record(number, year, model, y, p):
    bins = []
    # Cut on probability values so tied predictions never get split by outcome order.
    boundaries = np.unique(np.quantile(p, np.arange(1, 10) / 10))
    membership = np.searchsorted(boundaries, p)
    for label in np.unique(membership):
        group = np.flatnonzero(membership == label)
        if group.size:
            bins.append(
                {
                    "n": len(group),
                    "observed": float(y[group].mean()),
                    "predicted": float(p[group].mean()),
                }
            )
    return {
        "experiment": number,
        "year": year,
        "model": model,
        "n": len(y),
        "observed": float(y.mean()),
        "predicted": float(p.mean()),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p)),
        "auc": float(roc_auc_score(y, p)),
        "bins": bins,
    }


def leaky_control(years, test, count, seed):
    """Deliberate negative control. Other rows from the same or later cohorts can enter."""
    rng = np.random.default_rng(seed)
    holdout = test & (rng.random(len(years)) < 0.5)
    train = rng.choice(np.flatnonzero(~holdout), count, replace=False)
    return train, holdout


def studies(data):
    years, y = data["cohort"], data["outcome"]
    x = features(data)
    for origin in range(2014, 2019):
        train, rolling, early, cal, test = windows(years, origin)
        actual = y[test]
        expanding = fit_tree(x, y, train).predict_proba(x[test])[:, 1]
        yield record(
            1, origin, "historical", actual, np.full(len(actual), y[train].mean())
        )
        yield record(1, origin, "expanding", actual, expanding)

        random_train, holdout = leaky_control(years, test, train.sum(), SEED + origin)
        leaky = fit_tree(x, y, random_train).predict_proba(x[holdout])[:, 1]
        yield record(2, origin, "expanding", y[holdout], expanding[holdout[test]])
        yield record(2, origin, "random", y[holdout], leaky)

        short = fit_tree(x, y, rolling).predict_proba(x[test])[:, 1]
        yield record(3, origin, "expanding", actual, expanding)
        yield record(3, origin, "rolling", actual, short)

        frozen = fit_tree(x, y, early)
        raw = frozen.predict_proba(x[test])[:, 1]
        calibration_scores = frozen.predict_proba(x[cal])[:, 1]
        mapper = LogisticRegression().fit(logit(calibration_scores), y[cal])
        adjusted = mapper.predict_proba(logit(raw))[:, 1]
        yield record(4, origin, "frozen", actual, raw)
        yield record(4, origin, "calibrated", actual, adjusted)

        linear = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
        p = linear.fit(x[train], y[train]).predict_proba(x[test])[:, 1]
        yield record(5, origin, "linear", actual, p)
        yield record(5, origin, "expanding", actual, expanding)
        yield record(5, origin, "blend", actual, (p + expanding) / 2)
        print("Scored", origin, flush=True)


if __name__ == "__main__":
    rows = list(studies(experiment.dataset()))
    Path("results.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
