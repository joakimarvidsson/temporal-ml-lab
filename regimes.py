"""Walk-forward rank forecasts on simulated cross-sections with a hidden sign switch."""

import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from panel import neutralize

SEEDS = range(1000, 1048)
HORIZONS = (1, 4, 12)
CADENCES = (1, 4, 12)
START, STEPS, WIDTH = 60, 192, 128
WINDOW, EMBARGO = 24, 2
BLOCKS = 4000
BOOTSTRAP_SEED = 1701
OUT = Path("reports")
Array = NDArray[np.float64]
Times = NDArray[np.int64]


def simulate(seed: int) -> tuple[Array, Array, Times]:
    """Generate contemporaneous features, next-period outcomes and audit-only regimes."""
    rng = np.random.default_rng(seed)
    n = START + STEPS + max(HORIZONS)
    features = rng.normal(size=(n, WIDTH, 2))
    for t in range(1, n):
        features[t] = 0.85 * features[t - 1] + np.sqrt(1 - 0.85**2) * features[t]
    # Every path has independent switch dates. Never pass these states to the learner.
    sign = 1 if rng.random() < 0.5 else -1
    state = np.empty(n, dtype=np.int64)
    for i in range(0, n, 40):
        if i == 0:
            state.fill(sign)
        else:
            sign = -sign
            state[i + rng.integers(-6, 7) :] = sign
    outcome = (
        0.4 * features[:, :, 0]
        + 0.8 * state[:, None] * features[:, :, 1]
        + 2 * rng.normal(size=(n, WIDTH))
    )
    return features, outcome, state


def targets(outcome: Array, horizon: int) -> Array:
    """Outcome row t belongs to the interval [t, t+1) and becomes known at t+1."""
    if horizon < 1 or horizon > len(outcome):
        raise ValueError("Invalid outcome horizon")
    return np.lib.stride_tricks.sliding_window_view(outcome, horizon, axis=0).mean(
        axis=-1
    )


def schedule(
    origins: Times, horizon: int, cadence: int, embargo: int
) -> tuple[Times, Times]:
    """Return model vintage and eligible training origins for each forecast."""
    if not len(origins) or min(horizon, cadence) < 1 or embargo < 0:
        raise ValueError("Invalid schedule")
    if np.any(np.diff(origins) != 1):
        raise ValueError("Expected consecutive forecast origins")
    fitted = origins - (origins - origins[0]) % cadence
    rows = fitted[:, None] - embargo - horizon - np.arange(WINDOW - 1, -1, -1)
    if rows.min() < 0 or np.any(rows + horizon + embargo > fitted[:, None]):
        raise ValueError("Insufficient mature history")
    return fitted, rows


def forecasts(
    x: Array, y: Array, origins: Times, horizon: int, cadence: int
) -> tuple[Array, Array, Times]:
    """Fit one two-feature OLS model and a separate one-feature comparator per vintage."""
    if origins[-1] >= len(y) or x.shape[1:] != (y.shape[1], 2):
        raise ValueError("Check feature and label coverage")
    fitted, rows = schedule(origins, horizon, cadence, EMBARGO)
    # Accumulate normal equations per date, then sum only the eligible rows.
    z = x[: len(y)] - x[: len(y)].mean(axis=1, keepdims=True)
    gram = np.einsum("tni,tnj->tij", z, z)
    rhs = np.einsum("tni,tn->ti", z, y - y.mean(axis=1, keepdims=True))
    train = rows[::cadence]
    xx = gram[train].sum(axis=1)
    xy = rhs[train].sum(axis=1)
    beta = np.linalg.solve(xx, xy[..., None])[..., 0]
    index = (fitted - origins[0]) // cadence
    full = np.einsum("tni,ti->tn", z[origins], beta[index])
    stable = z[origins, :, 0] * (xy[:, 0] / xx[:, 0, 0])[index, None]
    return full, stable, origins - fitted


def corr(a: Array, b: Array) -> Array:
    left = a - a.mean(axis=1, keepdims=True)
    right = b - b.mean(axis=1, keepdims=True)
    denom = np.sqrt((left**2).sum(axis=1) * (right**2).sum(axis=1))
    if np.any(denom == 0) or not np.isfinite(denom).all():
        raise ValueError("Invalid cross-section")
    return (left * right).sum(axis=1) / denom


def ranks(a: Array) -> Array:
    """The generator uses continuous values. Fail on ties instead of breaking them by index."""
    ordered = np.argsort(a, axis=1)
    if np.any(np.diff(np.take_along_axis(a, ordered, axis=1), axis=1) == 0):
        raise ValueError("Expected tie-free simulation")
    return np.argsort(ordered, axis=1).astype(float)


def path(seed: int) -> list[dict[str, float]]:
    x, outcome, state = simulate(seed)
    origins = np.arange(START, START + STEPS)
    transitions = np.where(
        np.diff(state, prepend=state[0]) != 0, np.arange(len(state)), 0
    )
    since = (np.arange(len(state)) - np.maximum.accumulate(transitions))[origins]
    factor = x[origins, :, 1]
    result = []
    for horizon in HORIZONS:
        y = targets(outcome, horizon)
        yrank = ranks(y[origins])
        for cadence in CADENCES:
            full, stable, age = forecasts(x, y, origins, horizon, cadence)
            clean = neutralize(full, factor)
            ic = corr(ranks(full), yrank)
            row = {
                "seed": seed,
                "horizon": horizon,
                "refit": cadence,
                "full": float(ic.mean()),
                "stable": float(corr(ranks(stable), yrank).mean()),
                "blend": float(corr(ranks((full + stable) / 2), yrank).mean()),
                "residual": float(corr(ranks(clean), yrank).mean()),
                "abs_exposure": float(np.abs(corr(full, factor)).mean()),
                "abs_residual_exposure": float(np.abs(corr(clean, factor)).mean()),
                "score_correlation": float(corr(ranks(full), ranks(stable)).mean()),
                "post_switch": float(ic[since < 8].mean()),
                "settled": float(ic[since >= 8].mean()),
                "refit_date": float(ic[age == 0].mean()),
                "last_date": float(ic[age == cadence - 1].mean()),
            }
            result.append({k: round(v, 8) for k, v in row.items()})
    return result


def paired(left: Array, right: Array) -> list[float]:
    """Percentile interval for the mean paired difference across independent paths."""
    if left.ndim != 1 or left.shape != right.shape or len(left) < 20:
        raise ValueError("Expected matched simulation paths")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    delta = left - right
    draws = rng.choice(delta, size=(BLOCKS, len(delta))).mean(axis=1)
    return [
        round(float(v), 6) for v in (delta.mean(), *np.quantile(draws, [0.025, 0.975]))
    ]


def study() -> dict:
    rows = [r for seed in SEEDS for r in path(seed)]
    contrasts = []
    for horizon in HORIZONS:

        def series(field: str, refit: int = 1, horizon: int = horizon) -> Array:
            group = [r for r in rows if r["horizon"] == horizon and r["refit"] == refit]
            if [r["seed"] for r in group] != list(SEEDS):
                raise ValueError("Mismatched simulation seeds")
            return np.array([r[field] for r in group])

        for label, a, b in [
            ("fast_minus_slow", series("full"), series("full", 12)),
            ("blend_minus_full", series("blend"), series("full")),
            ("residual_minus_full", series("residual"), series("full")),
            ("settled_minus_post", series("settled"), series("post_switch")),
            ("aged_minus_fresh", series("last_date", 12), series("refit_date", 12)),
        ]:
            contrasts.append(
                {
                    "horizon": horizon,
                    "contrast": label,
                    "estimate_low_high": paired(a, b),
                }
            )
    return {
        "source": "Synthetic only",
        "seeds": list(SEEDS),
        "origins": STEPS,
        "entities": WIDTH,
        "window": WINDOW,
        "embargo": EMBARGO,
        "bootstrap_draws": BLOCKS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "summaries": rows,
        "contrasts": contrasts,
    }


if __name__ == "__main__":
    result = study()
    (OUT / "regimes.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
