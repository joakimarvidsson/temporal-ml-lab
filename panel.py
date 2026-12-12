"""Control experiment with a known, unstable shared exposure."""

import hashlib
import json
from pathlib import Path

import numpy as np

SEED = 42
PERIODS = 120
ENTITIES = 300
BLOCK = 6


def generate(seed=SEED):
    rng = np.random.default_rng(seed)
    factor, signal, noise = rng.normal(size=(3, PERIODS, ENTITIES))
    # Sticky signs with fixed transition probability. The sign is never a feature.
    regime = np.cumprod(np.where(rng.random(PERIODS) < 0.12, -1, 1))
    score = signal + factor
    target = signal + regime[:, None] * factor + 2 * noise
    return score, factor, target, regime


def neutralize(scores, factors):
    """Remove intercept and one known factor from each contemporaneous cross-section."""
    f = factors - factors.mean(axis=1, keepdims=True)
    centered = scores - scores.mean(axis=1, keepdims=True)
    variance = np.sum(f**2, axis=1, keepdims=True)
    if np.any(variance == 0):
        raise ValueError("Constant factor")
    beta = np.sum(f * centered, axis=1, keepdims=True) / variance
    return centered - beta * f


def correlation(a, b):
    return np.corrcoef(a, b)[0, 1]


def rank_ic(scores, target):
    # Continuous simulated data has no ties.
    return correlation(np.argsort(np.argsort(scores)), np.argsort(np.argsort(target)))


def block_interval(deltas, seed=SEED):
    """Resample whole contiguous blocks within a circular time series."""
    rng = np.random.default_rng(seed)
    n = len(deltas)
    if n < 4 * BLOCK:
        raise ValueError("Too few periods")
    starts = rng.integers(n, size=(2000, (n + BLOCK - 1) // BLOCK))
    indices = (starts[:, :, None] + np.arange(BLOCK)).reshape(len(starts), -1)[
        :, :n
    ] % n
    return np.quantile(deltas[indices].mean(axis=1), [0.025, 0.975]).tolist()


def study():
    raw, factor, target, regime = generate()
    clean = neutralize(raw, factor)
    rows = []
    for i in range(PERIODS):
        rows.append(
            {
                "period": i + 1,
                "regime": int(regime[i]),
                "raw_ic": float(rank_ic(raw[i], target[i])),
                "residual_ic": float(rank_ic(clean[i], target[i])),
                "raw_exposure": float(correlation(raw[i], factor[i])),
                "residual_exposure": float(correlation(clean[i], factor[i])),
            }
        )
    deltas = np.array([r["residual_ic"] - r["raw_ic"] for r in rows])
    digest = hashlib.sha256(
        np.stack([raw, factor, target]).astype("<f8").tobytes()
    ).hexdigest()
    return {
        "seed": SEED,
        "sha256": digest,
        "mean_delta": float(deltas.mean()),
        "interval": block_interval(deltas),
        "rows": rows,
    }


if __name__ == "__main__":
    Path("panel.json").write_text(json.dumps(study(), indent=2, allow_nan=False) + "\n")
