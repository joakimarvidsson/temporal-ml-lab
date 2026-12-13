"""Guard causal eligibility, paired inference and published simulation evidence."""

import json
import unittest
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

import regimes as r


class RegimeTests(unittest.TestCase):
    def test_training_and_maturity_boundaries(self):
        dates = np.arange(60, 252)
        for h in r.HORIZONS:
            for c in r.CADENCES:
                fit, rows = r.schedule(dates, h, c, r.EMBARGO)
                self.assertTrue(np.all(fit <= dates))
                self.assertTrue(np.all(dates - fit < c))
                np.testing.assert_array_equal(rows[:, -1] + h + r.EMBARGO, fit)
                self.assertTrue(np.all(np.diff(rows, axis=1) == 1))
                self.assertEqual(rows.shape, (192, 24))
        np.testing.assert_array_equal(rows[0], np.arange(23, 47))

    def test_bad_inputs(self):
        for args in [
            (np.arange(2), 4, 1, 2),
            (np.array([60, 62]), 4, 1, 2),
            (np.arange(60, 70), 4, 1, -1),
        ]:
            with self.assertRaises(ValueError):
                r.schedule(*args)
        with self.assertRaises(ValueError):
            r.targets(np.ones((2, 3)), 3)
        with self.assertRaises(ValueError):
            r.ranks(np.ones((2, 3)))

    def test_later_outcomes_cannot_change_earlier_predictions(self):
        x, raw, _ = r.simulate(1000)
        dates = np.arange(60, 73)
        for h in r.HORIZONS:
            y = r.targets(raw, h)
            fp = r.forecasts(x, y, dates, h, 12)
            # Move labels immediately after the first eligible window.
            changed = raw.copy()
            changed[58:] += 1000 * x[58:, :, 1]
            new = r.forecasts(x, r.targets(changed, h), dates, h, 12)
            for j in (0, 1):
                np.testing.assert_allclose(fp[j][:12], new[j][:12])
            self.assertGreater(np.max(np.abs(fp[0][12] - new[0][12])), 1)
            np.testing.assert_array_equal(new[2], list(range(12)) + [0])

    def test_forward_target_uses_exact_interval(self):
        y = np.arange(30, dtype=float).reshape(10, 3)
        a = r.targets(y, 4)
        np.testing.assert_allclose(a[3], y[3:7].mean(axis=0))
        self.assertEqual(a.shape, (7, 3))

    def test_paired_resampling_uses_whole_paths(self):
        x = np.arange(48, dtype=float)
        self.assertEqual(r.paired(x + 3, x), [3, 3, 3])
        with self.assertRaises(ValueError):
            r.paired(x, x[1:])

    def test_direct_ols_matches_fitted_score(self):
        x, raw, _ = r.simulate(1001)
        y = r.targets(raw, 12)
        train = np.arange(23, 47)
        z = x - x.mean(axis=1, keepdims=True)
        beta = np.linalg.lstsq(z[train].reshape(-1, 2), y[train].ravel(), rcond=None)[0]
        scores, _, _ = r.forecasts(x, y, np.array([60]), 12, 1)
        np.testing.assert_allclose(scores[0], z[60] @ beta, atol=1e-12)

    def test_published_evidence(self):
        data = json.loads(Path("reports/regimes.json").read_text())
        records = data["summaries"]
        self.assertEqual(records[:9], r.path(r.SEEDS[0]))
        self.assertEqual(len(records), 432)
        self.assertEqual(
            len({(x["seed"], x["horizon"], x["refit"]) for x in records}), 432
        )
        self.assertTrue(all(x["abs_residual_exposure"] == 0 for x in records))
        self.assertEqual(len(data["contrasts"]), 15)
        for row in data["contrasts"]:
            delta, low, high = row["estimate_low_high"]
            self.assertTrue(low <= delta <= high)
        root = ElementTree.parse("reports/regimes.svg").getroot()
        self.assertEqual(root.attrib["role"], "img")
