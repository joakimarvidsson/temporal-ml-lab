import json
import unittest
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

import panel
import studies


class LeakageGuards(unittest.TestCase):
    def test_rejects_unavailable_input(self):
        for field in ["ChargeOffDate", "LoanStatus", "outcome", "future_price"]:
            with self.assertRaises(ValueError):
                studies.features({field: np.ones(2)}, (field,))

    def test_purges_both_calibration_boundaries(self):
        years = np.arange(2001, 2019)
        full, rolling, early, cal, test = studies.windows(years, 2018)
        self.assertEqual(years[full].max(), 2014)
        self.assertEqual(years[early].max(), 2010)
        self.assertEqual(years[cal].tolist(), [2014])
        self.assertEqual(years[test].tolist(), [2018])
        self.assertEqual(years[rolling].tolist(), [2011, 2012, 2013, 2014])

    def test_invalid_splits(self):
        years = np.arange(2010, 2019)
        for limit in (2015, 2018):
            with self.assertRaises(ValueError):
                studies.require_mature(years, years <= limit, years == 2018)
        with self.assertRaises(ValueError):
            studies.windows(years, 2012)
        with self.assertRaises(ValueError):
            studies.windows(years, 2019)

    def test_negative_control_has_disjoint_rows_but_premature_labels(self):
        years = np.repeat(np.arange(2001, 2019), 100)
        sampled, test = studies.leaky_control(years, years == 2017, 300, 42)
        self.assertFalse(test[sampled].any())
        self.assertGreater(years[sampled].max(), 2013)

    def test_tied_predictions_stay_together(self):
        row = studies.record(1, 2018, "constant", np.arange(100) % 2, np.full(100, 0.5))
        self.assertEqual(row["bins"], [{"n": 100, "observed": 0.5, "predicted": 0.5}])
        self.assertEqual(row["brier"], 0.25)


class Simulation(unittest.TestCase):
    def test_no_exposure(self):
        score, factor, _, _ = panel.generate()
        residual = panel.neutralize(score, factor)
        np.testing.assert_allclose((residual * factor).mean(axis=1), 0, atol=1e-12)
        with self.assertRaises(ValueError):
            panel.neutralize(score, np.ones_like(factor))

    def test_block_resampling(self):
        self.assertEqual(panel.block_interval(np.ones(120)), [1, 1])
        with self.assertRaises(ValueError):
            panel.block_interval(np.ones(5))

    def test_reproduce_panel(self):
        published = json.loads(Path("panel.json").read_text())
        actual = panel.study()
        self.assertAlmostEqual(actual["mean_delta"], published["mean_delta"], places=10)
        np.testing.assert_allclose(
            actual["interval"], published["interval"], atol=1e-10
        )


class Reports(unittest.TestCase):
    def test_aggregates_reconcile(self):
        rows = json.loads(Path("results.json").read_text())
        self.assertEqual(len(rows), 55)
        for r in rows:
            self.assertEqual(sum(b["n"] for b in r["bins"]), r["n"])
            for k in ["observed", "predicted"]:
                self.assertAlmostEqual(
                    sum(b[k] * b["n"] for b in r["bins"]) / r["n"], r[k]
                )
            if r["experiment"] == 1 and r["model"] == "expanding":
                line = next(
                    s
                    for s in Path("report.md").read_text().splitlines()
                    if s.startswith(f"| {r['year']} ")
                )
                self.assertIn(f"{r['brier']:.5f}", line)
                self.assertIn(f"{r['log_loss']:.5f}", line)

    def test_plot_format(self):
        paths = list(Path("reports").glob("*.svg"))
        self.assertEqual(len(paths), 7)
        for path in paths:
            self.assertTrue(ElementTree.parse(path).getroot().tag.endswith("svg"))
