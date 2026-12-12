import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import experiment


class Protocol(unittest.TestCase):
    def test_maturity_gap(self):
        train, test = experiment.split(np.arange(2010, 2016), 2014)
        self.assertEqual(train.tolist(), [True, False, False, False, False, False])
        self.assertEqual(test.tolist(), [False, False, False, False, True, False])

    def test_anniversary_and_exclusions(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp, "fixture.csv")
            file.write_text(
                "ApprovalDate,FirstDisbursementDate,ChargeOffDate,GrossApproval,SBAGuaranteedApproval,LoanStatus\n"
                "2010-01-01,2010-02-01,2013-01-31,100,50,CHGOFF\n"
                "2010-01-01,2010-02-01,2013-02-01,200,50,CHGOFF\n"
                "2010-01-01,2010-02-01,,300,50,CHGOFF\n"
                "2010-03-01,2010-02-01,,400,50,PIF\n"
            )
            with (
                patch.object(experiment, "FILES", ["sample"]),
                patch.object(experiment, "source", return_value=str(file)),
            ):
                self.assertEqual(experiment.dataset()["outcome"].tolist(), [1, 0])
