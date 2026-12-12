# Three-year charge-offs by first disbursement year

![Observed and predicted annual rates](rates.svg)

Each test year gets a fresh model. Lower scores are better. The gap between the observed and tree means measures calibration in the large.

| Year | Train | Test | Observed | Tree mean | Base Brier | Tree Brier | Base log loss | Tree log loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2014 | 612,495 | 47,827 | 1.53% | 4.43% | 0.01829 | 0.01707 | 0.11379 | 0.09251 |
| 2015 | 655,112 | 54,254 | 1.84% | 4.09% | 0.02051 | 0.01946 | 0.11864 | 0.10018 |
| 2016 | 693,548 | 56,372 | 2.16% | 3.78% | 0.02308 | 0.02235 | 0.12510 | 0.11181 |
| 2017 | 733,896 | 58,397 | 1.98% | 4.59% | 0.02127 | 0.02084 | 0.11825 | 0.10554 |
| 2018 | 781,723 | 53,535 | 1.74% | 4.68% | 0.01888 | 0.01876 | 0.10946 | 0.09839 |

## Mean increase in Brier score after permutation

- approval amount  +0.00076
- guaranteed share  +0.00016
- days to disbursement  +0.00010

Three shuffles per feature on each full test year, averaged across years. Correlated inputs can share importance. See the [protocol and limits](README.md).
