# Predicting Grade A Loans on Lending Club

**A logistic regression that explains which borrowers earn Lending Club's top "Grade A" rating, validated on held-out loans.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![statsmodels](https://img.shields.io/badge/statsmodels-logistic%20regression-4B8BBE)
![Tests](https://github.com/VintageMatress123/lending-club-grade-a-prediction/actions/workflows/tests.yml/badge.svg)
![Excel](https://img.shields.io/badge/Excel-analysis-217346?logo=microsoftexcel&logoColor=white)

Team project (six students) for MGCR 271 Business Statistics, McGill University, Winter 2026.

---

## Results at a glance

| | |
|---|---|
| Data | 9,976 Lending Club loans (public OpenIntro dataset), 24.6% rated Grade A |
| Model | Logistic regression, 6 terms, maximum likelihood |
| Validation | 70% training / 30% back-test (2,993 loans never seen in fitting), plus 5-fold cross-validation |
| Fit | McFadden pseudo-R² 0.218, back-test AUC 0.82 (5-fold: 0.81 ± 0.01) |
| Accuracy | 79.9% on the back-test (79.3% in training: no overfitting), vs 76.1% for always guessing "not A" |
| Strongest driver | A 60-month term cuts the odds of Grade A by **93%** |

<p align="center"><img src="docs/assets/odds_effects.png" width="780" alt="Effect of each factor on the odds of a Grade A rating"></p>

## The question

Lending Club grades every loan from A (safest) to G. A Grade A label means a lower rate for the borrower and lower risk for the investor. Which borrower characteristics actually drive that label, and can we predict it for new applicants?

We tested three hypotheses, and all three hold at the 0.1% level:

1. **Loan term.** Longer loans carry more uncertainty, so a 60-month term should lower the chance of Grade A. *Confirmed: odds ratio 0.066, z = −22.3.*
2. **Financial capacity.** A higher total credit limit signals that other lenders trust the borrower. *Confirmed: +34% odds per extra $10,000 of limit, z = +22.3.*
3. **Leverage.** A higher debt-to-income ratio should lower the odds, with the effect fading at extreme values. *Confirmed: negative linear term and positive squared term, both p < 0.001.*

**A surprise:** borrowers whose income was verified had *lower* odds of Grade A (−48%), even after controlling for leverage, delinquencies and credit limit. One plausible reading: verification is requested more often for applications that already look risky, so it signals scrutiny rather than safety.

## Method

1. **Data.** `loans_full_schema` from OpenIntro: 10,000 Lending Club loans, 55 fields. The 24 loans with no debt-to-income value were dropped.
2. **Dependent variable.** `gradeA` = 1 if the loan's grade is A, else 0.
3. **Variable selection.** Started from 11 candidate predictors. Removed variables with p > 0.20, with collinearity (|r| > 0.30, e.g. mortgage vs rent, loan amount vs credit limit), or adding little for parsimony. Six terms remain: `term_60`, `total_debit_limit`, `debt_to_income`, `debt_to_income²`, `verified_income`, `delinq_2y`.
4. **Estimation.** Logistic regression by maximum likelihood on a random 70% of the loans (seed 42).
5. **Back-testing.** Predictions on the other 30% at three probability cutoffs, with confusion matrices, accuracy, recall, specificity and precision.

## Choosing the cutoff is a business decision

<p align="center"><img src="docs/assets/cutoff_tradeoff.png" width="780" alt="Accuracy, recall and precision at three cutoffs"></p>

| Cutoff | Test accuracy | Recall | Specificity | Precision |
|---:|---:|---:|---:|---:|
| 0.25 | 70.7% | 79.6% | 67.9% | 43.7% |
| 0.30 | 74.6% | 67.5% | 76.9% | 47.8% |
| 0.50 | 79.9% | 30.1% | 95.5% | 67.8% |

Only about a quarter of loans are Grade A, so raw accuracy alone flatters any model: always answering "not Grade A" already scores 76.1% on the back-test, so the 0.50 cutoff adds 3.8 points. The useful reading is the trade-off. A lender screening for safe loans would favour the 0.50 cutoff: when the model says "Grade A" it is right two times out of three, and it almost never mislabels a risky loan. A marketer looking for prime borrowers would use 0.25 and catch four out of five Grade A loans at the cost of more false positives. The AUC of 0.82 says the model ranks borrowers well whichever cutoff is chosen.

## Extended analysis (after the course)

`extended_analysis.py` stress-tests the graded model without changing it. Every number below comes from running it.

**Is it better than guessing?** Yes, but measure it the right way. Accuracy only beats the always-"not A" rule by 3.8 points. The probabilities do much better: the Brier score is 25% lower than a constant guess, and the AUC of 0.82 shows the model ranks borrowers well.

**Was the split lucky?** Slightly. Across 5 cross-validation folds the AUC is 0.81 ± 0.01 (fold range 0.79 to 0.83), a bit under the single split's 0.823. The model holds up, and 0.81 is the honest figure.

**Can the probabilities be trusted?** Yes. Grouped into deciles, predicted and actual Grade A rates line up closely (68% predicted vs 70% actual in the top decile).

<p align="center"><img src="docs/assets/calibration.png" width="560" alt="Calibration: predicted vs actual Grade A share by decile"></p>

**Does leverage really "fade at extreme values"?** Not quite. The fitted curve bottoms out at a DTI of 240, while 99% of loans sit below 59, so the squared term is fitting a handful of outliers. All 33 loans with DTI above 100 are joint applications, where the borrower's own DTI ignores the co-borrower's income. Using the household DTI for those loans, and splitting income verification into its three levels, gives a cleaner model with the same number of terms:

| | Final model | Refined model |
|---|---:|---:|
| Terms | 6 | 6 (no squared term) |
| AIC (lower is better) | 6,145 | **6,064** |
| Pseudo-R² | 0.218 | 0.228 |
| 5-fold AUC | 0.813 | 0.816 |

The verification effect turns out to be a gradient: 34.3% of unverified loans are Grade A, against 21.3% of source-verified and 15.3% of fully verified ones. That supports reading verification as a sign of scrutiny.

**What does interpretability cost?** A gradient-boosted tree model on 36 fields known before grading reaches a 5-fold AUC of 0.874. The six-term regression gives up about 0.06 AUC, and in exchange every effect is an odds ratio a loan officer can read and challenge.

## Business takeaways

- **Term is the biggest lever.** Borrowers who can manage a 36-month term are far more likely to qualify for the best rate, so a lender can steer prime customers toward shorter terms.
- **Credit capacity outweighs income.** Annual income was not significant (p = 0.17) once the total credit limit was in the model, so the limit carries the signal.
- **Leverage hurts, steadily.** Each extra point of debt-to-income lowers the odds. The flattening the squared term suggested comes from joint applications measured on one income (see the extended analysis); on household DTI the penalty is a straight 5% per point.

## Repository

```
.
├── model.py                      Python reproduction of the final model (all figures above)
├── extended_analysis.py          post-course checks: baseline, cross-validation, calibration, refined model
├── tests/                        checks that the reproduction still matches the report (run in CI)
├── requirements.txt
└── docs/
    ├── report.pdf                full report: hypotheses, data, selection, results, appendices
    ├── analysis_workbook.xlsx    regression output, confusion matrices, correlation matrices
    └── assets/                   README charts
```

The original analysis was built in Excel. `model.py` re-implements it in Python with statsmodels and reproduces every coefficient, the pseudo-R², the AIC and all three confusion matrices exactly.

## Run it

```bash
pip install -r requirements.txt
python model.py          # downloads the dataset from OpenIntro's GitHub
```

Or pass a local CSV export of `loans_full_schema`: `python model.py loans.csv`.

```bash
python extended_analysis.py   # the extended analysis section above
pytest                        # confirms the reproduction still matches the report
```

## My role

I contributed to the modeling (variable selection and the logistic regression), produced and interpreted the results, and ran the methodology sanity check on the final model.

## Data and acknowledgements

Dataset: Lending Club loan data, published by [OpenIntro](https://www.openintro.org/data/index.php?data=loans_full_schema). Course project for MGCR 271, Desautels Faculty of Management, McGill University. Our use of AI tools for the logistic regression is described in the report's AI use acknowledgement.
