# Predicting Grade A Loans on Lending Club

**A logistic regression that explains which borrowers earn Lending Club's top "Grade A" rating, validated on held-out loans.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![statsmodels](https://img.shields.io/badge/statsmodels-logistic%20regression-4B8BBE)
![Excel](https://img.shields.io/badge/Excel-analysis-217346?logo=microsoftexcel&logoColor=white)

Team project (six students) for MGCR 271 Business Statistics, McGill University, Winter 2026.

---

## Results at a glance

| | |
|---|---|
| Data | 9,976 Lending Club loans (public OpenIntro dataset), 24.6% rated Grade A |
| Model | Logistic regression, 6 terms, maximum likelihood |
| Validation | 70% training / 30% back-test (2,993 loans never seen in fitting) |
| Fit | McFadden pseudo-R² 0.218, back-test AUC 0.82 |
| Accuracy | 79.9% on the back-test (79.3% in training: no overfitting) |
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

Only about a quarter of loans are Grade A, so raw accuracy alone flatters any model. The useful reading is the trade-off. A lender screening for safe loans would favour the 0.50 cutoff: when the model says "Grade A" it is right two times out of three, and it almost never mislabels a risky loan. A marketer looking for prime borrowers would use 0.25 and catch four out of five Grade A loans at the cost of more false positives. The AUC of 0.82 says the model ranks borrowers well whichever cutoff is chosen.

## Business takeaways

- **Term is the biggest lever.** Borrowers who can manage a 36-month term are far more likely to qualify for the best rate, so a lender can steer prime customers toward shorter terms.
- **Credit capacity outweighs income.** Annual income was not significant (p = 0.17) once the total credit limit was in the model, so the limit carries the signal.
- **Leverage hurts most at moderate levels.** The squared DTI term shows the penalty flattening at very high ratios, where borrowers are already far from Grade A territory.

## Repository

```
.
├── model.py                      Python reproduction of the final model (all figures above)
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

## My role

I contributed to the modeling (variable selection and the logistic regression), produced and interpreted the results, and ran the methodology sanity check on the final model.

## Data and acknowledgements

Dataset: Lending Club loan data, published by [OpenIntro](https://www.openintro.org/data/index.php?data=loans_full_schema). Course project for MGCR 271, Desautels Faculty of Management, McGill University. Our use of AI tools for the logistic regression is described in the report's AI use acknowledgement.
