"""
Predicting Grade A loans on Lending Club data: logistic regression.

Reproduces the final model of the MGCR 271 team project in Python:
loads the public OpenIntro `loans_full_schema` dataset (10,000 Lending Club loans),
builds the predictors, splits 70/30 into training and back-testing sets, fits the
logistic regression by maximum likelihood, and reports coefficients, odds ratios
and confusion matrices at three classification cutoffs.

Usage:
    python model.py                    # downloads the data from OpenIntro's GitHub
    python model.py path/to/file.csv   # or use a local CSV export of loans_full_schema
"""
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm

RDA_URL = "https://raw.githubusercontent.com/OpenIntroStat/openintro/main/data/loans_full_schema.rda"
PREDICTORS = ["term_60", "total_debit_limit", "debt_to_income", "dti_squared",
              "verified_income_dummy", "delinq_2y"]
CUTOFFS = [0.25, 0.30, 0.50]
# Odds ratios are reported per unit of each predictor. A $1 change in credit limit is
# too small to read, so that one is also shown per $10,000 (the README's "+34%").
READABLE_UNIT = {"total_debit_limit": 10_000}


def load(path=None):
    if path:
        return pd.read_csv(path)
    import io, urllib.request, tempfile, pyreadr        # pip install pyreadr
    with urllib.request.urlopen(RDA_URL) as r, tempfile.NamedTemporaryFile(suffix=".rda") as f:
        f.write(r.read()); f.flush()
        return next(iter(pyreadr.read_r(f.name).values()))


def prepare(df):
    df = df.dropna(subset=["debt_to_income"]).copy()                 # 24 loans have no DTI
    df["gradeA"] = (df["grade"] == "A").astype(int)                   # dependent variable
    df["term_60"] = (df["term"] == 60).astype(int)                    # baseline: 36 months
    df["verified_income_dummy"] = (df["verified_income"] != "Not Verified").astype(int)
    df["dti_squared"] = df["debt_to_income"] ** 2                     # non-linear leverage effect
    return df


def split(df, train_share=0.7, seed=42):
    np.random.seed(seed)
    idx = np.random.permutation(len(df))
    is_train = np.zeros(len(df), dtype=bool)
    is_train[idx[: int(train_share * len(df))]] = True
    return df[is_train], df[~is_train]


def confusion(y, p, cutoff):
    pred = (p >= cutoff).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    return dict(cutoff=cutoff, TN=tn, FP=fp, FN=fn, TP=tp,
                accuracy=(tp + tn) / len(y), sensitivity=tp / (tp + fn),
                specificity=tn / (tn + fp), precision=tp / (tp + fp) if tp + fp else float("nan"))


def fit_model(train):
    """Fit the final logistic regression on the training loans."""
    X_train = sm.add_constant(train[PREDICTORS].astype(float))
    return sm.Logit(train["gradeA"], X_train).fit(disp=False)


def predict(fit, df):
    """Predicted probability of Grade A for each loan in df."""
    return fit.predict(sm.add_constant(df[PREDICTORS].astype(float), has_constant="add")).values


def auc(y, p):
    """Area under the ROC curve (Mann-Whitney form): the chance that a random Grade A loan
    gets a higher predicted probability than a random non-A loan."""
    y = np.asarray(y)
    ranks = pd.Series(p).rank().values
    n1 = y.sum()
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def main():
    df = prepare(load(sys.argv[1] if len(sys.argv) > 1 else None))
    train, test = split(df)
    X_train = sm.add_constant(train[PREDICTORS].astype(float))
    fit = fit_model(train)

    print(f"Loans: {len(df):,}  (training {len(train):,}, back-testing {len(test):,})")
    print(f"McFadden pseudo R^2: {fit.prsquared:.4f}   log-likelihood: {fit.llf:.2f}   AIC: {fit.aic:.2f}\n")
    table = pd.DataFrame({"coef": fit.params, "z": fit.tvalues, "p_value": fit.pvalues,
                          "odds_ratio": np.exp(fit.params)})
    unit = pd.Series({c: READABLE_UNIT.get(c, 1) for c in table.index})
    table["odds_ratio_per"] = unit.map(lambda u: f"{u:,}")
    table["readable_odds_ratio"] = np.exp(fit.params * unit)
    print(table.round(6).to_string(), "\n")

    rows = []
    for c in CUTOFFS:
        tr = confusion(train["gradeA"].values, fit.predict(X_train).values, c)
        te = confusion(test["gradeA"].values, fit.predict(sm.add_constant(test[PREDICTORS].astype(float))).values, c)
        rows.append({"cutoff": c, "train_acc": tr["accuracy"], "test_acc": te["accuracy"],
                     "sensitivity": te["sensitivity"], "specificity": te["specificity"],
                     "precision": te["precision"], "TN": te["TN"], "FP": te["FP"], "FN": te["FN"], "TP": te["TP"]})
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    # Ranking quality on the back-test set, independent of any cutoff
    y = test["gradeA"].values
    p = predict(fit, test)
    print(f"\nBack-test AUC: {auc(y, p):.3f}   (Grade A share in back-test: {y.mean():.1%})")
    # The bar to beat: a "model" that always says "not Grade A"
    print(f"No-skill accuracy (always predict 'not A'): {1 - y.mean():.1%}")


if __name__ == "__main__":
    main()
