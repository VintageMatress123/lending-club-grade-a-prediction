"""
Extended analysis: stress-testing the final model after the course ended.

model.py reproduces the team's graded model exactly. This script leaves that model
alone and asks five follow-up questions about it:

  1. How much better than "always say no" is it?          (no-skill baseline)
  2. Was the 70/30 split lucky?                            (5-fold cross-validation)
  3. Can its probabilities be taken at face value?         (calibration by decile)
  4. Does the debt-to-income curve really flatten?         (turning point + joint loans)
  5. What does keeping the model interpretable cost us?    (gradient-boosting benchmark)

It prints every number quoted in the README's "Extended analysis" section and saves
docs/assets/calibration.png.

Usage:
    python extended_analysis.py                  # downloads the data from OpenIntro's GitHub
    python extended_analysis.py path/to/file.csv # or use a local CSV export
"""
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

from model import PREDICTORS, auc, fit_model, load, predict, prepare, split

FOLDS = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Columns that are set after (or because of) the grade, so they would leak the answer
LEAKS = {"grade", "sub_grade", "interest_rate", "installment", "loan_status", "balance",
         "paid_total", "paid_principal", "paid_interest", "paid_late_fees", "initial_listing_status",
         "disbursement_method", "issue_month"}


def add_refined_features(df):
    """Two fixes suggested by the residuals of the final model.

    - Household DTI: for joint applications, the borrower's own DTI ignores the co-borrower's
      income, which produces the extreme values (up to 469). Every loan with DTI above 100 is
      a joint application. Using debt_to_income_joint for those loans removes the outliers.
    - Verification in three levels instead of two: Not Verified / Source Verified / Verified.
    """
    df = df.copy()
    joint = df["application_type"] == "joint"
    df["dti_household"] = np.where(joint, df["debt_to_income_joint"], df["debt_to_income"])
    df["source_verified"] = (df["verified_income"] == "Source Verified").astype(int)
    df["verified"] = (df["verified_income"] == "Verified").astype(int)
    return df


REFINED = ["term_60", "total_debit_limit", "dti_household", "source_verified", "verified", "delinq_2y"]


def cross_validated_auc(df, cols):
    """AUC of a logistic regression on `cols`, measured on each of 5 held-out folds."""
    scores = []
    for tr, te in FOLDS.split(df, df["gradeA"]):
        X_tr = sm.add_constant(df.iloc[tr][cols].astype(float))
        fit = sm.Logit(df.iloc[tr]["gradeA"], X_tr).fit(disp=False)
        p = fit.predict(sm.add_constant(df.iloc[te][cols].astype(float), has_constant="add"))
        scores.append(auc(df.iloc[te]["gradeA"].values, p.values))
    return np.array(scores)


def gradient_boosting_cv_auc(df):
    """Same 5 folds, but a gradient-boosted tree model on every numeric field that is known
    before the grade is set. It cannot be read like odds ratios; it is here as a ceiling."""
    X = df.select_dtypes("number").drop(columns=[c for c in df.columns if c in LEAKS or c == "gradeA"],
                                        errors="ignore")
    X = X.drop(columns=["dti_squared"], errors="ignore")      # duplicate of debt_to_income for trees
    scores = []
    for tr, te in FOLDS.split(X, df["gradeA"]):
        model = HistGradientBoostingClassifier(random_state=0).fit(X.iloc[tr], df["gradeA"].iloc[tr])
        scores.append(auc(df["gradeA"].iloc[te].values, model.predict_proba(X.iloc[te])[:, 1]))
    return np.array(scores), X.shape[1]


def calibration_table(y, p, bins=10):
    """Average predicted probability vs actual Grade A share, in 10 equal-size groups."""
    t = pd.DataFrame({"predicted": p, "actual": y})
    t["decile"] = pd.qcut(t["predicted"], bins, labels=range(1, bins + 1))
    return t.groupby("decile", observed=True)[["predicted", "actual"]].mean()


def save_calibration_chart(cal, path="docs/assets/calibration.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
    ax.plot([0, 1], [0, 1], color="#9aa5b1", lw=1, ls="--", label="Perfect calibration")
    ax.plot(cal["predicted"], cal["actual"], marker="o", color="#1f5f99", lw=2, label="Final model (back-test)")
    ax.set_xlabel("Predicted probability of Grade A (decile average)")
    ax.set_ylabel("Actual share that were Grade A")
    ax.set_xlim(0, 0.8); ax.set_ylim(0, 0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Predicted probabilities match reality", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    print(f"  chart saved to {path}")


def main():
    df = add_refined_features(prepare(load(sys.argv[1] if len(sys.argv) > 1 else None)))
    train, test = split(df)
    fit = fit_model(train)
    y, p = test["gradeA"].values, predict(fit, test)

    print("1. No-skill baseline (back-test set)")
    acc_50 = ((p >= 0.5).astype(int) == y).mean()
    print(f"  always 'not A': {1 - y.mean():.1%}   model at 0.50 cutoff: {acc_50:.1%}"
          f"   lift: {100 * (acc_50 - (1 - y.mean())):.1f} points")
    brier, brier0 = np.mean((p - y) ** 2), np.mean((train["gradeA"].mean() - y) ** 2)
    print(f"  Brier score: {brier:.3f} vs {brier0:.3f} for a constant guess "
          f"({100 * (1 - brier / brier0):.0f}% better)\n")

    print("2. Cross-validation (5 folds, same 6 terms)")
    cv = cross_validated_auc(df, PREDICTORS)
    print(f"  fold AUCs: {np.round(cv, 3).tolist()}   mean {cv.mean():.3f} ± {cv.std():.3f}"
          f"   (single 70/30 split: {auc(y, p):.3f})\n")

    print("3. Calibration on the back-test set")
    cal = calibration_table(y, p)
    print(cal.round(3).T.to_string())
    save_calibration_chart(cal)
    print()

    print("4. Debt-to-income")
    b = fit.params
    turning = -b["debt_to_income"] / (2 * b["dti_squared"])
    print(f"  the quadratic bottoms out at DTI = {turning:.0f}; 99% of loans are below "
          f"{df['debt_to_income'].quantile(0.99):.0f}")
    high = df[df["debt_to_income"] > 100]
    print(f"  loans with DTI > 100: {len(high)}, of which joint applications: "
          f"{(high['application_type'] == 'joint').sum()}")
    refined = sm.Logit(train["gradeA"], sm.add_constant(train[REFINED].astype(float))).fit(disp=False)
    p_ref = refined.predict(sm.add_constant(test[REFINED].astype(float), has_constant="add")).values
    cv_ref = cross_validated_auc(df, REFINED)
    print("  refined model: household DTI (linear, no squared term) + 3-level verification")
    print(f"  {'':22s}{'final':>10s}{'refined':>10s}")
    print(f"  {'terms':22s}{len(PREDICTORS):>10d}{len(REFINED):>10d}")
    print(f"  {'AIC (lower = better)':22s}{fit.aic:>10.1f}{refined.aic:>10.1f}")
    print(f"  {'pseudo R^2':22s}{fit.prsquared:>10.3f}{refined.prsquared:>10.3f}")
    print(f"  {'back-test AUC':22s}{auc(y, p):>10.3f}{auc(y, p_ref):>10.3f}")
    print(f"  {'5-fold AUC':22s}{cv.mean():>10.3f}{cv_ref.mean():>10.3f}")
    odds = np.exp(refined.params)
    print(f"  odds ratios: household DTI {odds['dti_household']:.3f} per point, "
          f"source verified {odds['source_verified']:.2f}, verified {odds['verified']:.2f}")
    share = df.groupby("verified_income")["gradeA"].mean()
    print("  Grade A share by verification: "
          + ", ".join(f"{k} {v:.1%}" for k, v in share.sort_values(ascending=False).items()) + "\n")

    print("5. The cost of interpretability")
    gb, n_fields = gradient_boosting_cv_auc(df)
    print(f"  gradient boosting on {n_fields} pre-grade fields, 5-fold AUC {gb.mean():.3f} ± {gb.std():.3f}")
    print(f"  final 6-term logistic regression, 5-fold AUC {cv.mean():.3f}"
          f"   -> {gb.mean() - cv.mean():.3f} AUC traded for readable odds ratios")


if __name__ == "__main__":
    main()
