"""Option B evaluation. Reads the original repository, writes only to --out.
Usage (from the repository root):
  python reproducibility/evaluate_option_b.py --repo . --out reproducibility/results
Source commit: 23d3f0c
"""
import argparse, hashlib, json, platform
from pathlib import Path
import numpy as np, pandas as pd, sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

SEED = 42
NUM = ["person_age", "person_income", "person_emp_length", "loan_amnt",
       "loan_percent_income", "cb_person_cred_hist_length"]
CAT = ["person_home_ownership", "loan_intent", "cb_person_default_on_file"]
STAGES = {"Applicant-Level": (NUM, CAT),
          "Underwriting-Level": (NUM + ["loan_int_rate"], CAT + ["loan_grade"])}

def model(num, cat):
    pre = ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True))]), num),
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                  ("encoder", OneHotEncoder(handle_unknown="ignore"))]), cat)])
    return Pipeline([("preprocessor", pre), ("classifier", RandomForestClassifier(
        n_estimators=200, min_samples_leaf=2, class_weight="balanced_subsample",
        random_state=SEED, n_jobs=-1))])

def metrics(y, pred, score):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(Accuracy=accuracy_score(y, pred), Precision=precision_score(y, pred),
        Recall=recall_score(y, pred), F1=f1_score(y, pred), ROC_AUC=roc_auc_score(y, score),
        PR_AUC=average_precision_score(y, score), Balanced_Accuracy=balanced_accuracy_score(y, pred),
        TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp))

def fit_predict(train, test, num, cat):
    cols = num + cat
    Xtr, Xte = train[cols].copy(), test[cols].copy()
    Xtr[num], Xte[num] = Xtr[num].astype("float64"), Xte[num].astype("float64")
    m = model(num, cat).fit(Xtr, train.loan_status)
    return m.predict(Xte), m.predict_proba(Xte)[:, 1]

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True); ap.add_argument("--out", default="results")
a = ap.parse_args(); repo, out = Path(a.repo), Path(a.out); out.mkdir(parents=True, exist_ok=True)

raw_path = repo / "data/raw/credit_risk_dataset.csv"
raw = pd.read_csv(raw_path).drop_duplicates()            # no statistics are learned here
bad_age = raw.person_age > 100
bad_emp = raw.person_emp_length > raw.person_age
problem = raw.index[bad_age | bad_emp]

# Validity rule (policy "correct"), fixed before any score is computed
fixed = raw.copy()
fixed.loc[bad_age, "person_age"] = np.nan
fixed.loc[bad_emp, "person_emp_length"] = np.nan

# Same holdout as the original notebook, checked against its saved predictions
train_idx, test_idx = train_test_split(fixed.index, test_size=0.20, random_state=SEED,
                                       stratify=fixed.loan_status)
saved = pd.read_csv(repo / "outputs/credit_risk_stage_predictions.csv")
assert set(test_idx) == set(saved.Source_Row_Index), "holdout differs from original"
train_idx = pd.Index(train_idx)

# Sensitivity analysis: training data only, identical folds for every policy
folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(
    train_idx, fixed.loc[train_idx, "loan_status"]))
rows = []
for k, (i_tr, i_va) in enumerate(folds, 1):
    tr, va = train_idx[i_tr], train_idx[i_va].difference(problem, sort=False)
    for policy in ["unchanged", "correct", "remove"]:
        train = {"unchanged": raw.loc[tr], "correct": fixed.loc[tr],
                 "remove": fixed.loc[tr.difference(problem, sort=False)]}[policy]
        for stage, (num, cat) in STAGES.items():
            pred, score = fit_predict(train, fixed.loc[va], num, cat)
            rows.append(dict(stage=stage, policy=policy, fold=k, train_rows=len(train),
                             validation_rows=len(va), **metrics(fixed.loc[va].loan_status, pred, score)))
cv = pd.DataFrame(rows); cv.to_csv(out / "cleaning_cv_by_fold.csv", index=False)

# Final models: policy fixed to "correct"
final = []
orig = pd.read_csv(repo / "outputs/credit_risk_stage_comparison_metrics.csv").set_index("Prediction_Stage")
y = fixed.loc[test_idx, "loan_status"]
preds = {}
for stage, (num, cat) in STAGES.items():
    pred, score = fit_predict(fixed.loc[train_idx], fixed.loc[test_idx], num, cat)
    preds[stage] = pred
    old = saved[saved.Prediction_Stage == stage].set_index("Source_Row_Index").loc[test_idx]
    old_m = metrics(y, old.Predicted_Loan_Status, old.Default_Risk_Score)
    for name, value in metrics(y, pred, score).items():
        final.append(dict(stage=stage, metric=name, original=old_m[name], revised=value,
                          change=value - old_m[name]))
    print(stage, "predictions that changed:", int((pred != old.Predicted_Loan_Status.to_numpy()).sum()),
          "| largest score change:", float(np.abs(score - old.Default_Risk_Score.to_numpy()).max()))
final = pd.DataFrame(final); final.to_csv(out / "holdout_original_vs_revised.csv", index=False)

actual = (y == 1).to_numpy()
ap_ok, uw_ok = preds["Applicant-Level"][actual] == 1, preds["Underwriting-Level"][actual] == 1
info = dict(python=platform.python_version(), sklearn=sklearn.__version__, pandas=pd.__version__,
    numpy=np.__version__, data_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest(),
    rows=len(fixed), train=len(train_idx), holdout=len(test_idx),
    problem_in_train=len(problem.intersection(train_idx)), problem_in_holdout=len(problem.intersection(test_idx)),
    gained=int((~ap_ok & uw_ok).sum()), lost=int((ap_ok & ~uw_ok).sum()))
(out / "run_info.json").write_text(json.dumps(info, indent=2))

print(json.dumps(info, indent=2))
names = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC", "Balanced_Accuracy", "FN", "FP"]
s = cv.groupby(["stage", "policy"])[names]
print(s.mean().round(5).T.to_string()); print(s.std().round(5).T.to_string())
w = cv.pivot_table(index=["stage", "fold"], columns="policy", values="F1")
print("F1 difference vs correct, by fold"); print(w.sub(w.correct, axis=0).round(5).to_string())
g = cv[cv.policy == "correct"].pivot(index="fold", columns="stage", values=["Recall", "F1", "FN"])
print("per-fold, policy=correct"); print(g.round(4).to_string())
print(final.to_string(index=False))
