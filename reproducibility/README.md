# Supplementary Reproducibility Analysis
### Credit Risk Intelligence

This directory contains a supplementary evaluation of the cleaning policies used in the Credit Risk Intelligence project.

The analysis examines whether different treatments of seven records containing impossible values materially affect Random Forest classification performance.

**Important:** This is a supplementary review conducted after the original project analysis. It does not replace the original notebook, model development workflow, or saved project results.

## 1. Objective

The objective was to compare three approaches to handling invalid records:

1. **Leave unchanged:** Retain the original values.
2. **Correct fields:** Set impossible values to missing while preserving the remaining information in each record.
3. **Remove records:** Exclude the affected records from the training data.

The seven problematic values consisted of five ages above 100 and two employment-length values exceeding the corresponding applicant ages.

The selected correction policy was based on data validity rather than choosing the policy with the highest model score.

## 2. Evaluation Methodology

The supplementary evaluation used:

- 25,932 training records.
- An internal holdout of 6,484 records.
- Stratified 5-fold cross-validation.
- Identical folds across all cleaning policies.
- Random state: 42.
- Imputation fitted within each training fold using preprocessing pipelines.

The sensitivity analysis evaluated two Random Forest feature scenarios:

- **Applicant-Level:** Excludes loan grade and interest rate.
- **Underwriting-Level:** Includes loan grade and interest rate.

The seven problematic records were excluded from the validation folds for consistent policy comparison.

## 3. Cleaning Sensitivity Results

Mean F1-scores across five validation folds:

| Cleaning Policy | Applicant-Level | Underwriting-Level |
|---|---:|---:|
| Leave unchanged | 67.35% | 81.70% |
| Correct fields | 67.28% | 81.65% |
| Remove records | 67.33% | 81.66% |

The differences between policies were very small, with mean F1 varying by less than 0.1 percentage points.

Correcting the invalid values was retained because it preserves valid information within the affected records.

## 4. Holdout Verification

Both final Random Forest models were evaluated again using the existing internal holdout.

The revised evaluation reproduced the original saved predictions and headline metrics without changes.

The Underwriting-Level model:
- Detected 244 defaults missed by the Applicant-Level model.
- Missed 37 defaults detected by the Applicant-Level model.
- Achieved a net difference of 207 additional detected defaults.

**Evaluation limitation:** The holdout had been examined in earlier analysis. It is not an untouched or independent test set.

The supplementary sensitivity analysis does not establish real-world model performance.

## 5. Files in This Directory

| File | Description |
|---|---|
| `evaluate_option_b.py` | Script for reproducing the supplementary evaluation. |
| `results/cleaning_cv_by_fold.csv` | Individual cross-validation results for each fold and policy. |
| `results/holdout_original_vs_revised.csv` | Comparison of original and revised holdout metrics. |
| `results/run_info.json` | Environment information, dataset fingerprint, split sizes, and verification details. |

## 6. Reproducing the Analysis

The evaluation was tested with:

- Python 3.12.3
- NumPy 2.0.2
- Pandas 2.2.2
- Scikit-learn 1.6.1

From the repository root, install the dependencies and run:

```bash
pip install -r requirements.txt

python reproducibility/evaluate_option_b.py --repo . --out reproducibility/results
```

The script reads the original repository data and saved prediction files and writes its evaluation outputs to the specified results directory.

It does not modify the original notebook, dataset, saved predictions, or Power BI report.

## 7. Interpretation

This analysis provides a sensitivity check for the treatment of invalid values and verifies that the final holdout predictions remain unchanged under the revised cleaning methodology.

It does not replace independent external validation, and the limitations documented in the main project README still apply.
