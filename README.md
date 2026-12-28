# Credit Risk Intelligence
### Portfolio Risk Analysis and Predictive Credit Default Assessment

**Training context:** Individual project completed as part of Orange Digital Center’s *Data Analysis Using AI* training.

An end-to-end data analytics project exploring credit portfolio risk patterns, developing machine learning models to predict loan defaults, and evaluating how additional underwriting information affects default detection.

## Dashboard Preview

### 1. Portfolio Risk Overview

![Portfolio Risk Overview](images\Credit Risk Intelligence.png)

Explores portfolio composition, default rates across loan grades and purposes, home ownership patterns, and the relationship between loan burden and previous default history.

### 2. Predictive Model Performance

![Predictive Model Performance](images\Predictive Model Performance.png")

Compares machine learning models across different feature scenarios and evaluates Applicant-Level versus Underwriting-Level default prediction performance.

The reported test metrics come from an internal holdout that was previously examined.

## Business Problem

Credit risk assessment requires understanding the characteristics of a loan portfolio and the factors associated with borrower default.

This project addresses two main questions:

1. Which borrower and loan characteristics are associated with higher default rates?
2. How does adding underwriting-related information affect the ability to identify default cases?

## Dataset

The project uses the [Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) published by Lao Tse on Kaggle.

| Dataset Information | Value |
|---|---:|
| Original records | 32,581 |
| Original features | 12 |
| Cleaned records | 32,416 |
| Default cases | 7,089 |
| Overall default rate | 21.87% |

**Target variable:** `loan_status`

- `0`: Non-Default
- `1`: Default

The dataset contains simulated credit bureau information and is used for educational and analytical purposes.

## Project Workflow

1. **Data Loading & Profiling:** Examining dataset structure, data types, missing values, and distributions.
2. **Data Quality Assessment:** Identifying duplicates, missing values, invalid records, and potential outliers.
3. **Data Cleaning:** Correcting invalid values while preserving valid records.
4. **Exploratory Data Analysis:** Investigating default patterns across borrower characteristics and loan attributes.
5. **Feature Engineering:** Creating additional features, including log-transformed income.
6. **Machine Learning:** Comparing Logistic Regression, Decision Tree, Random Forest, and Linear SVM across five feature scenarios using stratified cross-validation.
7. **Model Evaluation:** Comparing Applicant-Level and Underwriting-Level Random Forest models.
8. **Secondary Regression Analysis:** Estimating loan interest rates using Linear Regression.
9. **Power BI Reporting:** Presenting portfolio insights and predictive model performance.

## Model Development and Evaluation

### Feature Scenarios

Two main feature scenarios were used for the final Random Forest comparison:

- **Applicant-Level:** Borrower and requested-loan features, excluding loan grade and interest rate.
- **Underwriting-Level:** The same core features, with the addition of loan grade and interest rate.

### Model Comparison — 5-Fold Cross-Validation

The following results are mean F1-scores across five stratified folds of the training data.

| Model | Applicant-Level | Underwriting-Level |
|---|---:|---:|
| Random Forest | 67.29% | 81.65% |
| Decision Tree | 59.65% | 71.43% |
| Linear SVM | 54.43% | 64.88% |
| Logistic Regression | 54.22% | 64.45% |

Random Forest achieved the highest F1-score and precision among the compared models in both feature scenarios.

### Final Model Results — Internal Holdout

Both Random Forest models were trained on the same 25,932 records and evaluated on the same internal holdout of 6,484 records, using the default 0.50 classification threshold.

**Important:** This holdout had been examined in earlier analysis. It is not an untouched or independent test set.

| Metric | Applicant-Level | Underwriting-Level |
|---|---:|---:|
| Accuracy | 88.20% | 92.95% |
| Precision | 82.95% | 93.80% |
| Recall | 57.97% | 72.57% |
| F1-score | 68.24% | 81.83% |
| ROC-AUC | 87.57% | 92.91% |
| PR-AUC | 78.37% | 88.14% |

Accuracy should be interpreted in the context of class imbalance: predicting non-default for every record would already achieve approximately 78% accuracy.

The Underwriting-Level model identified a **net 207 additional default cases** compared with the Applicant-Level model.

It detected 244 defaults missed by the Applicant-Level model, while missing 37 defaults that the Applicant-Level model had detected.

The Underwriting-Level model still missed 389 default cases.

## Key Business Findings

- **Repayment Burden:** The default rate was 22% when the loan represented 20–30% of income, rising to 69% at 30–40%.
- **Burden and Repayment History:** In the up-to-10% burden band, default rates were 9% for borrowers without a previous default and 26% for those with a previous default. Above 40%, the rates were 72% and 84%, respectively.
- **Loan Grade:** Default rates increased from 9.96% in Grade A to 98.44% in Grade G. Grade G contained only 64 records, so this result should be interpreted cautiously.
- **Home Ownership:** Renters had a 31.61% default rate, compared with 12.62% for mortgage holders and 7.49% for homeowners.
- **Loan Purpose:** Debt consolidation had the highest default rate (28.68%), while venture loans had the lowest (14.85%).

These findings describe associations in the dataset and do not establish causal relationships.

## Secondary Experiment — Interest Rate Estimation

A separate Linear Regression experiment estimated loan interest rates, rather than predicting loan defaults.

| Feature Scenario | R² |
|---|---:|
| Applicant Profile | 0.2921 |
| Applicant Profile + Loan Grade | 0.9007 |

Adding loan grade substantially improved the model's ability to estimate interest rates within this dataset.

## Supplementary Cleaning Sensitivity Review

A post-project supplementary analysis examined how three treatments of seven records containing impossible values affected Random Forest performance.

The seven values consisted of five ages above 100 and two employment lengths of 123 years. They were treated as invalid and set to missing in the selected cleaning policy.

The comparison used 5-fold stratified cross-validation on the training records only, with identical folds and imputation fitted within each training fold.

| Cleaning Policy | Applicant-Level F1 | Underwriting-Level F1 |
|---|---:|---:|
| Leave unchanged | 67.35% | 81.70% |
| Correct fields | 67.28% | 81.65% |
| Remove records | 67.33% | 81.66% |

The policies produced practically indistinguishable results. Correcting the invalid fields was retained because it preserved the valid information in the affected records.

This supplementary analysis did not change the final model predictions or internal holdout metrics.

The detailed evaluation script and results are available in the [`reproducibility/`](reproducibility/) directory.

**Note:** The original notebook's model comparison includes the seven records in its validation folds, producing an Applicant-Level Random Forest F1-score of 67.29%. The supplementary sensitivity review excludes them from validation, producing 67.28%.

## Tools and Technologies

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- SciPy
- Google Colab
- Power BI

## Repository Structure

- `data/` — Raw, processed, and Power BI portfolio datasets.
- `images/` — Dashboard screenshots.
- `notebook/` — Main analysis and modelling notebook.
- `outputs/` — Model evaluation results and prediction exports.
- `powerbi/` — Power BI dashboard file.
- `reports/` — Insights and data profiling reports.
- `reproducibility/` — Supplementary cleaning sensitivity evaluation and its results.

## Running the Project

The main analysis notebook is designed for Google Colab.

1. Open the notebook in Google Colab.
2. Install the packages listed in `requirements.txt`.
3. Run the notebook cells in order.
4. Upload `credit_risk_dataset.csv` when prompted.

The pinned environment was tested locally with Python 3.12.3. It has not been independently tested in Google Colab.

To reproduce the supplementary cleaning sensitivity analysis, run the following command from the repository root:

```bash
pip install -r requirements.txt

python reproducibility/evaluate_option_b.py --repo . --out reproducibility/results
```

The Power BI report uses CSV files included in the repository. Data-source paths may need to be updated when opening the PBIX file on another computer.

## My Contribution

This was an individual project completed as part of Orange Digital Center's Data Analysis Using AI training.

I handled the project workflow, including problem framing, data quality assessment, data cleaning, exploratory analysis, feature engineering, model development and evaluation, Power BI reporting, and final recommendations.

## Limitations

- The dataset contains simulated credit bureau information, not verified records from a real financial institution.
- The dataset does not establish when loan grade and interest rate become available in an actual underwriting process. The comparison is therefore an analytical feature-availability scenario.
- The internal holdout was examined in earlier analysis, and earlier exploratory analysis used the full dataset. There is no independent external validation.
- No business costs or threshold optimisation were applied.
- No model was deployed.
- Real-world use would require independent validation, calibration, explainability, fairness and subgroup checks, regulatory review, and drift monitoring.
- Model results can vary across software versions. The saved results reproduce with the versions pinned in `requirements.txt`.
