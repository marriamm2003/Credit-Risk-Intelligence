# Credit Risk Intelligence

**Portfolio Risk Analysis and Predictive Credit Default Assessment**

An end-to-end data analytics project that explores credit portfolio risk patterns, develops machine learning models to predict loan defaults, and evaluates how additional underwriting information affects default detection.

## Dashboard Preview

### 1. Portfolio Risk Overview

![Portfolio Risk Overview](images/portfolio-risk-overview.png)

This dashboard explores portfolio composition, default rates across loan grades and purposes, home ownership patterns, and the relationship between loan burden and previous default history.

### 2. Predictive Model Performance

![Predictive Model Performance](images/predictive-model-performance.png)

This dashboard compares machine learning models across different feature scenarios and evaluates Applicant-Level versus Underwriting-Level default prediction performance.

## Business Problem

Credit risk assessment requires understanding both the characteristics of a loan portfolio and the factors associated with borrower default.

This project addresses two main questions:

- What borrower and loan characteristics are associated with higher default rates?
- How does adding underwriting-related information affect the ability to identify default cases?

## Dataset

The project uses the **Credit Risk Dataset** published by Lao Tse on Kaggle.

- Original records: 32,581
- Original features: 12
- Target variable: `loan_status`
- `0`: Non-Default
- `1`: Default

The dataset represents simulated credit bureau information and is used for educational and analytical purposes.

Source: https://www.kaggle.com/datasets/laotse/credit-risk-dataset

License: CC0 Public Domain, as indicated by the dataset publisher.

## Project Workflow

1. **Data Loading and Profiling** — Inspecting dataset structure, data types, missing values, and distributions.
2. **Data Quality Assessment** — Identifying duplicates, missing values, invalid records, and potential outliers.
3. **Data Cleaning** — Applying feature-level corrections while preserving valid records.
4. **Exploratory Data Analysis** — Investigating default patterns across borrower characteristics and loan attributes.
5. **Feature Engineering** — Creating additional features, including log-transformed income.
6. **Machine Learning** — Comparing Logistic Regression, Decision Tree, Random Forest, and Linear SVM across five feature scenarios using stratified cross-validation.
7. **Holdout Evaluation** — Comparing Applicant-Level and Underwriting-Level Random Forest models on the same test set.
8. **Secondary Regression Analysis** — Estimating loan interest rates using Linear Regression.
9. **Power BI Reporting** — Presenting portfolio insights and predictive model performance.

## Key Findings

### Data Preparation

- 165 duplicate copies were removed.
- Final cleaned analytical dataset: 32,416 records.
- Observed default cases: 7,089.
- Overall default rate: 21.87%.

### Classification Performance

The Underwriting-Level Random Forest model achieved:

| Metric | Applicant-Level | Underwriting-Level |
|---|---:|---:|
| Accuracy | 88.20% | 92.95% |
| Precision | 82.95% | 93.80% |
| Recall | 57.97% | 72.57% |
| F1 Score | 68.24% | 81.83% |

The Underwriting-Level model identified **207 additional default cases** on the holdout test set by reducing False Negatives from 596 to 389.

### Interest Rate Estimation

A separate Linear Regression experiment estimated `loan_int_rate`; it did not predict loan default.

- Applicant Profile: R² = 0.2921
- Applicant Profile + Loan Grade: R² = 0.9007

## Tools and Technologies

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- SciPy
- Google Colab
- Power BI

## Repository Structure

- `notebook/` — Main analysis and modeling notebook.
- `data/` — Raw, processed, and Power BI portfolio datasets.
- `outputs/` — Model evaluation results and prediction exports.
- `powerbi/` — Power BI dashboard file.
- `reports/` — Final insights report and profiling report.
- `images/` — Dashboard screenshots.

## Running the Project

The notebook is designed for Google Colab.

1. Open the notebook in Google Colab.
2. Install the packages listed in `requirements.txt`.
3. Run the notebook cells in order.
4. Upload `credit_risk_dataset.csv` when prompted.

The Power BI report uses the CSV files included in this repository. Local data-source paths may need to be updated when opening the PBIX file on another computer.

## Trained Model Artifacts

The trained `.joblib` model files are not included in this repository to keep it lightweight.

All models can be reproduced by running the training and evaluation sections of the Jupyter Notebook. The repository includes the notebook and the exported evaluation results.

## Limitations

- The dataset represents simulated credit bureau information, not verified records from a real financial institution.
- The Applicant-Level and Underwriting-Level comparison is an analytical feature-availability scenario; it does not establish the actual operational timing of every feature.
- The reported metrics are based on a holdout test set and do not represent external validation or guaranteed real-world performance.
- The interest rate regression is a separate estimation experiment, not a default classification model.
