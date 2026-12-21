# Credit-Rank
# Home Credit Default Risk: Predicting Loan Default

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)
![LightGBM](https://img.shields.io/badge/Model-LightGBM-2E8B57)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-189AB4)
![CatBoost](https://img.shields.io/badge/Model-CatBoost-FFCC00?logoColor=black)
![Metric](https://img.shields.io/badge/Metric-ROC%20AUC-6A5ACD)
![Best OOF AUC](https://img.shields.io/badge/Best%20OOF%20ROC%20AUC-0.76124-success)

End-to-end machine learning solution for the **AI and Data Science Competition** organized by the **Matsuo Iwasawa Lab at the University of Tokyo** as part of the **GCI (Global Consumer Intelligence) Course**. Given applicant demographics, financial obligations, employment history, and external credit bureau signals, this pipeline ranks borrowers by their likelihood of loan default—achieving **0.76124 out-of-fold ROC AUC** with a stratified 5-fold rank-averaged ensemble of LightGBM, XGBoost, and CatBoost.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Evaluation Metric](#evaluation-metric)
- [Pipeline Architecture](#pipeline-architecture)
- [Data Exploration & Quality Findings](#data-exploration--quality-findings)
- [Feature Dictionary](#feature-dictionary)
- [Preprocessing & Feature Engineering](#preprocessing--feature-engineering)
- [Validation Strategy & Model Results](#validation-strategy--model-results)
- [Notebook Walkthrough](#notebook-walkthrough)
- [Repository Structure](#repository-structure)
- [Getting Started & Reproduction](#getting-started--reproduction)
- [Important Notes on Predictions & Calibration](#important-notes-on-predictions--calibration)
- [Author & Acknowledgments](#author--acknowledgments)

---

## Project Overview

This project solves a **binary classification** problem in retail credit risk:

- **Training Set (`train.csv`):** `171,202` labeled loan applications with `34` columns (`SK_ID_CURR`, `TARGET`, and `32` raw features).
- **Test Set (`test.csv`):** `61,500` unlabeled loan applications with `33` columns (`SK_ID_CURR` and `32` raw features).
- **Target (`TARGET`):**
  - `1` — Client experienced payment difficulties (late payment exceeding $X$ days on at least one of the first $Y$ installments).
  - `0` — All other cases (repaid on schedule).

The workflow is structured in three progressive stages—moving from leak-free data cleaning and simple holdout baselines to domain-informed feature engineering (**70 features**) and cross-validated gradient-boosted decision tree (GBDT) ensembling.

---

## Evaluation Metric

Submissions are evaluated using **ROC AUC (Area Under the Receiver Operating Characteristic Curve)**:

- ROC AUC measures the probability that a randomly chosen defaulter (`TARGET = 1`) receives a higher predicted risk score than a randomly chosen non-defaulter (`TARGET = 0`).
- Because ROC AUC depends strictly on the **relative ranking** of predictions rather than hard classification thresholds, it remains informative under class imbalance—whereas a trivial classifier predicting `"no default"` for every applicant achieves high accuracy but an ROC AUC of only **`0.50`**.

---

## Pipeline Architecture

```text
Raw Data (train.csv: 171,202 × 34 | test.csv: 61,500 × 33)
        │
        ▼
[1. Exploratory Data Analysis]
    • Missingness checks, class imbalance, categorical skew
    • Placeholder & anomaly discovery ("XNA", 365243 days, OWN_CAR_AGE ≥ 60)
        │
        ▼
[2. Leak-Free Preprocessing]  ← Fitted on training data ONLY
    • Sentinel / outlier cleanup & median/mean imputation
    • Label encoding, count encoding, and one-hot encoding
        │
        ├──► [3a. Holdout Baselines (70% train / 30% validation)]
        │         • Logistic Regression          → 0.7353 ROC AUC
        │         • Random Forest                → 0.7369 ROC AUC
        │         • Simple Probability Average   → 0.7403 ROC AUC
        │
        ▼
[3b. Feature Engineering (32 raw → 70 total features)]
    • External credit score interactions & dispersion (EXT_SOURCE_1/2/3)
    • Repayment & affordability ratios
    • Peer-group deviations (occupation, education, organization)
        │
        ▼
[4. Stratified 5-Fold Cross-Validation]
    • LightGBM (OOF)  → 0.76097 ROC AUC
    • XGBoost  (OOF)  → 0.76017 ROC AUC
    • CatBoost (OOF)  → 0.75904 ROC AUC
        │
        ├──► Stacking Comparison  → 0.76123 ROC AUC
        └──► Rank Averaging       → 0.76124 ROC AUC  ★ Final Model
                    │
                    ▼
           output/submission.csv  (61,500 ranked test predictions)
```

---

## Data Exploration & Quality Findings

Visual and statistical inspection of the raw features surfaced several critical data quality issues addressed before modeling:

- **Placeholder string `"XNA"`:** Appears prominently in `ORGANIZATION_TYPE` (the second-largest category) as a sentinel representing missing/unreported employer categories (commonly paired with pensioners).
- **Sentinel value `365243` in `DAYS_EMPLOYED`:** Encodes non-applicable or missing employment durations (for example, retired/pensioner applicants) rather than ~1,000 years of work history.
- **Implausible car ages in `OWN_CAR_AGE`:** Values follow a natural distribution between `0` and `40` years, followed by an anomalous cluster between `60` and `70` years. Values `>= 60` are treated as outliers and handled during preprocessing.
- **Skewed categorical cardinality:** `ORGANIZATION_TYPE` contains numerous categories with highly uneven sample frequencies, making count encoding and tree-based handling valuable alongside label/one-hot encoding.
- **Missingness across external credit scores:** `EXT_SOURCE_1`, `EXT_SOURCE_2`, and `EXT_SOURCE_3` carry substantial missing values that require careful imputation and interaction handling.
- **Target imbalance:** Default events represent the minority class, motivating stratified sampling and the ranking-based ROC AUC metric.

---

## Feature Dictionary

All 34 columns documented in `HomeCredit_columns_description.xlsx`:

### Identifier & Target
| Column | Description |
| :--- | :--- |
| `SK_ID_CURR` | Unique loan application ID (`0–171,201` in train; `171,202+` in test) |
| `TARGET` | Binary target: `1` = payment difficulties, `0` = all other cases *(train only)* |

### Loan & Contract Details
| Column | Description |
| :--- | :--- |
| `NAME_CONTRACT_TYPE` | Loan type (cash loans or revolving loans) |
| `AMT_CREDIT` | Total credit amount of the loan |
| `AMT_ANNUITY` | Loan annuity payment |
| `AMT_GOODS_PRICE` | For consumer loans, the price of the goods financed by the loan |

### Client Demographics & Household
| Column | Description |
| :--- | :--- |
| `CODE_GENDER` | Gender of the client |
| `CNT_CHILDREN` | Number of children |
| `CNT_FAM_MEMBERS` | Total number of family members |
| `NAME_EDUCATION_TYPE` | Highest education level achieved |
| `NAME_FAMILY_STATUS` | Marital / family status |
| `NAME_HOUSING_TYPE` | Housing situation (e.g., house/apartment, rented, living with parents) |
| `OWN_CAR_AGE` | Age of client's car in years (`>= 60` flagged as outlier) |

### Income, Employment & Application History
| Column | Description |
| :--- | :--- |
| `AMT_INCOME_TOTAL` | Reported income of the client |
| `NAME_INCOME_TYPE` | Income source (e.g., working, commercial associate, pensioner, state servant) |
| `OCCUPATION_TYPE` | Client's occupation category |
| `ORGANIZATION_TYPE` | Employer organization type (contains `"XNA"` placeholder) |
| `DAYS_BIRTH` | Client's age in days relative to application |
| `DAYS_EMPLOYED` | Days since starting current employment (contains `365243` sentinel) |
| `DAYS_REGISTRATION` | Days before application since client changed registration |
| `DAYS_ID_PUBLISH` | Days before application since client changed identity document |
| `DAYS_LAST_PHONE_CHANGE` | Days before application since client changed phone |

### Contact & Regional Indicators
| Column | Description |
| :--- | :--- |
| `FLAG_MOBIL` | Mobile phone provided (`1` = Yes, `0` = No) |
| `FLAG_EMP_PHONE` | Work phone provided (`1` = Yes, `0` = No) |
| `FLAG_WORK_PHONE` | Home phone provided (`1` = Yes, `0` = No) |
| `REGION_POPULATION_RELATIVE` | Normalized population of the client's region (higher = more populated) |
| `REGION_RATING_CLIENT` | Lender rating of the client's region (`1`, `2`, or `3`) |

### External Credit Scores & Credit Bureau Enquiries
| Column | Description |
| :--- | :--- |
| `EXT_SOURCE_1` | Normalized score from external data source 1 |
| `EXT_SOURCE_2` | Normalized score from external data source 2 |
| `EXT_SOURCE_3` | Normalized score from external data source 3 |
| `AMT_REQ_CREDIT_BUREAU_HOUR` | Credit bureau enquiries 1 hour prior to application |
| `AMT_REQ_CREDIT_BUREAU_MON` | Credit bureau enquiries 1 month prior (excluding the last week) |
| `AMT_REQ_CREDIT_BUREAU_QRT` | Credit bureau enquiries 3 months prior (excluding the last month) |
| `AMT_REQ_CREDIT_BUREAU_YEAR` | Credit bureau enquiries 1 year prior (excluding the last 3 months) |

---

## Preprocessing & Feature Engineering

### Leakage-Free Preprocessing
Every imputation statistic and categorical encoding mapping is **fitted exclusively on the training set** and then applied to validation/test sets—preventing any data leakage across splits. Steps include:
- Cleaning sentinel values (`"XNA"`, `365243` days) and implausible outliers (`OWN_CAR_AGE >= 60`).
- Imputing missing numerical values using training-set mean and median statistics.
- Encoding categorical columns using a combination of **label encoding**, **count encoding**, and **one-hot encoding**.

### Engineered Features (70 Total Inputs)
Building on the cleaned base features, the final model consumes **70 features** incorporating:
1. **External credit score interactions & dispersion:** Cross-source combinations and spread measures across `EXT_SOURCE_1`, `EXT_SOURCE_2`, and `EXT_SOURCE_3`.
2. **Repayment & affordability ratios:** Ratio features capturing loan burden relative to income, annuity, and goods value.
3. **Peer-group deviations:** Group-relative statistics benchmarking applicants against peers sharing the same **occupation**, **education level**, or **organization type**.

---

## Validation Strategy & Model Results

Two distinct validation protocols are used in the notebook. Because their splitting schemes differ, **models should only be compared within the same validation setup**—not across setups.

### Setup 1: Holdout Split (70% Train / 30% Validation) — Baselines
| Model | ROC AUC | vs. Best Single Baseline |
| :--- | ---: | ---: |
| Logistic Regression | `0.7353` | `-0.0016` |
| Random Forest | `0.7369` | — |
| **Simple Average (LR + RF)** | **`0.7403`** | **`+0.0034`** |

### Setup 2: Stratified 5-Fold Cross-Validation (Out-of-Fold) — GBDT Ensemble
| Model | OOF ROC AUC | vs. Best Single GBDT (LightGBM) |
| :--- | ---: | ---: |
| CatBoost | `0.75904` | `-0.00193` |
| XGBoost | `0.76017` | `-0.00080` |
| LightGBM *(best single model)* | `0.76097` | — |
| Stacking Ensemble | `0.76123` | `+0.00026` |
| **Rank Averaging Ensemble (Final Model)** | **`0.76124`** | **`+0.00027`** |

**Key takeaways:**
- Combining diverse model families consistently outperforms individual estimators in both setups (`+0.0034` over Random Forest in the holdout stage; `+0.00027` over LightGBM in 5-fold CV).
- **Rank averaging** edges out stacking (`0.76124` vs. `0.76123`, `+0.00001`) while avoiding meta-learner overfitting risk and remaining naturally aligned with the ranking-only ROC AUC metric.

---

## Notebook Walkthrough

`Credit Rank.ipynb` is organized into six sequential sections with embedded plots and written commentary:

1. **Setup & Data Loading** — Mounts Google Drive, verifies required files exist, and loads the CSV datasets with `pandas`.
2. **Understanding the Data (EDA)** — Visualizes distributions across the core features (`NAME_CONTRACT_TYPE`, `AMT_INCOME_TOTAL`, `EXT_SOURCE_2`, `OWN_CAR_AGE`, `ORGANIZATION_TYPE`) and the additional feature set using countplots and histograms; inspects missingness, class imbalance, `"XNA"`/`365243` placeholders, and `OWN_CAR_AGE >= 60` outliers.
3. **Preprocessing** — Handles placeholders/outliers, applies median and mean imputation, performs label/count/one-hot encoding, and creates initial ratio features without test-set leakage.
4. **Baseline Models** — Trains Logistic Regression and Random Forest on a 70/30 holdout split and evaluates their simple average.
5. **Stronger Models & Ensembling** — Builds the 70-feature dataset, trains LightGBM, XGBoost, and CatBoost using stratified 5-fold cross-validation, and compares stacking against rank averaging.
6. **Submission & Packaging** — Exports final predictions to `output/submission.csv` matching `sample_submission.csv` (`SK_ID_CURR`, `TARGET`), and generates `tutorial.zip` (Section 6.3) for course submission.

---

## Repository Structure

```text
Credit-Rank/
├── Credit Rank.ipynb                    # Main Colab/Jupyter notebook (full code, outputs & walkthrough)
├── README.md                            # Project documentation
├── HomeCredit_columns_description.xlsx  # Data dictionary describing all 34 raw columns (not read by code)
├── tutorial.zip                         # Zipped notebook archive generated in Section 6.3 for submission
├── output/
│   └── submission.csv                   # Final rank-averaged predictions for the 61,500 test clients
├── catboost_info/                       # CatBoost training metrics and logs
└── .gitignore                           # Excludes large raw competition CSV datasets
```

### Datasets Excluded via `.gitignore`
Raw competition CSVs are excluded from version control and must be provided separately to re-run training:

https://drive.google.com/drive/folders/1LS1SBkvuo-AQsUxzaIldz5U-5ltCh9lm

| File | Shape | Approx. Size | Role |
| :--- | :--- | ---: | :--- |
| `train.csv` | `171,202 × 34` | `44.3 MB` | Training features and `TARGET` labels |
| `test.csv` | `61,500 × 33` | `15.8 MB` | Unlabeled test features for scoring |
| `sample_submission.csv` | `61,500 × 2` | `0.68 MB` | Reference submission layout (`SK_ID_CURR`, `TARGET`) |

---

## Getting Started & Reproduction

### Dependencies
The notebook installs `catboost` inline via `pip` and expects the following Python packages (tested with **Python 3.9+** / Google Colab default runtime):

```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy lightgbm xgboost catboost openpyxl
```

### Option 1: Run on Google Colab (Original Environment)
1. Download `train.csv`, `test.csv`, and `sample_submission.csv` from the **[shared Google Drive folder](https://drive.google.com/drive/folders/1LS1SBkvuo-AQsUxzaIldz5U-5ltCh9lm)** and upload them into a folder named **`Competition`** directly inside your **My Drive** (`MyDrive/Competition/`). *(Or use **Add shortcut to Drive** inside Google Drive and place the shortcut at `MyDrive/Competition`.)*
2. Open `Credit Rank.ipynb` in Google Colab.
3. Run the cells sequentially from top to bottom. The first cell mounts Google Drive automatically.

> **Custom Drive location?** Update the path in the `%cd` cell as well as the `folder_path` and `base_dir` variables to match your folder location.

### Option 2: Run Locally in Jupyter
1. Clone this repository:
   ```bash
   git clone [https://github.com/70miwa/Credit-Rank.git](https://github.com/70miwa/Credit-Rank.git)
   cd Credit-Rank
2. Place `train.csv`, `test.csv`, and `sample_submission.csv` inside a local folder (e.g., `./data/`).
3. Install dependencies from the command above and launch `Credit Rank.ipynb` in JupyterLab or VS Code.
4. Skip the Google Drive mount cell (`drive.mount(...)`) and point `%cd`, `folder_path`, and `base_dir` to your local data directory.

---

## Important Notes on Predictions & Calibration

- **Rank scores vs. probabilities:** Because the final ensemble uses **rank averaging**, values in `output/submission.csv` represent **risk ordering**, not calibrated default probabilities (PD). This has no negative impact on ROC AUC (which is strictly rank-invariant), though deploying the scores directly for expected-loss pricing (`PD × LGD × EAD`) or decision thresholds would require either using the unranked/stacked probability outputs or applying post-hoc calibration (e.g., Platt scaling or isotonic regression).
- **Reproducibility:** Keep `random_state` seeds consistent across splits and tree models if comparing future feature or hyperparameter experiments against the recorded `0.76124` OOF benchmark.

---

## Author & Acknowledgments

- **Author:** Oluwatomiwa Olawale Agboola ([@70miwa](https://github.com/70miwa))
- **Competition:** AI and Data Science Competition — **Matsuo Iwasawa Lab, University of Tokyo** (*GCI Course*)
- **Contact:** `oluwatomiwaagboola@gmail.com`
