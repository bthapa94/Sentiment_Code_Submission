# Earnings Call Sentiment & Financial Predictors of Class-Action Lawsuits
### Analyst questions and the likelihood of class-action lawsuits: A machine learning approach

---

## Overview

This project classifies whether a firm is subject to a securities class-action (CA) lawsuit using:

- **NLP sentiment scores** extracted from earnings call transcripts (analyst and executive speech)
- **Firm-level financial variables** (size, leverage, accruals, returns, etc.)

Six analyses are structured as self-contained panels, each producing a labelled Excel workbook.

---

## Repository Structure

```
.
├── earnings_call_analysis.ipynb   # Main notebook (all panels)
├── README.md                      # This file
└── outputs/                       # Generated Excel workbooks (created on run)
    ├── Panel A - Financial Predictors.xlsx
    ├── Panel B - Executive Sentiment Plus Financials.xlsx
    ├── Panel C - Analyst Plus Financials.xlsx
    ├── Panel D - Financials Plus Sentiment (Analyst Plus Executive).xlsx
    ├── Cross_Panel_Comparison_A_vs_C.xlsx
    └── PanelD_Robustness_With_AdaBoost_Analysis.xlsx
```

---

## Input Data Requirements

| File | Required Sheets | Key Columns |
|------|----------------|-------------|
| `finalca_master_sentiments.xlsx` | `Executives`, `Analysts` | `companyid`, sentiment scores |
| `finalnonca_master_sentiments.xlsx` | `Executives`, `Analysts` | `companyid`, sentiment scores |
| `Financials.csv` | — | `companyid`, `DROP`, financial variables |

**Sentiment score columns expected** (VADER, LM, Flair, FinBERT):

```
positive_score_v, negative_score_v, neutral_score_v
positivewordcount_lm, negativewordcount_lm, lm_sentimentscore
polarity_text
positive_score_f, negative_score_f, neutral_score_f
positive_score_fin, negative_score_fin, neutral_score_fin
```

**Financial columns expected:**

```
log_at, sales_growth, ROA, lev, BIGN, LNMAKTCAP, NONDISCTONSV,
LNASSETS, accrual_at, std_ret, ret, ret_skew, vol_tot,
DISC_ACCRUAL, Consv_Accruals
```

Default input paths assume **Google Colab** (`/content/`). Edit the `FILE_PATH_*` variables in **Section 1** to match your environment.

---

## Panel Descriptions

| Panel | Feature Set | CV Strategy | Output File |
|-------|------------|-------------|-------------|
| **A** | Financial only (15 features) | StratifiedKFold (K=5) | `Panel A - Financial Predictors.xlsx` |
| **B** | Executive sentiment + financials (28 features) | StratifiedKFold (K=5) | `Panel B - Executive Sentiment Plus Financials.xlsx` |
| **C** | Analyst sentiment + financials (28 features) | StratifiedKFold (K=5) | `Panel C - Analyst Plus Financials.xlsx` |
| **D** | Combined sentiment + financials (28 features) | **StratifiedGroupKFold** (K=5, grouped by `companyid`) | `Panel D - Financials Plus Sentiment (Analyst Plus Executive).xlsx` |
| **Cross-Panel** | A vs C, AdaBoost only | StratifiedKFold (K=5) | `Cross_Panel_Comparison_A_vs_C.xlsx` |
| **Robustness** | Panel D setup, 4 base-rate scenarios | StratifiedGroupKFold | `PanelD_Robustness_With_AdaBoost_Analysis.xlsx` |

### Why StratifiedGroupKFold in Panel D?

Panel D combines analyst and executive observations for the same company. Without company-level grouping, the same firm's data could appear in both training and test folds (data leakage). `StratifiedGroupKFold` keeps all rows for a given `companyid` in the same fold while maintaining class balance.

---

## Methodology

### Classifier Benchmarking

All scikit-learn classifiers are evaluated via K-fold cross-validation. An *overfit filter* retains only models with a train–test accuracy gap ≤ 0.15.

**Pipeline per model:**
```
SimpleImputer(mean) → StandardScaler → [SelectKBest (tuning only)] → Classifier
```

### Hyperparameter Tuning + Feature Selection

The top 3 compliant models per panel are tuned with `RandomizedSearchCV` (n_iter=30). `SelectKBest(f_classif)` is included in the search grid, testing subsets of 5, 7, 10, 15, and all features simultaneously.

### Feature Importance

Permutation importance (20 repeats) is computed for:
- The best overall model (all features ranked)
- Each of the top 3 models at baseline and post-tuning

### Statistical Significance

All pairwise model comparisons use:
- **Paired t-test** — parametric, compares mean fold-level accuracy
- **Wilcoxon signed-rank test** — non-parametric, compares median fold-level accuracy

Significance levels: α = 0.05 and α = 0.10.

### Robustness to Class Imbalance

The natural CA rate in the sample is approximately 50%. The robustness analysis re-samples the dataset to achieve 5%, 10%, and 15% positive rates (using undersampling of negatives or oversampling of positives where necessary) and re-runs the full benchmark using **Balanced Accuracy** as the primary metric.

---

## Outputs per Panel Workbook

Each Excel file contains up to 13 sheets:

| Sheet | Contents |
|-------|----------|
| `All_Models` | All classifiers, sorted by test accuracy |
| `Compliant` | Models passing the overfit filter |
| `Top_3` | Top 3 compliant models |
| `Best_Model` | Single-row summary of the winner |
| `FeatImp_All` | Permutation importance, all features |
| `FeatImp_Top5` | Top 5 most important features |
| `Pairwise_TTest` | Paired t-test results for top 3 |
| `Pairwise_Wilcoxon` | Wilcoxon test results for top 3 |
| `Hyperparameter_Tuning` | Tuning results incl. selected feature subsets |
| `FeatImp_Top3_Baseline` | Feature importance before tuning |
| `FeatImp_Top3_Tuned` | Feature importance after tuning |
| `FeatImp_Comparison` | Δ importance (tuned − baseline) |
| `Test_Explanation` | Methodology notes |

The **Robustness workbook** additionally includes:

| Sheet | Contents |
|-------|----------|
| `AdaBoost_Summary` | AdaBoost fold-level balanced accuracy across all scenarios |
| `AdaBoost_Only_TTest` | Paired t-tests: AdaBoost across scenarios |
| `AdaBoost_Only_Wilcox` | Wilcoxon tests: AdaBoost across scenarios |
| `Cross_Best_TTest` | Best-model comparisons across scenarios |

---

## Dependencies

```
pandas >= 1.5
numpy >= 1.23
scikit-learn >= 1.2
scipy >= 1.9
matplotlib >= 3.6
xlsxwriter >= 3.0
openpyxl >= 3.0
```

Install with:

```bash
pip install pandas numpy scikit-learn scipy matplotlib xlsxwriter openpyxl
```

---

## Configuration

Key parameters in **Section 4** of the notebook:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `K` | 5 | Number of CV folds |
| `RANDOM_STATE` | 42 | Global random seed |
| `OVERFIT_THRESHOLD` | 0.15 | Max train–test gap to be "compliant" |
| `TOP_N_FEATURES` | 5 | Features shown in FeatImp_Top5 |
| `USE_RANDOMIZED` | True | RandomizedSearchCV vs GridSearchCV |
| `N_ITER_SEARCH` | 30 | Iterations for RandomizedSearchCV |

---

## Notebook Sections

| # | Section | Description |
|---|---------|-------------|
| 0 | Environment Setup | Package installs |
| 1 | Data Loading | Load all four sentiment sheets + financials |
| 2 | Data Cleaning & Financial Merge | Drop flagged companies, left-join financials |
| 3 | NLP Model Performance | ROC curves and metrics for VADER/TextBlob/Flair/FinBERT/LM |
| 4 | Shared Helpers & Config | Pipeline helpers, scoring, param grids |
| 5 | Generic Panel Runner | `run_panel()` — reused by Panels A, B, C |
| 6 | Panel A | Financial predictors only |
| 7 | Panel B | Executive sentiment + financials |
| 8 | Panel C | Analyst sentiment + financials |
| 9 | Panel D | Combined, company-grouped CV |
| 10 | Cross-Panel Comparison | Panel A vs C — AdaBoost |
| 11 | Robustness Analysis | Four base-rate scenarios |
| 12 | Output Summary | Checklist of generated files |
