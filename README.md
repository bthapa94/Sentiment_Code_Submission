# Earnings Call Sentiment & Financial Predictors of Class-Action Lawsuits
### Analyst questions and the likelihood of class-action lawsuits: A machine learning approach

---

## Overview

This project classifies whether a firm is subject to a securities class-action (CA) lawsuit using:

- **NLP sentiment scores** extracted from earnings call transcripts (analyst and executive speech)
- **Firm-level financial variables** (size, leverage, accruals, returns, etc.)

Six analyses are structured as self-contained panels, each producing a labelled Excel workbook.
All results reported in the paper (Tables 1 to 9, Figures 2 to 4, and Appendices II to VIII) are
produced by `paper_replication.ipynb`.

---

## Repository Structure

```
.
├── earnings_call_analysis.ipynb   # Main notebook (all panels)
├── paper_replication.ipynb        # All results reported in the paper
├── paper_replication.py           # Same code as paper_replication.ipynb, as a Python script
├── requirements.txt               # Package versions
├── README.md                      # This file
├── Financials.csv                 # Financial variables and DROP flag
├── finalca_master_sentiments.xlsx
├── finalnonca_master_sentiments.xlsx
└── outputs/                       # Generated files (created on run)
    ├── Panel A - Financial Predictors.xlsx
    ├── Panel B - Executive Sentiment Plus Financials.xlsx
    ├── Panel C - Analyst Plus Financials.xlsx
    ├── Panel D - Financials Plus Sentiment (Analyst Plus Executive).xlsx
    ├── Cross_Panel_Comparison_A_vs_C.xlsx
    ├── PanelD_Robustness_With_AdaBoost_Analysis.xlsx
    ├── Replication_Results.xlsx   # Tables from paper_replication
    ├── Figure2_ROC.png / .pdf
    ├── Figure3_PR.png / .pdf
    ├── Figure4_SHAP.png / .pdf
    ├── AppendixII_ROC_Analysts.png / .pdf
    ├── AppendixII_ROC_Executives.png / .pdf
    └── AppendixVII_PR_Imbalance.png / .pdf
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
pscore, FPS, log_at, sales_growth, ROA, lev, BIGN, LNMAKTCAP, NONDISCTONSV,
LNASSETS, accrual_at, std_ret, ret, ret_skew, vol_tot,
DISC_ACCRUAL, Consv_Accruals
```

Default input paths in `earnings_call_analysis.ipynb` assume **Google Colab** (`/content/`). Edit the `FILE_PATH_*` variables in **Section 1** to match your environment. `paper_replication.ipynb` reads the files from the repository folder and clones the repository when run in Colab.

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

In `paper_replication.ipynb`, Table 5 uses AdaBoost with LM and FinBERT sentiment (6 features per speaker group) and 14 financial variables, with the same CV strategy for each panel.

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

### Nested Cross-Validation (Table 7)

To keep tuning separate from the test data, Table 7 uses nested cross-validation. The outer loop has 25 folds (5 folds repeated 5 times). Within each training fold, an inner 5-fold `RandomizedSearchCV` (n_iter=20) selects the number of features (`SelectKBest`, ANOVA F-test) and the AdaBoost settings. Performance is measured on the held-out outer fold.

### Feature Importance

Permutation importance (20 repeats) is computed for:
- The best overall model (all features ranked)
- Each of the top 3 models at baseline and post-tuning

SHAP values for the Panel C AdaBoost model (Figure 4) show the direction and size of each feature's effect.

### Statistical Significance

All pairwise model comparisons use:
- **Paired t-test** — parametric, compares mean fold-level accuracy
- **Wilcoxon signed-rank test** — non-parametric, compares median fold-level accuracy

Significance levels: α = 0.05 and α = 0.10.

Table 8 compares the financial-only and analyst-sentiment models with the **corrected resampled t-test** (Nadeau and Bengio 2003), which adjusts for the overlap between training sets. Panel A uses the 25 nested folds; Panel B uses the default models over 50 splits (5 folds repeated 10 times). ROC-AUC and PR-AUC are computed from out-of-fold predicted probabilities.

### Alternative Boosting Methods (Appendix VIII)

AdaBoost is compared with Gradient Boosting, Histogram Gradient Boosting, XGBoost and LightGBM, each with and without analyst sentiment, over the same 50 splits.

### Robustness to Class Imbalance

The natural CA rate in the sample is approximately 50%. The robustness analysis re-samples the dataset to achieve 5%, 10%, and 15% positive rates (using undersampling of negatives or oversampling of positives where necessary) and re-runs the full benchmark using **Balanced Accuracy** as the primary metric.

In `paper_replication.ipynb` (Table 9, Appendices VI and VII), only the training folds are re-sampled; the test folds keep the 50/50 composition of the matched sample, and folds are grouped by `companyid`.

### Descriptive Tables

Tables 1 and 2 and the "after matching" columns of Appendix IV use the 672 matched firms. Appendix III and the "before matching" columns of Appendix IV use all firms in `Financials.csv`. Appendix II plots ROC curves of the LM and FinBERT scores across all thresholds.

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

The **Replication workbook** (`Replication_Results.xlsx`) includes:

| Sheet | Contents |
|-------|----------|
| `Table1_PanelA`, `Table1_PanelB` | Sample by year and by industry |
| `Table2_executives`, `Table2_analysts` | Descriptive statistics of the sentiment variables |
| `AppendixIII` | Summary statistics of the control variables |
| `AppendixIV` | Covariate balance before and after matching |
| `Table3` | Accuracy, precision, recall and F1 of the LM and FinBERT labels |
| `Table4` | Welch t-tests of analyst and executive sentiment |
| `AppendixII` | ROC-AUC of the LM and FinBERT scores |
| `Table5` | AdaBoost results, Panels A to D |
| `AppendixV`, `AppendixV_all_models` | All classifiers by panel (compliant models, and all models) |
| `Table6`, `Table6_all_importances` | Top five features by permutation importance, and all importances |
| `Figures2_3_AUC` | ROC-AUC and PR-AUC by panel |
| `Table7` | Nested cross-validation results |
| `Table7_feature_selection` | How often each feature is selected across the 25 folds |
| `Table8` | Paired comparisons, Panels A and B |
| `Table8A_folds`, `Table8B_folds` | Fold-level results behind Table 8 |
| `Table9` | AdaBoost across class-imbalance scenarios |
| `AppendixVI`, `AppendixVI_all_models` | All classifiers across class-imbalance scenarios |
| `AppendixVII_PR_AUC` | PR-AUC of AdaBoost by imbalance scenario |
| `AppendixVIII` | Alternative boosting methods |
| `Figure4_quartiles` | Predicted lawsuit probability by quartile of the analyst LM measures |

---

## Dependencies

```
scikit-learn == 1.7.2
pandas >= 2.0
numpy >= 1.24
scipy >= 1.10
matplotlib >= 3.7
xgboost >= 2.0
lightgbm >= 4.0
shap >= 0.44
xlsxwriter >= 3.0
openpyxl >= 3.1
```

Install with:

```bash
pip install -r requirements.txt
```

scikit-learn 1.7.2 is needed to reproduce the paper exactly. Panel D uses `StratifiedGroupKFold`, whose fold assignment changed in scikit-learn 1.8, so newer versions give slightly different Panel D results.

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

In `paper_replication.ipynb`, `K` = 5, `SEED` = 42 and `OVERFIT_THRESHOLD` = 0.15; the nested search uses n_iter = 20. A full run takes about 30 to 45 minutes.

---

## Notebook Sections

`earnings_call_analysis.ipynb`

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

`paper_replication.ipynb` (and `paper_replication.py`)

| # | Section | Description |
|---|---------|-------------|
| 0 | Setup | Package installs and version check |
| 1 | Data | Load sentiment sheets and financials, drop flagged companies |
| 2 | Tables 1 and 2, Appendices III and IV | Sample description, descriptive statistics, covariate balance |
| 3 | Tables 3 and 4, Appendix II | Sentiment label performance, Welch t-tests, sentiment ROC curves |
| 4 | Table 5 and Appendix V | AdaBoost, Panels A to D; all classifiers by panel |
| 5 | Table 6 | Permutation feature importance |
| 6 | Figures 2 and 3 | ROC and precision–recall curves |
| 7 | Tables 7 and 8 | Nested and repeated cross-validation, corrected t-tests |
| 8 | Table 9, Appendices VI and VII | Class-imbalance scenarios |
| 9 | Appendix VIII | Alternative boosting methods |
| 10 | Figure 4 | SHAP values for the Panel C model |
| 11 | Save results | Write `Replication_Results.xlsx` |
