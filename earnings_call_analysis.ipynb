# Earnings Call Sentiment & Financial Predictors of Class-Action Lawsuits
### Analyst questions and the likelihood of class-action lawsuits: A machine learning approach

---

## Overview

This project classifies whether a firm is subject to a securities class-action (CA) lawsuit using:

- **NLP sentiment scores** extracted from earnings call transcripts (analyst and executive speech)
- **Firm-level financial variables** (size, leverage, accruals, returns, etc.)

All results reported in the paper (Tables 1 to 9, Figures 2 to 4, and Appendices II to VIII) are produced by a single notebook, `earnings_call_analysis.ipynb`. The sample is 672 propensity-score-matched firms (336 with lawsuits, 336 without).

To run it in Google Colab, open
https://colab.research.google.com/github/bthapa94/Sentiment_Code_Submission/blob/main/earnings_call_analysis.ipynb
and choose Runtime, Run all. The notebook clones this repository for the data and installs the required packages.

---

## Repository Structure

```
.
├── earnings_call_analysis.ipynb      # All analyses in the paper
├── requirements.txt                  # Package versions
├── README.md                         # This file
├── LICENSE
├── Financials.csv                    # Financial variables and DROP flag
├── finalca_master_sentiments.xlsx    # Lawsuit firms
├── finalnonca_master_sentiments.xlsx # Matched control firms
└── outputs/                          # Generated files (created on run)
    ├── Replication_Results.xlsx      # All tables, one sheet each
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
| `Financials.csv` | none | `companyid`, `DROP`, `CA`, `year`, `sic_two`, financial variables |

**Sentiment score columns used:**

```
positivewordcount_lm, negativewordcount_lm, lm_sentimentscore       (Loughran-McDonald)
positive_score_fin, negative_score_fin, neutral_score_fin           (FinBERT)
positive_score_v, negative_score_v, neutral_score_v, polarity_text,
positive_score_f, negative_score_f, neutral_score_f                 (VADER, TextBlob, Flair; Table 9 only)
```

**Financial columns used:**

```
pscore, FPS, log_at, sales_growth, ROA, lev, BIGN, LNMAKTCAP, NONDISCTONSV,
accrual_at, std_ret, ret, ret_skew, vol_tot, DISC_ACCRUAL
```

Firms with `DROP = 1` in `Financials.csv` are excluded, leaving the 672 matched firms.

---

## Panel Descriptions

| Panel | Feature Set | CV Strategy | Paper |
|-------|------------|-------------|-------|
| **A** | Financial only (14 features) | StratifiedKFold (K=5) | Table 5, Panel A |
| **B** | Executive sentiment + financials (20 features) | StratifiedKFold (K=5) | Table 5, Panel B |
| **C** | Analyst sentiment + financials (20 features) | StratifiedKFold (K=5) | Table 5, Panel C |
| **D** | Analyst and executive sentiment + financials (26 features) | **StratifiedGroupKFold** (K=5, grouped by `companyid`) | Table 5, Panel D |
| **Robustness** | Analyst sentiment from all five classifiers + financials (26 features), 4 base-rate scenarios | StratifiedGroupKFold | Table 9, Appendices VI and VII |

### Why StratifiedGroupKFold in Panel D?

Panel D combines analyst and executive information for the same company. `StratifiedGroupKFold` keeps all rows for a given `companyid` in the same fold while maintaining class balance, so the same firm cannot appear in both training and test folds.

---

## Methodology

### Pipeline

```
SimpleImputer(mean) → StandardScaler → [SelectKBest (tuning only)] → Classifier
```

### Classifier Benchmarking (Appendix V)

All scikit-learn classifiers are evaluated with the same folds as Table 5. An *overfit filter* retains only models with a train–test accuracy gap ≤ 0.15. Table 5 reports AdaBoost.

### Nested Cross-Validation (Table 7)

Tuning is kept separate from the test data. The outer loop has 25 folds (5 folds repeated 5 times). Within each training fold, an inner 5-fold `RandomizedSearchCV` (n_iter=20) selects the number of features (`SelectKBest`, ANOVA F-test) and the AdaBoost settings. Performance is measured on the held-out outer fold.

### Feature Importance (Table 6, Figure 4)

Permutation importance (accuracy, 20 repeats) is computed for the AdaBoost model of each panel; Table 6 lists the top five features. SHAP values for the Panel C model (Figure 4) show the direction and size of each feature's effect.

### Statistical Significance (Table 8)

The financial-only and analyst-sentiment models are compared with the **corrected resampled t-test** (Nadeau and Bengio 2003), which adjusts for the overlap between training sets. Panel A uses the 25 nested folds; Panel B uses the default models over 50 splits (5 folds repeated 10 times). ROC-AUC and PR-AUC are computed from out-of-fold predicted probabilities (Figures 2 and 3).

### Alternative Boosting Methods (Appendix VIII)

AdaBoost is compared with Gradient Boosting, Histogram Gradient Boosting, XGBoost and LightGBM, each with and without analyst sentiment, over the same 50 splits.

### Robustness to Class Imbalance (Table 9, Appendices VI and VII)

The training folds are re-sampled to 50%, 15%, 10% and 5% lawsuit rates (undersampling of negatives, or oversampling of positives where necessary). The test folds keep the 50/50 composition of the matched sample. **Balanced Accuracy** is the primary metric.

### Descriptive Tables (Tables 1 to 4, Appendices II to IV)

Tables 1 and 2 and the "after matching" columns of Appendix IV use the 672 matched firms. Appendix III and the "before matching" columns of Appendix IV use all firms in `Financials.csv`. Appendix II plots ROC curves of the LM and FinBERT scores across all thresholds.

---

## Outputs

All tables are written to `outputs/Replication_Results.xlsx`, one sheet each:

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
| `Table7`, `Table7_feature_selection` | Nested cross-validation results; how often each feature is selected |
| `Table8`, `Table8A_folds`, `Table8B_folds` | Paired comparisons and the fold-level results behind them |
| `Table9` | AdaBoost across class-imbalance scenarios |
| `AppendixVI`, `AppendixVI_all_models` | All classifiers across class-imbalance scenarios |
| `AppendixVII_PR_AUC` | PR-AUC of AdaBoost by imbalance scenario |
| `AppendixVIII` | Alternative boosting methods |
| `Figure4_quartiles` | Predicted lawsuit probability by quartile of the analyst LM measures |

Figures are saved as PNG (300 dpi) and PDF. In Colab, the last cell downloads all outputs as one zip file.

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

scikit-learn 1.7.2 is needed to reproduce the paper exactly. Panel D uses `StratifiedGroupKFold`, whose fold assignment changed in scikit-learn 1.8, so newer versions give slightly different Panel D results. The first cell of the notebook installs the required versions.

---

## Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `K` | 5 | Number of CV folds |
| `SEED` | 42 | Global random seed |
| `OVERFIT_THRESHOLD` | 0.15 | Max train–test gap to be "compliant" (Appendices V and VI) |
| `n_iter` | 20 | Iterations for the nested `RandomizedSearchCV` (Table 7) |

A full run takes about 30 to 45 minutes. Progress messages are printed for the longer sections.

---

## Notebook Sections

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

