# Customer Churn Analysis — Telco Dataset

An end-to-end exploratory data analysis project on the [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (Kaggle), built to understand **why customers churn** and to turn that understanding into a simple, actionable retention rule — without relying on a black-box model.

## Project Goal

Telco companies lose revenue every time a customer leaves. This project asks two questions directly:

1. **Why** are customers churning?
2. **What** can be done, concretely, to reduce it?

Rather than jumping straight to a predictive model, the project deliberately builds understanding first — cleaning, single-column analysis, confounding checks, and interaction effects — before converting the findings into a lightweight, explainable scoring rule a retention team could use immediately.

## Dataset

- **Source:** [WA_Fn-UseC_-Telco-Customer-Churn.csv](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (Kaggle)
- **Size:** 7,043 customers, 21 columns (7,032 after cleaning)
- **Target:** `Churn` (Yes/No) — 26.6% of customers churned

## Project Structure

```
CustomerChurn/
├── UnderstandingCleaningData.ipynb   # Data quality check, cleaning, initial relationship ranking
├── EDA.ipynb                         # Interaction effects & combined-factor analysis
├── RetentionRisk.ipynb               # Final scoring rule + business risk tiers
├── Class/
│   └── two_column_relationship.py    # Custom class: analyzes & visualizes the relationship
│                                      # between any two columns (type, strength, shape)
├── group_comparison.py               # Custom class: compares two customer groups
│                                      # (e.g. churned vs. retained) column by column
├── Dataset/                          # Raw and cleaned data files
├── Report/                           # Saved charts and the exported high-risk customer list
└── picture/                          # Screenshots used in this README
```

### Custom tooling

Two small reusable classes were built for this project rather than relying only on ad-hoc code:

- **`TwoColumnRelationship`** — given any two columns, detects whether the relationship is numeric↔numeric (linear/non-linear), numeric↔categorical (group differences), or categorical↔categorical (association), computes an appropriate strength statistic (Pearson/Spearman/distance correlation, correlation ratio η, or Cramér's V), and plots the relationship's shape.
- **`GroupComparison`** — given two subsets of the same dataset (e.g. `churn` vs. `nchurn`), produces clean side-by-side value counts, percentages, and summary statistics for any column.

## Data Quality

A quick automated quality check was run before any analysis:

![Data quality overview](picture/Screenshot%202026-11-27%20232520.png)

- **7,043 rows**, 21 columns, only **11 missing cells** (0.01%)
- **0 duplicate rows**
- Overall data quality score: **98.6 / 100 — Excellent**

The 11 missing values turned out to be blank strings in `TotalCharges`, not true `NaN`s — all belonging to brand-new customers with `tenure = 0` who hadn't been billed yet. These rows were removed and the column was converted to numeric.

## Key Findings

### 1. No single column is a strong standalone predictor

Every column was tested individually against `Churn`. The strongest were:

| Rank | Column | Strength | Verdict |
|------|--------|----------|---------|
| 1 | `Contract` | 0.409 | moderate |
| 2 | `tenure` | 0.354 | weak |
| 3 | `OnlineSecurity` | 0.347 | weak |
| 4 | `TechSupport` | 0.342 | weak |
| 5 | `InternetService` | 0.321 | weak |

Nothing crossed into "strong" (≥0.7) on its own — a realistic and common outcome for churn data, where no single column tells the whole story.

### 2. Structural relationships hiding in the data

- `MonthlyCharges` looks weak against `Churn` directly (0.19), but is **strongly explained by `InternetService`** (0.906) — fiber optic customers simply pay far more.
- The six add-on service columns (`OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`) **overlap heavily with each other** (Cramér's V 0.71–0.77), since customers without internet automatically get "No internet service" on all six.

### 3. Combining risk factors reveals the real signal

The single most important finding: stacking simple risk factors together separates churn risk far more cleanly than any individual column.

| Risk factors present | Churn rate |
|---|---|
| 0 | 4.3% |
| 1 | 15.5% |
| 2 | 35.8% |
| 3 | 61.7% |

**A ~14x difference** between customers with none vs. all three risk factors (month-to-month contract, low tenure, no online security) — compared to a maximum standalone strength of 0.41 for any single column.

## The Retention Risk Scoring Rule

Built directly from the findings above — no machine learning model required. One point is added for each of the following:

1. Contract is Month-to-month
2. Tenure is 12 months or less
3. No Online Security add-on
4. No Tech Support add-on
5. Payment method is Electronic check

![Retention risk scoring results](picture/Screenshot%202026-11-27%20232614.png)

The resulting 0–5 score separates churn risk almost perfectly monotonically — from **3.0%** churn at score 0 to **69.8%** churn at score 5, a **23x spread** using nothing more than five yes/no conditions.

Grouped into three business-ready tiers:

| Tier | Customers | Churn Rate |
|------|-----------|------------|
| Low risk (0–1 pts) | 2,733 (38.9%) | 4.8% |
| Medium risk (2–3 pts) | 2,404 (34.2%) | 25.9% |
| **High risk (4–5 pts)** | **1,895 (26.9%)** | **58.8%** |

The High risk tier is just 27% of the customer base but churns at more than double the overall rate — a clear, prioritizable target for retention outreach.

## Recommendations

1. **Target the "High risk" tier first** — the highest-leverage group for proactive retention outreach.
2. **Incentivize longer contracts** — month-to-month is the single strongest risk factor.
3. **Focus retention efforts in the first 12 months** — churn risk is heavily front-loaded.
4. **Promote Online Security and Tech Support add-ons**, especially to new, month-to-month, fiber customers.
5. **Encourage automatic payment methods** — Electronic check customers churn more even within the same contract type.
6. **Operationalize the risk score** as a recurring report the retention team can act on directly, with no data science involvement required to maintain it.

## Limitations

- This is a **rule-based** approach, not a trained model — interpretable and immediately usable, but likely less accurate than a tuned classifier. A logistic regression or decision tree would be the natural next step to validate or improve on it.
- The five risk factors were chosen from this project's own analysis, not an exhaustive search.
- All relationships found are **correlational, not causal**.
- With n=7,032, statistical significance is easy to achieve even for small effects — this project prioritized effect size (strength) over p-values throughout.

## How to Run

1. Clone the repo and install dependencies: `pandas`, `numpy`, `matplotlib`, `scipy`, `rich`
2. Run the notebooks in order:
   - `UnderstandingCleaningData.ipynb`
   - `EDA.ipynb`
   - `RetentionRisk.ipynb`

---

*This is a personal practice project built to apply exploratory data analysis, custom tooling, and business-oriented thinking to a real-world-style dataset.*
