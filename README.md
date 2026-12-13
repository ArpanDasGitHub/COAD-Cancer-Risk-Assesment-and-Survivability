# COAD Cancer Risk Assesment and Patient Survivability

> Final year project. An end-to-end, explainable survival analysis pipeline built on TCGA / GDC clinical data. It turns raw, multi-row patient records into one clean row per patient, then compares classical statistical models (Kaplan-Meier, Cox Proportional Hazards) against a machine-learning model (Random Survival Forest), and explains the predictions with SHAP.

---

## Overview

Survival analysis predicts *how long until an event occurs* (here, patient death) while correctly handling **censored** patients, those still alive or lost to follow-up when data collection ended.

This project:
- Cleans and restructures a raw GDC clinical export (1,801 rows, 210 columns, 461 unique patients) into a model-ready dataset.
- Builds a **linear / statistical path** (Kaplan-Meier, Cox PH) and a **non-linear ML path** (Random Survival Forest).
- Selects features with permutation importance and tunes hyperparameters with cross-validated grid search.
- Quantifies uncertainty with a bootstrap confidence interval on the C-index.
- Explains model predictions with **SHAP**, since Random Survival Forests do not give hazard ratios directly.

## Key Results

All metrics are on a held-out test set (86 patients, 20 events).

| Model | C-index | Mean time-dependent AUC |
|---|---|---|
| Cox PH (5 selected predictors) | 0.723 | 0.738 |
| Random Survival Forest (baseline, all 103 features) | 0.792 | n/a |
| **Random Survival Forest (tuned, selected features)** | **0.810** (95% bootstrap CI 0.710 - 0.892) | **0.834** |

- Baseline RSF integrated Brier score (IBS): 0.175.
- Most influential features (permutation importance): AJCC pathologic **stage**, **N**, **T** and **M** categories, **age at index**, residual disease status, and primary tumour site.
- Best RSF hyperparameters: `n_estimators=200`, `max_features=2`, `min_samples_leaf=5`, `min_samples_split=2`.

> The test set is small (20 events), so the confidence interval is wide. Treat the results as a proof of concept rather than clinical-grade evidence.

## Dataset

- **Source:** NCI Genomic Data Commons (GDC) / TCGA clinical data, file `clinical.csv`.
- **Raw size:** 1,801 rows x 210 columns, with 140 columns of float type and 70 of object type. After dropping fully empty columns, 70 columns remain.
- **Patients:** 461 unique patients (`cases.case_id`), mostly colon cancer. A patient can span several rows because of repeated diagnoses and treatments.
- **After preprocessing:** 444 patients, 103 model features.
- **Target:**
  - `event`: `True` if the patient died, `False` if censored.
  - `Duration`: days to death if the patient died, otherwise days to last follow-up.

> **Data note:** `clinical.csv` is not included in this repository. Download it from the [GDC Data Portal](https://portal.gdc.cancer.gov/) and place it in the project root. Check the GDC data-use terms before redistributing any data.

## Tech Stack

| Category | Tools |
|---|---|
| Language | **Python 3.11** |
| Environment | Jupyter Notebook |
| Data handling | pandas, NumPy |
| Survival analysis | lifelines, scikit-survival |
| Machine learning | scikit-learn |
| Explainability | SHAP |
| Visualisation | Matplotlib, Seaborn |

## Libraries and Imports

```python
# Core data and plotting
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Classical survival analysis (lifelines)
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test

# Survival machine learning (scikit-survival)
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv
from sksurv.metrics import (
    concordance_index_censored,
    integrated_brier_score,
    cumulative_dynamic_auc,
    brier_score,
)
from sksurv.nonparametric import kaplan_meier_estimator

# Model selection and evaluation (scikit-learn)
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.inspection import permutation_importance

# Explainability
import shap
```

| Library | Used for |
|---|---|
| `pandas`, `numpy` | Loading, cleaning, reshaping and aggregating the clinical data |
| `matplotlib`, `seaborn` | EDA plots, Kaplan-Meier and Cox plots, importance charts, bootstrap histogram |
| `lifelines` | Kaplan-Meier estimator, log-rank tests, Cox Proportional Hazards model |
| `scikit-survival` | Random Survival Forest, structured survival targets, C-index, Brier score, time-dependent AUC |
| `scikit-learn` | Stratified train/test split, grid search with cross-validation, permutation importance |
| `shap` | Feature-level explanations for the Random Survival Forest |

## Pipeline

```
Raw GDC clinical.csv
        |
        v
1. Load and clean ----> replace "'--" with NaN, drop fully empty columns
        |
        v
2. Patient-level restructuring
        |-- Bucket A: columns constant per patient   --> df_constant
        |-- Bucket B: columns that vary per patient
        |       |-- diagnosis columns  --> keep the primary diagnosis       --> df_diagnosis
        |       '-- treatment columns  --> summarised into flags, timing,
        |                                  agent counts, intent and outcome --> df_treatment
        v
3. Merge df_constant + df_diagnosis + df_treatment --> one row per patient (458 patients)
        |
        v
4. Build the survival target (event, Duration)
        |
        v
5. Feature engineering
        |-- Ordinal encoding (AJCC stage, T, N, M, residual disease)
        |-- Binary encoding
        |-- One-hot encoding (nominal variables)
        |-- Missing-value flags
        '-- Removal of "Unknown / Not Reported / MX / RX" pseudo-categories
        |
        v
6. Train/test split (80/20, stratified on event, random_state=42)
        |
        v
7. Leakage and quality checks (training data only)
        |-- Complete-separation scan (drops consent_type, lost_to_followup)
        |-- Median imputation of treatment dates (fit on train only)
        |-- Zero-variance filter
        '-- High-correlation filter (|r| >= 0.98)
        |
        v
8. Fix zero durations (events: set to 0.5 days; censored: dropped) --> 444 patients
        |
        v
        |---------------------------|
        v                           v
9a. Statistical path          9b. Machine-learning path
    Kaplan-Meier                  Random Survival Forest (baseline)
    Univariate Cox screening      Permutation-importance feature selection
    Multivariate Cox PH           GridSearchCV hyperparameter tuning (5-fold)
        |                           |
        '------------ 10. Evaluation and comparison ------------'
                   C-index, IBS, Brier score, time-dependent AUC,
                   bootstrap confidence interval
                                |
                                v
                  11. Explainability with SHAP
```

### Pipeline details

1. **Data loading and cleaning:** the placeholder `'--` becomes `NaN`, and the 140 fully empty columns are dropped, leaving 70.
2. **Patient-level restructuring:** the 461 patients span 1,801 rows. Columns are split into those constant per patient and those that vary. For diagnoses, the row flagged `diagnosis_is_primary_disease == TRUE` is kept, with a fallback for the one patient who has no flag. Treatments cannot be reduced to a single row because a patient can have chemotherapy, radiation and surgery together. They are instead summarised per treatment type into: a received flag, start day (minimum), end day (maximum), number of therapeutic agents, and the most common intent, initial disease status and outcome.
3. **Target construction:** patients with neither a death day nor a last-follow-up day (3 patients) are excluded.
4. **Encoding:** ordinal encoding for ordered variables such as AJCC stage, binary encoding for two-category variables, and one-hot encoding for nominal variables. Identifier-like columns with many unique values, such as tumour-of-origin IDs, are dropped.
5. **Leakage control:** features that are definitionally tied to the outcome (`consent_type`, `lost_to_followup`) are removed. Imputation, redundancy and variance screens use training data only.
6. **Data-quality fixes:** treatment dates recorded after the death or censoring day are set to `NaN` and flagged. Zero-duration records are handled explicitly.

## Models

### 1. Kaplan-Meier estimator (non-parametric baseline)
- Library: `lifelines.KaplanMeierFitter`, `sksurv.nonparametric.kaplan_meier_estimator`
- Gives overall and group-wise survival curves, compared with log-rank tests. It is also used as a Brier-score baseline.

### 2. Cox Proportional Hazards (semi-parametric, interpretable)
- Library: `lifelines.CoxPHFitter`
- Features are chosen by univariate Cox screening, with treatment-derived columns excluded to avoid **immortal-time bias**.
- Final predictors: AJCC pathologic stage, residual disease, age at index, ascending colon origin, and a residual-disease missing flag (16.4 events per variable).
- Output: hazard ratios with 95% confidence intervals.

### 3. Random Survival Forest (non-linear ML)
- Library: `sksurv.ensemble.RandomSurvivalForest`
- **Baseline:** `n_estimators=200, min_samples_leaf=15, max_features="sqrt", random_state=42`, trained on all 103 features.
- **Feature selection:** permutation importance (15 repeats, scored by C-index drop on the test set). Features above the mean importance are kept.

### 4. SHAP (explainability)
- `shap.Explainer` with a permutation-based explainer on the tuned RSF, producing bar and beeswarm plots.
- It is used because an RSF has no per-feature hazard ratio, unlike Cox.

## Evaluation Metrics

| Metric | What it tells you |
|---|---|
| **Concordance index (C-index)** | How often the model ranks patients' risk in the correct order. 0.5 is random and 1.0 is perfect. |
| **Integrated Brier Score (IBS)** | Calibration and accuracy of predicted survival curves over time. Lower is better. |
| **Time-dependent AUC** | Discrimination at specific time points (`cumulative_dynamic_auc`). |
| **Brier score vs. Kaplan-Meier** | Checks whether the model beats a "no features" baseline. |
| **Bootstrap 95% CI** | Uncertainty of the test C-index (1,000 resamples). |

## Repository Structure

```
.
├── refined.ipynb      # Full pipeline: EDA, preprocessing, modelling, evaluation, SHAP
├── clinical.csv       # GDC clinical data (NOT committed; download separately)
├── figures/           # Auto-saved plots (200 dpi PNGs)
├── requirements.txt   # Python dependencies
├── .gitignore
└── README.md
```

## Getting Started

### Prerequisites
- Python 3.11 (other recent versions will likely work)
- Jupyter Notebook or JupyterLab

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

# 2. (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

Suggested `requirements.txt`:

```
numpy
pandas
matplotlib
seaborn
scikit-learn
scikit-survival
lifelines
shap
jupyter
ipywidgets
```

> `scikit-survival` depends on specific scikit-learn versions. If installation fails, install it first and let it pull a compatible scikit-learn.

### Running
1. Download the clinical file from the GDC portal and save it as `clinical.csv` in the project root.
2. Launch Jupyter and open the notebook:
   ```bash
   jupyter notebook refined.ipynb
   ```
3. Run all cells top to bottom. Figures are saved to `figures/`.

> The SHAP step is slow (roughly 4 minutes in the original run).

## Reproducibility
- `random_state=42` is used for the train/test split, the Random Survival Forest, permutation importance, the bootstrap and SHAP sampling.
- The split is stratified on `event`, so train and test have similar death rates (about 22%).
- Preprocessing steps that learn from data (imputation, redundancy and variance screens) are fit on the training set only to avoid leakage.

## Limitations
- **Small sample:** 444 patients and only about 102 events, with 20 events in the test set, giving a wide confidence interval.
- **Single split:** results come from one held-out split and have not been validated on an external cohort.
- **Cox assumptions:** the proportional-hazards assumption should be checked before relying on the hazard ratios.
- **Missing data:** many treatment fields are sparse, and median imputation is a simplification.
- **Not for clinical use:** this is an academic project and must not be used to guide medical decisions.

## Future Work
- Repeated or nested cross-validation for more stable performance estimates.
- Add genomic or imaging features, and external validation on other cohorts.
- Compare with gradient-boosted survival models and deep survival models (e.g. DeepSurv).
- Formal proportional-hazards diagnostics and time-varying covariates.
- Deploy as a small interactive risk-prediction demo.

## Acknowledgements
- [NCI Genomic Data Commons](https://portal.gdc.cancer.gov/) and [The Cancer Genome Atlas](https://www.cancer.gov/tcga) for the data.
- The authors of [lifelines](https://lifelines.readthedocs.io/), [scikit-survival](https://scikit-survival.readthedocs.io/) and [SHAP](https://shap.readthedocs.io/).
- Project guide and department (add names here).

## Author
**Your Name**, your department, your college. Add your contact or LinkedIn link here.

## License
Add a license of your choice, for example MIT, or state "For academic use only".