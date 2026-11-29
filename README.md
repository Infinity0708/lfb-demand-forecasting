# London Fire Brigade Next-Day Demand Forecasting

This repository supports the MSIN0143 group coursework. The project asks:

> Can historical incident patterns and calendar features predict whether each London Fire Brigade station-ground area will experience unusually high incident demand on the following day, supporting proactive coverage review and resource planning?

The prediction unit is one station-ground area on one calendar day. The intended output is a next-day probability and a high-demand/normal-demand classification. It is a planning aid, not an automated dispatch system.

## Data

Use the official London Fire Brigade Incident Records files from the London Datastore:

- `LFB_Incident_Data_2018_2023.xlsx` (filter to 1 January 2022 onwards)
- `LFB_Incident_Data_2024_Onwards.xlsx`
- `LFB_Incident_Metadata.xlsx` (field definitions only)

The two incident files are the modelling data. The metadata workbook is a data dictionary. Raw files are not committed to Git.

Place the files in `data/raw/` using the names above. The pipeline combines them, validates required fields, removes duplicate incident IDs, creates a complete date by station-ground panel and writes `data/processed/station_daily_panel.csv`.

Official source: <https://data.london.gov.uk/dataset/london-fire-brigade-incident-records-em8xy>

## Repository structure

```text
.
├── data/
│   ├── raw/        # official Excel files
│   └── processed/ 
├── docs/
│   ├── CONTRIBUTING.md
│   └── MEETING_LOG_TEMPLATE.md
├── notebooks/
│   └── LFB_Group_Coursework_Final.ipynb
├── scripts/
│   ├── build_panel.py
│   └── train_compare_models.py
├── src/lfb_demand/
│   ├── data.py
│   ├── evaluation.py
│   ├── features.py
│   └── modeling.py
├── outputs/         # generated metrics, predictions and fitted models (not committed)
└── tests/
```

## Setup

Python 3.11 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Build the processed daily panel:

```bash
python scripts/build_panel.py --raw-dir data/raw --output data/processed/station_daily_panel.csv
```

Run the currently available model comparison and print the results:

```bash
python scripts/train_compare_models.py
```

Run only Logistic Regression while developing or reviewing that model:

```bash
python scripts/train_compare_models.py --models logistic
```

Run only Random Forest:

```bash
python scripts/train_compare_models.py --models random_forest
```

The fitted model is written to `outputs/models/`, while comparison metrics and
row-level validation/test predictions are written to `outputs/`. These generated
files are deliberately excluded from Git because they can be reproduced from the
official raw data and versioned code.

The same run also writes `feature_effects_logistic.csv` and
`feature_effects_random_forest.csv`. These make the model comparison explainable:
the first contains signed Logistic Regression coefficients and the second contains
Random Forest feature importances.

## Modelling design

- Training period: 1 January 2022 to 31 December 2024
- Validation period: 1 January 2025 to 31 December 2025
- Final test period: 1 January 2026 to 30 September 2026
- Target: daily incidents strictly above the station ground's training-period 90th percentile
- Baselines: `DummyClassifier` and a fixed “yesterday above the area's P90” persistence rule
- Formal models: Logistic Regression and Random Forest
- Logistic Regression validation grid: `C` in `{0.1, 1.0}` with and without balanced class weights
- Random Forest validation grid: four restrained depth/leaf-size/weighting combinations with 200 trees
- Primary metric: average precision (AP)
- Supporting evidence: ROC-AUC, Brier score, precision, recall, F1, alerts per day, confusion matrices, day-level bootstrap uncertainty, permutation importance and error analysis

All lagged and rolling predictors use information available before the target day. The historical composition variables use shifted 28-day incident-type proportions. Missing incident-group labels remain in `other_incidents`, while 31 December 2023 is treated as absent source coverage rather than a London-wide zero. Model settings and the probability threshold are selected using validation data only. The final test period is evaluated once after choices are fixed.

## Final integrated results

The executed final notebook uses 636,645 cleaned incidents and a 176,868-row date-area panel. The selected Logistic Regression uses `C=1` without class weighting; the selected Random Forest is unweighted with unrestricted depth and at least 100 training rows per leaf.

| Model | Test AP | Test ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Dummy | 0.1326 | 0.5000 | 0.1326 | 1.0000 | 0.2341 |
| Persistence rule | 0.1726 | 0.5758 | 0.1994 | 0.1997 | 0.1995 |
| Logistic Regression | **0.2251** | **0.6390** | 0.1795 | **0.6454** | **0.2809** |
| Random Forest | 0.2117 | 0.6177 | **0.1873** | 0.5069 | 0.2736 |

A 500-repetition paired day bootstrap estimates the Logistic-minus-Random-Forest AP difference as 0.0135, with a 95% interval of 0.0060 to 0.0203. The simpler Logistic model is therefore preferred, but its low precision limits the recommendation to a human-reviewed watchlist.

Compared with the earlier repository run, the final pipeline retains 175 valid incidents with missing type labels and excludes the missing source date and its incomplete 28-day histories. Training rows decrease from 108,936 to 105,978. Logistic test AP changes from 0.2201 to 0.2251; Random Forest test AP changes from 0.1988 to 0.2117.

## Submission

The assessed deliverable is `notebooks/LFB_Group_Coursework_Final.ipynb`, containing code, executed outputs and Markdown explanations. It also includes appendices for references, project-management and contribution evidence, AI-use evidence, reflection and reproducibility.

