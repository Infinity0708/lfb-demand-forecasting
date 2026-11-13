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
│   └── LFB_next_day_demand.ipynb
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
- Final test period: 1 January 2026 to the latest available date
- Target: daily incidents strictly above the station ground's training-period 90th percentile
- Baseline: `DummyClassifier`
- Formal models: Logistic Regression and Random Forest
- Logistic Regression validation grid: `C` in `{0.1, 1.0}` with and without balanced class weights
- Random Forest validation grid: three deliberately small depth/leaf-size combinations with 200 trees
- Primary metric: average precision (PR AUC)
- Supporting evidence: ROC AUC, precision, recall, F1, confusion matrices, feature importance and error analysis

All lagged and rolling predictors use information available before the target day. Model settings and the probability threshold are selected using validation data only. The final test period is evaluated once after choices are fixed.

## Submission

The assessed deliverable is one `.ipynb` file containing code, outputs and Markdown explanations. The final notebook also needs appendices for references, project-management and contribution evidence, AI-use evidence, and individual reflections of no more than 200 words each.

