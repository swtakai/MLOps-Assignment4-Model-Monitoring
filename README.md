# ADSP 31021 Assignment #4 — Model Monitoring

Regression model predicting `TARGET_deathRate` on the cancer_reg dataset,
with Evidently AI monitoring across three cumulative input-perturbation
scenarios.

## Project structure

```
Assignment4/
├── notebooks/
│   └── assignment4_model_monitoring.ipynb   # Complete workflow, Tasks 1-9
├── src/
│   ├── preprocessing.py        # Task 2: cleaning, split, imputation, scaling
│   ├── model_training.py       # Task 3: baseline Random Forest model
│   ├── evaluation.py           # Task 4: metrics + predicted-vs-actual/residual plots
│   ├── monitoring.py           # Task 5: Evidently reference dataset + report runner
│   ├── scenarios.py            # Task 6: perturbation scenarios A / A+B / A+B+C
│   ├── scenario_scoring.py     # Task 7: scenario metric comparison
│   └── monitoring_analysis.py  # Task 8: Evidently monitoring across scenarios
├── data/
│   └── cancer_reg.csv
├── monitoring_report_original.html
├── monitoring_report_scenario_A.html
├── monitoring_report_scenario_AB.html
├── monitoring_report_scenario_ABC.html
├── baseline_model.joblib
├── requirements.txt
└── README.md
```

## Setup

1. Create and activate a virtual environment (Python 3.14):
   ```
   python -m venv venv
   venv\Scripts\activate        # Windows
   source venv/bin/activate     # macOS/Linux
   ```
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

**Note on package versions:** this project uses `evidently==0.7.21` rather
than an older pinned version, because `evidently==0.4.33` requires
`numpy<2.0`, which has no Python 3.14 wheels. The monitoring code in
`src/monitoring.py` and `src/monitoring_analysis.py` targets Evidently's
current `Report` / `Dataset` / `DataDefinition` API accordingly.

## Running the workflow

Open `notebooks/assignment4_model_monitoring.ipynb` and run all cells
top to bottom (Kernel → Restart & Run All). Each task's markdown cells
document methodology and findings; each task's code cell imports from
the corresponding `src/` module.

Running the full notebook will regenerate:
- `baseline_model.joblib` — the trained model
- `predicted_vs_actual_original.png`, `residuals_original.png` — Task 4 plots
- `monitoring_report_original.html` and three scenario HTML reports — Task 5/8

## Key results

- Baseline model (Random Forest): RMSE 19.64, MAE 14.40, R² 0.529 on the
  original test set.
- All three perturbation scenarios degraded model performance; Scenario
  A+B (income + poverty) caused the largest accuracy drop.
- Evidently correctly detected drift in exactly the perturbed columns in
  each scenario, with no false positives on unperturbed columns.

Full discussion of results, monitoring findings, and operational lessons
is in Tasks 7-9 of the notebook.
