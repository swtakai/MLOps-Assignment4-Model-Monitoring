"""
Task 8: Monitoring Analysis for Input and Output Changes
ADSP 31021 Machine Learning Operations - Assignment #4 (Model Monitoring)

Runs the same Evidently monitoring setup from Task 5 (DataDriftPreset +
RegressionPreset) against each perturbed scenario from Task 6, using
predictions already computed. Produces one HTML report per scenario plus
a compact drift summary table for inclusion in the notebook write-up.
"""

import pandas as pd
from monitoring import build_labeled_dataset, run_monitoring_report


def run_scenario_monitoring(model, scenario_results: dict, y_test: pd.Series,
                             reference_dataset, data_definition, output_dir: str = ".") -> dict:
    """Run Data Drift + Regression Performance monitoring for every
    scenario in scenario_results (as returned by scenarios.build_all_scenarios)
    against the shared reference dataset from Task 5.

    Returns a dict of {scenario_label: evidently result object}, so the
    reports can also be displayed inline in the notebook if desired.
    """
    results = {}
    for label, r in scenario_results.items():
        current_dataset = build_labeled_dataset(r["X_scaled"], y_test, model, data_definition)
        result = run_monitoring_report(current_dataset, reference_dataset, label=label, output_dir=output_dir)
        results[label] = result
    return results


def build_drift_summary(scenario_labels: list, drift_detected_by_scenario: dict) -> pd.DataFrame:
    """Build a compact summary table of which perturbed columns were
    detected as drifted in each scenario's HTML report.

    Parameters
    ----------
    drift_detected_by_scenario : dict mapping scenario label -> dict of
        {column_name: bool}, read manually from each HTML report (Evidently's
        0.7.x Python API does not expose a simple drift-detected accessor,
        so this is filled in after inspecting each saved report).

    Example
    -------
    drift_detected_by_scenario = {
        "scenario_A": {"medIncome": True, "povertyPercent": False, "AvgHouseholdSize": False},
        "scenario_AB": {"medIncome": True, "povertyPercent": True, "AvgHouseholdSize": False},
        "scenario_ABC": {"medIncome": True, "povertyPercent": True, "AvgHouseholdSize": True},
    }
    """
    rows = []
    for label in scenario_labels:
        for col, detected in drift_detected_by_scenario[label].items():
            rows.append({"scenario": label, "column": col, "drift_detected": detected})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import sys
    sys.path.append(".")
    from preprocessing import run_preprocessing_pipeline
    from model_training import train_baseline_model
    from scenarios import build_all_scenarios
    from monitoring import build_data_definition, build_reference_dataset

    df = pd.read_csv("cancer_reg.csv", encoding="latin1")
    X_train_scaled, X_test_scaled, X_test_raw, y_train, y_test, imputer, scaler = run_preprocessing_pipeline(df)

    model = train_baseline_model(X_train_scaled, y_train)
    scenario_results = build_all_scenarios(X_test_raw, imputer, scaler)

    feature_cols = list(X_train_scaled.columns)
    data_def = build_data_definition(feature_cols)
    reference_dataset = build_reference_dataset(X_train_scaled, y_train, model, data_def)

    results = run_scenario_monitoring(model, scenario_results, y_test, reference_dataset, data_def)
    print(f"Saved reports: {list(results.keys())}")
