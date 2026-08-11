"""
Task 7: Scenario-Based Model Scoring and Accuracy Verification
ADSP 31021 Machine Learning Operations - Assignment #4 (Model Monitoring)

Scores the trained model on the original test set and all three perturbed
scenarios (built in Task 6), then compares the resulting metrics side by
side. Ground truth (y_test) is unchanged across scenarios -- only the
input features are perturbed -- so any metric change reflects the model's
sensitivity to those specific feature shifts.
"""

import pandas as pd
from evaluation import evaluate_model


def score_all_scenarios(model, X_test_scaled: pd.DataFrame, y_test: pd.Series,
                         scenario_results: dict, plot: bool = False) -> pd.DataFrame:
    """Score the model on the original test set plus every scenario in
    scenario_results (as returned by scenarios.build_all_scenarios), and
    return a single comparison table.

    Parameters
    ----------
    plot : if True, also generates predicted-vs-actual and residual plots
        for every scenario (six extra plots on top of Task 4's originals).
        Defaults to False since Task 8's Evidently reports already provide
        visual output per scenario.
    """
    rows = []

    original_metrics = evaluate_model(model, X_test_scaled, y_test, label="original", plot=plot)
    rows.append(original_metrics)

    for label, r in scenario_results.items():
        metrics = evaluate_model(model, r["X_scaled"], y_test, label=label, plot=plot)
        rows.append(metrics)

    comparison = pd.DataFrame(rows)[["label", "RMSE", "MAE", "R2"]]
    return comparison


def add_deltas(comparison: pd.DataFrame, baseline_label: str = "original") -> pd.DataFrame:
    """Add columns showing each scenario's metric change relative to the
    original test set, to make degradation easy to read at a glance.
    """
    baseline = comparison.loc[comparison["label"] == baseline_label].iloc[0]

    result = comparison.copy()
    result["RMSE_delta"] = result["RMSE"] - baseline["RMSE"]
    result["MAE_delta"] = result["MAE"] - baseline["MAE"]
    result["R2_delta"] = result["R2"] - baseline["R2"]
    return result


if __name__ == "__main__":
    import sys
    sys.path.append(".")
    from preprocessing import run_preprocessing_pipeline
    from model_training import train_baseline_model
    from scenarios import build_all_scenarios

    df = pd.read_csv("cancer_reg.csv", encoding="latin1")
    X_train_scaled, X_test_scaled, X_test_raw, y_train, y_test, imputer, scaler = run_preprocessing_pipeline(df)

    model = train_baseline_model(X_train_scaled, y_train)
    scenario_results = build_all_scenarios(X_test_raw, imputer, scaler)

    comparison = score_all_scenarios(model, X_test_scaled, y_test, scenario_results)
    comparison = add_deltas(comparison)
    print(comparison)
