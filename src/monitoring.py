"""
Task 5: Evidently AI Monitoring Setup
ADSP 31021 Machine Learning Operations - Assignment #4 (Model Monitoring)

Sets up Evidently AI (v0.7.x API) monitoring: a shared DataDefinition, a
reference dataset built from training data, and reusable functions to
build "current" datasets and run Data Drift + Regression Performance
reports. These functions are reused in Tasks 6-8 for the perturbed
monitoring scenarios.
"""

import pandas as pd
from evidently import Report, Dataset, DataDefinition, Regression
from evidently.presets import DataDriftPreset, RegressionPreset


def build_data_definition(feature_cols: list) -> DataDefinition:
    """Define column roles/types once, reused for every dataset (reference
    and every current/perturbed scenario) so they're all directly comparable.
    """
    return DataDefinition(
        numerical_columns=feature_cols,
        regression=[Regression(target="target", prediction="prediction")],
    )


def build_labeled_dataset(X: pd.DataFrame, y_true: pd.Series, model,
                           data_definition: DataDefinition) -> Dataset:
    """Attach target + model predictions to a feature set and wrap it as an
    Evidently Dataset. Used for the reference set, the original test set,
    and every perturbed scenario.
    """
    df = X.copy()
    df["target"] = y_true.values
    df["prediction"] = model.predict(X)
    return Dataset.from_pandas(df, data_definition=data_definition)


def build_reference_dataset(X_train: pd.DataFrame, y_train: pd.Series, model,
                             data_definition: DataDefinition) -> Dataset:
    """Reference dataset = training data, used as the monitoring baseline
    that all current datasets (original test set + scenarios) are compared
    against for both data drift and regression performance checks.
    """
    return build_labeled_dataset(X_train, y_train, model, data_definition)


def run_monitoring_report(current_dataset: Dataset, reference_dataset: Dataset,
                           label: str, output_dir: str = ".") -> object:
    """Run Data Drift + Regression Performance checks for one dataset
    against the reference, and save the result as an HTML report.

    - DataDriftPreset: detects distribution shift in each numerical feature
      (relevant here since Scenarios A/B/C are deliberate feature shifts).
    - RegressionPreset: reports RMSE/MAE/etc. and compares current vs
      reference performance, plus auto-generated pass/fail tests.
    """
    report = Report([
        DataDriftPreset(),
        RegressionPreset(),
    ], include_tests=True)

    result = report.run(current_dataset, reference_dataset)
    result.save_html(f"{output_dir}/monitoring_report_{label}.html")
    return result


if __name__ == "__main__":
    import sys
    sys.path.append(".")
    from preprocessing import run_preprocessing_pipeline
    from model_training import train_baseline_model

    df = pd.read_csv("cancer_reg.csv", encoding="latin1")
    X_train_scaled, X_test_scaled, y_train, y_test, imputer, scaler = run_preprocessing_pipeline(df)

    model = train_baseline_model(X_train_scaled, y_train)

    data_def = build_data_definition(list(X_train_scaled.columns))
    reference_dataset = build_reference_dataset(X_train_scaled, y_train, model, data_def)
    current_original = build_labeled_dataset(X_test_scaled, y_test, model, data_def)

    result = run_monitoring_report(current_original, reference_dataset, label="original")
    print("Saved monitoring_report_original.html")
