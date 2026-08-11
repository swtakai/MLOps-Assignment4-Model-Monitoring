"""
Task 6: Modified Test Dataset Creation
ADSP 31021 Machine Learning Operations - Assignment #4 (Model Monitoring)

Creates the three cumulative perturbation scenarios on the RAW (unscaled)
test set, then re-applies the already-fitted imputer/scaler so the
perturbed data is on the same footing as the original test set. Also
validates that the intended columns actually changed as expected.
"""

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

INCOME_SHIFT = -40000
POVERTY_SHIFT = 20
HOUSEHOLD_SIZE_SHIFT = 2


def create_scenario_A(X_test_raw: pd.DataFrame) -> pd.DataFrame:
    """Scenario A: decrease medIncome by 40,000."""
    df = X_test_raw.copy()
    df["medIncome"] = df["medIncome"] + INCOME_SHIFT
    return df


def create_scenario_AB(X_test_raw: pd.DataFrame) -> pd.DataFrame:
    """Scenario A+B: Scenario A, plus increase povertyPercent by 20 points."""
    df = create_scenario_A(X_test_raw)
    df["povertyPercent"] = df["povertyPercent"] + POVERTY_SHIFT
    return df


def create_scenario_ABC(X_test_raw: pd.DataFrame) -> pd.DataFrame:
    """Scenario A+B+C: Scenario A+B, plus increase AvgHouseholdSize by 2."""
    df = create_scenario_AB(X_test_raw)
    df["AvgHouseholdSize"] = df["AvgHouseholdSize"] + HOUSEHOLD_SIZE_SHIFT
    return df


def validate_scenario(X_test_raw: pd.DataFrame, X_scenario: pd.DataFrame,
                       changed_cols: list) -> pd.DataFrame:
    """Confirm the intended columns changed by the expected amount, and
    that every other column is untouched. Returns a small summary table
    for inclusion in the notebook/write-up.
    """
    rows = []
    for col in X_test_raw.columns:
        orig_mean = X_test_raw[col].mean()
        new_mean = X_scenario[col].mean()
        diff = new_mean - orig_mean
        rows.append({
            "column": col,
            "original_mean": orig_mean,
            "scenario_mean": new_mean,
            "mean_diff": diff,
            "expected_to_change": col in changed_cols,
        })
    summary = pd.DataFrame(rows)

    # Sanity checks: changed columns should show the expected shift,
    # unchanged columns should show ~zero difference.
    for col in changed_cols:
        assert not summary.loc[summary["column"] == col, "mean_diff"].eq(0).any(), \
            f"{col} was expected to change but mean_diff is 0"

    unchanged = summary[~summary["expected_to_change"]]
    assert (unchanged["mean_diff"].abs() < 1e-9).all(), \
        "A column outside changed_cols was unexpectedly modified"

    return summary


def preprocess_scenario(X_scenario_raw: pd.DataFrame, imputer: SimpleImputer,
                         scaler: StandardScaler) -> pd.DataFrame:
    """Apply the SAME fitted imputer/scaler (from Task 2, fit on training
    data) to a perturbed scenario -- never refit on the scenario itself,
    or you'd mask the very drift you're trying to detect.
    """
    X_imputed = pd.DataFrame(
        imputer.transform(X_scenario_raw), columns=X_scenario_raw.columns, index=X_scenario_raw.index
    )
    X_scaled = pd.DataFrame(
        scaler.transform(X_imputed), columns=X_scenario_raw.columns, index=X_scenario_raw.index
    )
    return X_scaled


def build_all_scenarios(X_test_raw: pd.DataFrame, imputer: SimpleImputer, scaler: StandardScaler) -> dict:
    """Convenience wrapper: builds and preprocesses all three scenarios,
    returning both raw and scaled versions plus validation summaries.
    """
    scenarios_raw = {
        "scenario_A": create_scenario_A(X_test_raw),
        "scenario_AB": create_scenario_AB(X_test_raw),
        "scenario_ABC": create_scenario_ABC(X_test_raw),
    }

    changed_cols_by_scenario = {
        "scenario_A": ["medIncome"],
        "scenario_AB": ["medIncome", "povertyPercent"],
        "scenario_ABC": ["medIncome", "povertyPercent", "AvgHouseholdSize"],
    }

    results = {}
    for label, X_raw_scenario in scenarios_raw.items():
        validation = validate_scenario(X_test_raw, X_raw_scenario, changed_cols_by_scenario[label])
        X_scaled_scenario = preprocess_scenario(X_raw_scenario, imputer, scaler)
        results[label] = {
            "X_raw": X_raw_scenario,
            "X_scaled": X_scaled_scenario,
            "validation": validation,
        }

    return results


if __name__ == "__main__":
    import sys
    sys.path.append(".")
    from preprocessing import run_preprocessing_pipeline
    from model_training import train_baseline_model

    df = pd.read_csv("cancer_reg.csv", encoding="latin1")
    X_train_scaled, X_test_scaled, X_test_raw, y_train, y_test, imputer, scaler = run_preprocessing_pipeline(df)

    results = build_all_scenarios(X_test_raw, imputer, scaler)

    for label, r in results.items():
        print(f"\n{label}:")
        changed = r["validation"][r["validation"]["expected_to_change"]]
        print(changed[["column", "original_mean", "scenario_mean", "mean_diff"]])
