"""
Task 2: Preprocessing and Train/Test Split
ADSP 31021 Machine Learning Operations - Assignment #4 (Model Monitoring)

Modularized preprocessing functions for the cancer_reg dataset. These are
reused in later tasks (6-8) to apply identical cleaning/imputation/scaling
to the perturbed monitoring scenarios (Scenario A, A+B, A+B+C).
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

RANDOM_SEED = 42
TEST_SIZE = 0.2
TARGET = "TARGET_deathRate"
EXCLUDE_COLS = ["avgDeathsPerYear", "Geography", "binnedInc", "PctSomeCol18_24"]


def clean_invalid_values(df: pd.DataFrame) -> pd.DataFrame:
    """Replace physically implausible values with the column median.

    - MedianAge > 100 is implausible (likely age recorded in months).
    - AvgHouseholdSize < 1 is implausible (near-zero household size).
    """
    df = df.copy()
    df.loc[df["MedianAge"] > 100, "MedianAge"] = df["MedianAge"].median()
    df.loc[df["AvgHouseholdSize"] < 1, "AvgHouseholdSize"] = df["AvgHouseholdSize"].median()
    return df


def drop_excluded_columns(df: pd.DataFrame, exclude_cols: list = EXCLUDE_COLS) -> pd.DataFrame:
    """Drop leakage, identifier, redundant, and excessively-missing columns.

    - avgDeathsPerYear: deterministic leakage of the target.
    - Geography: high-cardinality identifier, not predictive.
    - binnedInc: redundant with medIncome.
    - PctSomeCol18_24: ~75% missing, too sparse to impute reliably.
    """
    return df.drop(columns=[c for c in exclude_cols if c in df.columns])


def split_features_target(df: pd.DataFrame, target: str = TARGET):
    """Separate features (X) from target (y)."""
    X = df.drop(columns=[target])
    y = df[target]
    return X, y


def make_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
):
    """Fixed-seed train/test split (80/20 by default, seed=42)."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def fit_preprocessors(X_train: pd.DataFrame):
    """Fit imputer + scaler on training data only. Returns fitted objects.

    Fitting exclusively on X_train (never X_test or any perturbed scenario)
    avoids data leakage and ensures monitoring scenarios are transformed
    with the same statistics the model was trained on.
    """
    imputer = SimpleImputer(strategy="median")
    imputer.fit(X_train)

    X_train_imputed = pd.DataFrame(
        imputer.transform(X_train), columns=X_train.columns, index=X_train.index
    )

    scaler = StandardScaler()
    scaler.fit(X_train_imputed)

    return imputer, scaler


def apply_preprocessors(
    X: pd.DataFrame, imputer: SimpleImputer, scaler: StandardScaler
) -> pd.DataFrame:
    """Apply already-fitted imputer + scaler to any dataset.

    Use this for X_train, X_test, or any perturbed monitoring scenario
    (Scenario A, A+B, A+B+C) -- always with the same fitted imputer/scaler
    from fit_preprocessors(X_train).
    """
    X_imputed = pd.DataFrame(imputer.transform(X), columns=X.columns, index=X.index)
    X_scaled = pd.DataFrame(scaler.transform(X_imputed), columns=X.columns, index=X.index)
    return X_scaled


def run_preprocessing_pipeline(df: pd.DataFrame):
    """End-to-end Task 2 pipeline: clean -> drop -> split -> fit -> transform.

    Returns
    -------
    X_train_scaled, X_test_scaled, X_test_raw, y_train, y_test, imputer, scaler
        The fitted imputer and scaler are returned so they can be reused
        on perturbed scenarios in later tasks via apply_preprocessors().
        X_test_raw is the cleaned but UNSCALED test set -- Task 6 scenario
        perturbations (e.g. "decrease medIncome by 40000") are defined in
        real units, so they must be applied before scaling, not after.
    """
    df_model = clean_invalid_values(df)
    df_model = drop_excluded_columns(df_model)

    X, y = split_features_target(df_model)
    X_train, X_test, y_train, y_test = make_train_test_split(X, y)

    imputer, scaler = fit_preprocessors(X_train)
    X_train_scaled = apply_preprocessors(X_train, imputer, scaler)
    X_test_scaled = apply_preprocessors(X_test, imputer, scaler)

    return X_train_scaled, X_test_scaled, X_test, y_train, y_test, imputer, scaler


if __name__ == "__main__":
    # Example usage
    df = pd.read_csv("cancer_reg.csv", encoding="latin1")
    X_train_scaled, X_test_scaled, X_test_raw, y_train, y_test, imputer, scaler = run_preprocessing_pipeline(df)

    print(f"Train shape: {X_train_scaled.shape}")
    print(f"Test shape: {X_test_scaled.shape}")
