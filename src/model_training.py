"""
Task 3: Baseline Model Development
ADSP 31021 Machine Learning Operations - Assignment #4 (Model Monitoring)

Trains a Random Forest Regressor to predict TARGET_deathRate. Random Forest
was chosen because it handles nonlinear relationships and mixed-scale
features without heavy tuning, and provides feature importances useful for
interpreting the monitoring results in later tasks.
"""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

RANDOM_SEED = 42

MODEL_PARAMS = {
    "n_estimators": 200,
    "max_depth": 10,
    "min_samples_leaf": 5,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}


def train_baseline_model(X_train: pd.DataFrame, y_train: pd.Series,
                          params: dict = None) -> RandomForestRegressor:
    """Train a Random Forest Regressor on the preprocessed training data.

    Parameters
    ----------
    X_train, y_train : preprocessed (imputed + scaled) training features/target,
        as returned by preprocessing.run_preprocessing_pipeline().
    params : optional override of MODEL_PARAMS (e.g. for tuning experiments).
    """
    model_params = params or MODEL_PARAMS
    model = RandomForestRegressor(**model_params)
    model.fit(X_train, y_train)
    return model


def get_feature_importances(model: RandomForestRegressor, feature_names) -> pd.DataFrame:
    """Return feature importances sorted descending, for documentation/plots."""
    importances = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    return importances


def save_model(model: RandomForestRegressor, path: str = "baseline_model.joblib") -> None:
    """Persist the trained model so training doesn't need to be re-run
    every time the notebook or monitoring scripts are executed."""
    joblib.dump(model, path)


def load_model(path: str = "baseline_model.joblib") -> RandomForestRegressor:
    """Load a previously saved model."""
    return joblib.load(path)


if __name__ == "__main__":
    # Example usage: assumes preprocessing.py is importable from the same
    # directory or the path has been configured (see notebook for sys.path setup).
    from preprocessing import run_preprocessing_pipeline

    df = pd.read_csv("cancer_reg.csv", encoding="latin1")
    X_train_scaled, X_test_scaled, y_train, y_test, imputer, scaler = run_preprocessing_pipeline(df)

    model = train_baseline_model(X_train_scaled, y_train)
    save_model(model)

    importances = get_feature_importances(model, X_train_scaled.columns)
    print(importances.head(10))
