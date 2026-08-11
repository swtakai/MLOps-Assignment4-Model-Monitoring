"""
Task 4: Baseline Model Evaluation
ADSP 31021 Machine Learning Operations - Assignment #4 (Model Monitoring)

Evaluates the trained model on the original test dataset: RMSE, MAE, R^2,
plus predicted-vs-actual and residual plots. These same functions are
reused in Task 7 to score the perturbed monitoring scenarios.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def compute_regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    """Return RMSE, MAE, and R^2 for a set of predictions.

    Reused for the original test set (Task 4) and every perturbed
    monitoring scenario (Task 7), so metrics stay directly comparable.
    """
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {"RMSE": rmse, "MAE": mae, "R2": r2}


def plot_predicted_vs_actual(y_true: pd.Series, y_pred: np.ndarray,
                              title: str = "Predicted vs Actual", save_path: str = None):
    """Scatter plot of predicted vs actual values with a 45-degree reference line."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, alpha=0.4, edgecolor="k", linewidth=0.3)

    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Perfect prediction")

    ax.set_xlabel("Actual TARGET_deathRate")
    ax.set_ylabel("Predicted TARGET_deathRate")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_residuals(y_true: pd.Series, y_pred: np.ndarray,
                    title: str = "Residual Plot", save_path: str = None):
    """Residuals (actual - predicted) vs predicted values, to check for
    heteroscedasticity or systematic bias."""
    residuals = y_true - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(y_pred, residuals, alpha=0.4, edgecolor="k", linewidth=0.3)
    axes[0].axhline(0, color="r", linestyle="--", linewidth=1.5)
    axes[0].set_xlabel("Predicted TARGET_deathRate")
    axes[0].set_ylabel("Residual (Actual - Predicted)")
    axes[0].set_title("Residuals vs Predicted")

    axes[1].hist(residuals, bins=30, edgecolor="k", alpha=0.7)
    axes[1].set_xlabel("Residual")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Residual Distribution")

    fig.suptitle(title)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def evaluate_model(model, X: pd.DataFrame, y_true: pd.Series,
                    label: str = "original", plot: bool = True) -> dict:
    """End-to-end evaluation: predict, compute metrics, optionally plot.

    Reused across Task 4 (original test set) and Task 7 (each scenario) by
    passing a different `label` and perturbed X each time.
    """
    y_pred = model.predict(X)
    metrics = compute_regression_metrics(y_true, y_pred)
    metrics["label"] = label

    if plot:
        plot_predicted_vs_actual(y_true, y_pred, title=f"Predicted vs Actual ({label})",
                                  save_path=f"predicted_vs_actual_{label}.png")
        plot_residuals(y_true, y_pred, title=f"Residuals ({label})",
                       save_path=f"residuals_{label}.png")

    return metrics


if __name__ == "__main__":
    import sys
    sys.path.append(".")
    from preprocessing import run_preprocessing_pipeline
    from model_training import train_baseline_model

    df = pd.read_csv("cancer_reg.csv", encoding="latin1")
    X_train_scaled, X_test_scaled, y_train, y_test, imputer, scaler = run_preprocessing_pipeline(df)

    model = train_baseline_model(X_train_scaled, y_train)
    metrics = evaluate_model(model, X_test_scaled, y_test, label="original")
    print(metrics)
