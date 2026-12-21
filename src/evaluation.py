"""Evaluation metrics and model comparison utilities for time series forecasting."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask])))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not mask.any():
        return float("nan")
    return float(np.sqrt(np.mean((y_true[mask] - y_pred[mask]) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, min_actual: float = 1e-9) -> float:
    """Mean Absolute Percentage Error (%), excluding zero/near-zero actuals."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred) & (np.abs(y_true) > min_actual)
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def smape(y_true: np.ndarray, y_pred: np.ndarray, min_denom: float = 1e-9) -> float:
    """Symmetric Mean Absolute Percentage Error (%)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    mask = np.isfinite(y_true) & np.isfinite(y_pred) & (denom > min_denom)
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask]) / denom[mask]) * 100.0)


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Absolute Percentage Error (%): sum(|e|) / sum(|y|)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    denom = np.sum(np.abs(y_true[mask]))
    if not mask.any() or denom == 0:
        return float("nan")
    return float(np.sum(np.abs(y_true[mask] - y_pred[mask])) / denom * 100.0)


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    min_actual_mape: float = 1.0,
) -> Dict[str, Optional[float]]:
    """Compute MAE, RMSE, MAPE, sMAPE, WAPE, bias, and valid evaluation count."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    n_valid = int(mask.sum())
    n_zero_or_small = int((mask & (np.abs(y_true) <= min_actual_mape)).sum())
    return {
        "n_eval": n_valid,
        "n_excluded_small_mape": n_zero_or_small,
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAPE": mape(y_true, y_pred, min_actual=min_actual_mape),
        "sMAPE": smape(y_true, y_pred),
        "WAPE": wape(y_true, y_pred),
        "Bias": float(np.mean(y_pred[mask] - y_true[mask])) if n_valid > 0 else float("nan"),
    }


def build_comparison_table(results_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate fold-level predictions into a clean model comparison table."""
    rows = []
    for model_name, grp in results_df.groupby("Model", sort=False):
        eval_grp = grp[grp["Actual"].notna()]
        m = compute_all_metrics(eval_grp["Actual"].values, eval_grp["Predicted"].values)
        rows.append(
            {
                "Model": model_name,
                "N_Folds": int(eval_grp["Fold"].nunique()),
                "N_Days_Scored": m["n_eval"],
                "MAE": round(m["MAE"], 2),
                "RMSE": round(m["RMSE"], 2),
                "MAPE": round(m["MAPE"], 2),
                "sMAPE": round(m["sMAPE"], 2),
                "WAPE": round(m["WAPE"], 2),
                "Bias": round(m["Bias"], 2),
            }
        )
    comp = pd.DataFrame(rows).sort_values(["RMSE", "MAE"]).reset_index(drop=True)
    return comp
