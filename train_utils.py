"""
训练工具：交叉验证、评估指标、模型保存/对比。
"""

import os
import pickle
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from configs.base_config import MODELS_DIR

CV_SPLITS = 5


def cross_validate(model, X: np.ndarray, y: np.ndarray, name: str = "") -> list[float]:
    """TimeSeriesSplit 交叉验证，返回每折 MAE（分钟）。"""
    tscv = TimeSeriesSplit(n_splits=CV_SPLITS)
    scores = []
    for fold, (tr_idx, va_idx) in enumerate(tscv.split(X)):
        clone = pickle.loads(pickle.dumps(model))
        clone.fit(X[tr_idx], y[tr_idx])
        pred = clone.predict(X[va_idx])
        mae = mean_absolute_error(y[va_idx], pred) / 60
        scores.append(mae)
        print(f"  {name} Fold {fold + 1}: MAE = {mae:.2f} min")
    print(f"  {name} CV MAE: {np.mean(scores):.2f} ± {np.std(scores):.2f} min")
    return scores


def evaluate(model, X: np.ndarray, y: np.ndarray) -> dict:
    """计算 MAE / RMSE / R²。"""
    pred = model.predict(X)
    mae = mean_absolute_error(y, pred)
    return {
        "MAE_min": mae / 60, "MAE_sec": mae,
        "RMSE_min": np.sqrt(mean_squared_error(y, pred)) / 60,
        "RMSE_sec": np.sqrt(mean_squared_error(y, pred)),
        "R2": r2_score(y, pred),
    }


def save_all_models(results: dict) -> list[str]:
    """保存所有模型到 models/ 目录。"""
    os.makedirs(MODELS_DIR, exist_ok=True)
    paths = []

    for name, res in results.items():
        model_obj = res["model"]
        if name == "MLP":
            import torch
            path = os.path.join(MODELS_DIR, "best_model_lightweight.pth")
            torch.save(model_obj.model.state_dict(), path)
        elif name == "XGBoost":
            path = os.path.join(MODELS_DIR, "best_model_improved.pkl")
            with open(path, "wb") as f:
                pickle.dump(model_obj, f)
        else:
            path = os.path.join(MODELS_DIR, "best_model_base.pkl")
            with open(path, "wb") as f:
                pickle.dump(model_obj, f)
        paths.append(path)
        print(f"  {name} saved to {path}")

    return paths


def save_history(history: dict, filename: str = "training_history.json") -> None:
    """保存训练历史。"""
    import json
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2, default=str)
    print(f"Training history saved to {path}")
