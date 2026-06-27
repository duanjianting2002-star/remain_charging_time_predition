"""
改进模型配置：XGBoost 模型超参数。
"""

# ===== XGBoost 参数 (改进模型) =====
XGB_PARAMS = {
    "n_estimators": 200,
    "max_depth": 8,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "n_jobs": -1,
}
