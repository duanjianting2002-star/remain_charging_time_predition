"""
改进模型：XGBoost 回归器（约 200 棵树，性能最优）。
"""

from xgboost import XGBRegressor
from configs.improved_config import XGB_PARAMS


def build_model(params: dict | None = None) -> XGBRegressor:
    """构建 XGBoost 模型。"""
    p = params or XGB_PARAMS
    return XGBRegressor(**p)
