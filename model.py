"""
基础模型：Random Forest 回归器。
"""

from sklearn.ensemble import RandomForestRegressor
from configs.base_config import RF_PARAMS


def build_model(params: dict | None = None) -> RandomForestRegressor:
    """构建 Random Forest 模型（76,801+ 参数）。"""
    p = params or RF_PARAMS
    return RandomForestRegressor(**p)
