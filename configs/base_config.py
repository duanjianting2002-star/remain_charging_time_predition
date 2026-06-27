"""
基础配置：路径、数据参数、Random Forest 模型超参数。
"""

import os

# ===== 路径 =====
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DATA_PATH = os.path.join(DATA_DIR, "DATA.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# ===== 数据加载 =====
CHUNK_SIZE = 100_000
MAX_GAP_SECONDS = 10
MIN_SESSION_MINUTES = 1
MAX_SESSION_HOURS = 24
SOC_JUMP_THRESHOLD = 2.0
POWER_MAX_KW = 200.0

# ===== 充电会话 =====
CHARGE_STATUS_COL = "充电状态"
CHARGE_STATUS_CHARGING = 5
TRAIN_RATIO = 0.7

# ===== 特征工程 =====
SOC_RATE_WINDOWS = [30, 60, 120]
DC_FAST_THRESHOLD_KW = 20.0
TARGET_SOC = 100.0

FEATURE_COLS = [
    "current_soc", "soc_to_target",
    "soc_rate_30s", "soc_rate_60s", "soc_rate_120s",
    "current_power", "avg_power_session",
    "charge_voltage", "charge_current",
    "battery_voltage", "battery_current",
    "min_cell_temp", "max_cell_temp",
    "elapsed_seconds", "elapsed_pct",
    "is_dc_fast",
]
TARGET_COL = "remaining_seconds"

# ===== Random Forest 参数 (基础模型) =====
RF_PARAMS = {
    "n_estimators": 200,
    "max_depth": 15,
    "min_samples_leaf": 5,
    "random_state": 42,
    "n_jobs": -1,
}
