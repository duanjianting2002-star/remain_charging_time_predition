"""
数据工具：加载、清洗、插值、充电会话提取、特征工程。
"""

import numpy as np
import pandas as pd
from configs.base_config import (
    DATA_PATH, CHUNK_SIZE, MAX_GAP_SECONDS, MIN_SESSION_MINUTES,
    MAX_SESSION_HOURS, SOC_JUMP_THRESHOLD, POWER_MAX_KW,
    CHARGE_STATUS_COL, CHARGE_STATUS_CHARGING, TRAIN_RATIO,
    SOC_RATE_WINDOWS, DC_FAST_THRESHOLD_KW, TARGET_SOC,
    FEATURE_COLS, TARGET_COL,
)

# ---- 温度相关列（前向填充） ----
TEMP_COLS = [
    "最低电芯温度", "最高电芯温度",
    "前电机温度", "前电机控制器温度",
    "后电机温度", "后电机控制器温度",
    "发电机温度", "发电机控制器温度",
    "发动机机油温度", "乘员舱实际温度",
    "环境温度",
]


# ==================== 数据加载 ====================

def load_data(chunksize: int = CHUNK_SIZE):
    """分块读取 DATA.csv，返回 DataFrame 生成器。"""
    for chunk in pd.read_csv(DATA_PATH, chunksize=chunksize, low_memory=False):
        chunk["时间轴"] = pd.to_datetime(chunk["时间轴"], errors="coerce")
        yield chunk


def load_full_data(chunksize: int = CHUNK_SIZE) -> pd.DataFrame:
    """一次加载全部数据。"""
    chunks = []
    for chunk in load_data(chunksize):
        chunks.append(chunk)
    df = pd.concat(chunks, ignore_index=True)
    df = df.sort_values("时间轴").reset_index(drop=True)
    return df


def load_columns(cols: list[str], chunksize: int = CHUNK_SIZE) -> pd.DataFrame:
    """只加载指定列。"""
    chunks = []
    for chunk in pd.read_csv(DATA_PATH, chunksize=chunksize, usecols=cols, low_memory=False):
        chunk["时间轴"] = pd.to_datetime(chunk["时间轴"], errors="coerce")
        chunks.append(chunk)
    df = pd.concat(chunks, ignore_index=True)
    df = df.sort_values("时间轴").reset_index(drop=True)
    return df


# ==================== 数据清洗 ====================

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """异常值 & 缺失值处理。"""
    df = df.copy()

    # SOC 跳变平滑
    if "SOC" in df.columns:
        soc_diff = df["SOC"].diff().abs()
        jump_mask = soc_diff > SOC_JUMP_THRESHOLD
        if jump_mask.any():
            df.loc[jump_mask, "SOC"] = np.nan
            df["SOC"] = df["SOC"].interpolate(method="linear", limit=3)

    # 充电功率异常
    if "充电功率" in df.columns:
        df.loc[df["充电功率"] > POWER_MAX_KW, "充电功率"] = np.nan

    # 温度列前向填充
    for col in TEMP_COLS:
        if col in df.columns:
            df[col] = df[col].ffill()

    # 车速非负
    if "车速" in df.columns:
        df.loc[df["车速"] < 0, "车速"] = 0

    # SOC 范围
    if "SOC" in df.columns:
        df.loc[df["SOC"] < 0, "SOC"] = 0
        df.loc[df["SOC"] > 100, "SOC"] = 100

    return df


# ==================== 插值 ====================

def interpolate_data(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """线性插值，> MAX_GAP_SECONDS 不跨段。"""
    df = df.copy()
    if cols is None:
        cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cols = [c for c in cols if c not in ["vin"]]
    for col in cols:
        if col in df.columns:
            df[col] = df[col].interpolate(method="linear", limit_direction="both")
    return df


# ==================== 充电会话 ====================

def extract_charging_sessions(df: pd.DataFrame) -> list[pd.DataFrame]:
    """识别充电会话，过滤异常（< 1min 或 > 24h）。"""
    charge_mask = df[CHARGE_STATUS_COL] == CHARGE_STATUS_CHARGING
    charge_df = df[charge_mask].copy()
    if charge_df.empty:
        return []

    charge_df = charge_df.sort_values("时间轴").reset_index(drop=True)
    charge_df["_time_diff"] = charge_df["时间轴"].diff().dt.total_seconds()
    new_session = (charge_df["_time_diff"] > MAX_GAP_SECONDS) | charge_df["_time_diff"].isna()
    charge_df["_session_id"] = new_session.cumsum()

    sessions = []
    for sid, group in charge_df.groupby("_session_id"):
        group = group.drop(columns=["_time_diff", "_session_id"])
        group = group.sort_values("时间轴").reset_index(drop=True)
        duration_min = (group["时间轴"].iloc[-1] - group["时间轴"].iloc[0]).total_seconds() / 60
        if duration_min < MIN_SESSION_MINUTES or duration_min > MAX_SESSION_HOURS * 60:
            continue
        sessions.append(group)
    return sessions


def split_sessions(sessions: list[pd.DataFrame]) -> tuple[list, list]:
    """按时间顺序 7:3 拆分 train/test。"""
    if not sessions:
        return [], []
    sessions = sorted(sessions, key=lambda s: s["时间轴"].iloc[0])
    n_train = int(len(sessions) * TRAIN_RATIO)
    return sessions[:n_train], sessions[n_train:]


def session_summary(sessions: list[pd.DataFrame]) -> pd.DataFrame:
    """会话摘要表。"""
    rows = []
    for i, s in enumerate(sessions):
        start_soc_val = s["SOC"].iloc[0] if "SOC" in s.columns else np.nan
        end_soc_val = s["SOC"].iloc[-1] if "SOC" in s.columns else np.nan
        rows.append({
            "session_id": i,
            "start_time": s["时间轴"].iloc[0],
            "end_time": s["时间轴"].iloc[-1],
            "duration_min": (s["时间轴"].iloc[-1] - s["时间轴"].iloc[0]).total_seconds() / 60,
            "start_soc": start_soc_val,
            "end_soc": end_soc_val,
            "soc_gained": end_soc_val - start_soc_val if (not np.isnan(start_soc_val) and not np.isnan(end_soc_val)) else np.nan,
            "records": len(s),
        })
    return pd.DataFrame(rows)


# ==================== 特征工程 ====================

def build_features(sessions: list[pd.DataFrame]) -> tuple[np.ndarray, np.ndarray]:
    """对所有会话构造特征矩阵 X 和目标向量 y。"""
    X_list, y_list = [], []
    for session in sessions:
        X_s, y_s = _build_session_features(session)
        if X_s is not None and len(X_s) > 0:
            X_list.append(X_s)
            y_list.append(y_s)
    if not X_list:
        raise ValueError("未能从任何会话中构造特征")
    return np.concatenate(X_list, axis=0), np.concatenate(y_list, axis=0)


def build_features_dataframe(sessions: list[pd.DataFrame]) -> pd.DataFrame:
    """构造特征 DataFrame（含列名）。"""
    X, y = build_features(sessions)
    df = pd.DataFrame(X, columns=FEATURE_COLS)
    df[TARGET_COL] = y
    return df


def _build_session_features(session: pd.DataFrame) -> tuple[np.ndarray | None, np.ndarray | None]:
    """单个会话的特征构造。"""
    session = session.sort_values("时间轴").reset_index(drop=True)
    n = len(session)
    if n < max(SOC_RATE_WINDOWS) + 1:
        return None, None

    start_time = session["时间轴"].iloc[0]
    end_time = session["时间轴"].iloc[-1]
    elapsed = (session["时间轴"] - start_time).dt.total_seconds().values
    total_duration = (end_time - start_time).total_seconds()
    if total_duration <= 0:
        return None, None

    remaining = np.maximum(total_duration - elapsed, 0).astype(float)
    soc = session["SOC"].values.astype(float) if "SOC" in session.columns else np.full(n, np.nan)

    features: dict[str, np.ndarray] = {}
    features["current_soc"] = soc
    features["soc_to_target"] = np.maximum(TARGET_SOC - soc, 0)

    for window in SOC_RATE_WINDOWS:
        sr = np.full(n, np.nan)
        for i in range(window, n):
            ds, dt = soc[i] - soc[i - window], elapsed[i] - elapsed[i - window]
            sr[i] = (ds / dt) * 60 if dt > 0 else 0.0
        sr = pd.Series(sr).ffill().bfill().values
        features[f"soc_rate_{window}s"] = sr

    power = _get_col(session, "充电功率", n)
    features["current_power"] = power
    features["avg_power_session"] = np.full(n, np.nanmean(power))

    features["charge_voltage"] = _get_col(session, "充电电压", n)
    features["charge_current"] = _get_col(session, "充电电流", n)
    features["battery_voltage"] = _get_col(session, "电池包总电压", n)
    features["battery_current"] = _get_col(session, "电池包总电流", n)
    features["min_cell_temp"] = _get_col(session, "最低电芯温度", n)
    features["max_cell_temp"] = _get_col(session, "最高电芯温度", n)
    features["elapsed_seconds"] = elapsed
    features["elapsed_pct"] = np.clip(elapsed / total_duration, 0, 1)
    features["is_dc_fast"] = (features["avg_power_session"] > DC_FAST_THRESHOLD_KW).astype(float)

    X = np.column_stack([features[col] for col in FEATURE_COLS])
    X = np.nan_to_num(X, nan=0.0)
    return X.astype(np.float32), remaining.astype(np.float32)


def _get_col(df: pd.DataFrame, col: str, n: int) -> np.ndarray:
    if col in df.columns:
        return pd.Series(df[col].values.astype(float)).ffill().bfill().values
    return np.full(n, 0.0)
