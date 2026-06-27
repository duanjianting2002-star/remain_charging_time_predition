"""
端到端验证脚本：检查数据→特征→模型→输出的完整链路。
用法: python verify.py
"""

import os, sys, pickle
import numpy as np
import pandas as pd

ERRORS = []

def check(condition, msg):
    if not condition:
        ERRORS.append(f"  FAIL: {msg}")
        print(f"  FAIL: {msg}")
    else:
        print(f"  PASS: {msg}")

def section(title):
    print(f"\n{'─'*50}\n  {title}\n{'─'*50}")

# ══════════════════════════════════════════════════════

section("1. 原始数据")

check(os.path.exists("data/DATA.csv"), "data/DATA.csv 存在")
sz = os.path.getsize("data/DATA.csv")
check(sz > 500_000_000, f"原始 CSV > 500 MB (实际 {sz/1024/1024:.0f} MB)")

from data_utils import load_full_data
df = load_full_data()
check(len(df) > 1_600_000, f"总行数 > 160 万 (实际 {len(df):,})")
check(df["时间轴"].dtype == "datetime64[ns]", "时间轴已解析为 datetime")

n_charging = (df["充电状态"] == 5).sum()
check(n_charging > 500_000, f"充电记录 > 50 万 (实际 {n_charging:,})")
soc_ok = df["SOC"].dropna().between(0, 100).all()
check(soc_ok, "原始 SOC 有效值在 [0, 100]")

section("2. 处理后数据")

checks = [
    ("data/cleaned_data.parquet", "清洗后数据"),
    ("data/train_data.parquet", "训练集"),
    ("data/test_data.parquet", "测试集"),
    ("data/all_features.parquet", "全量特征"),
    ("data/session_summary.csv", "会话摘要"),
]
for path, desc in checks:
    check(os.path.exists(path), desc)

from data_utils import FEATURE_COLS, TARGET_COL

train = pd.read_parquet("data/train_data.parquet")
test = pd.read_parquet("data/test_data.parquet")
feat_all = pd.read_parquet("data/all_features.parquet")

check(train.shape[1] == 17, f"训练集 17 列 (16特征+目标), 实际 {train.shape[1]}")
check(test.shape[1] == 17, f"测试集 17 列, 实际 {test.shape[1]}")
check(not train.isna().any().any(), "训练集无缺失")
check(not test.isna().any().any(), "测试集无缺失")
check((train[TARGET_COL] >= 0).all(), "目标值全部 ≥ 0")

# 时序检查
summary = pd.read_csv("data/session_summary.csv")
train_end = pd.to_datetime(summary["start_time"]).max()
test_start = pd.to_datetime(summary["start_time"].iloc[int(len(summary)*0.7):]).min() if len(summary) > 10 else train_end
check(len(summary) >= 40, f"至少 40 个会话 (实际 {len(summary)})")

section("3. 模型")

check(os.path.exists("models/best_model_improved.pkl"), "XGBoost 模型文件存在")

with open("models/best_model_improved.pkl", "rb") as f:
    model = pickle.load(f)

X_test = test[FEATURE_COLS].values.astype(np.float32)
y_test = test[TARGET_COL].values.astype(np.float32)
y_pred = model.predict(X_test)

mae_min = np.mean(np.abs(y_test - y_pred)) / 60
rmse_min = np.sqrt(np.mean((y_test - y_pred)**2)) / 60
ssr = np.sum((y_test - y_pred)**2)
sst = np.sum((y_test - np.mean(y_test))**2)
r2 = 1 - ssr/sst

print(f"  MAE = {mae_min:.2f} min, RMSE = {rmse_min:.2f} min, R2 = {r2:.4f}")
check(mae_min < 15, f"测试集 MAE < 15 min (实际 {mae_min:.1f})")
check(r2 > 0.85, f"测试集 R2 > 0.85 (实际 {r2:.4f})")

section("4. 输出产物")

check(os.path.exists("outputs/project_report.docx"), "项目报告 Word")
figs = os.listdir("outputs/figures")
check(len(figs) >= 18, f"图表 ≥ 18 张 (实际 {len(figs)})")

section("5. 代码完整性")

scripts = [
    "main.py", "data_utils.py", "train_utils.py", "viz_utils.py",
    "model.py", "model_improved.py", "model_lightweight.py",
    "train.py", "compare_models.py", "generate_report.py",
]
for s in scripts:
    check(os.path.exists(s), s)

# ══════════════════════════════════════════════════════

section("结果")

if ERRORS:
    print(f"\n  {len(ERRORS)} 项未通过:")
    for e in ERRORS:
        print(e)
    sys.exit(1)
else:
    print(f"\n  ALL PASSED — XGBoost: MAE={mae_min:.1f}min, R2={r2:.4f}")
