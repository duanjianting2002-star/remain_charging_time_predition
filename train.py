"""
统一训练入口：加载数据 → 清洗 → 特征工程 → 训练 3 种模型 → 对比评估。
"""

import sys
import numpy as np
from data_utils import load_full_data, clean_data, interpolate_data
from data_utils import extract_charging_sessions, split_sessions, session_summary
from data_utils import build_features, build_features_dataframe
from train_utils import cross_validate, evaluate, save_all_models, save_history
from configs.base_config import FEATURE_COLS


def main():
    print("=" * 60)
    print("  Unified Training Pipeline")
    print("=" * 60)

    # --- 数据准备 ---
    print("\n[1/4] Loading & cleaning data...")
    df = load_full_data()
    df = clean_data(df)
    df = interpolate_data(df)
    print(f"  {len(df):,} rows ready")

    print("\n[2/4] Extracting charging sessions...")
    sessions = extract_charging_sessions(df)
    train_s, test_s = split_sessions(sessions)
    print(f"  {len(sessions)} sessions → {len(train_s)} train / {len(test_s)} test")

    print("\n[3/4] Building features...")
    X_train, y_train = build_features(train_s)
    X_test, y_test = build_features(test_s)
    print(f"  Train: {X_train.shape[0]:,} samples, Test: {X_test.shape[0]:,} samples")

    # --- 训练 ---
    print("\n[4/4] Training models...")
    results = {}

    # 基础模型：Random Forest
    print("\n--- Random Forest (base) ---")
    from model import build_model as build_base
    rf = build_base()
    rf_cv = cross_validate(rf, X_train, y_train, "RF")
    rf.fit(X_train, y_train)
    results["RF"] = {"model": rf, "test_metrics": evaluate(rf, X_test, y_test), "cv_scores": rf_cv}

    # 改进模型：XGBoost
    print("\n--- XGBoost (improved) ---")
    from model_improved import build_model as build_improved
    xgb = build_improved()
    xgb_cv = cross_validate(xgb, X_train, y_train, "XGB")
    xgb.fit(X_train, y_train)
    results["XGBoost"] = {"model": xgb, "test_metrics": evaluate(xgb, X_test, y_test), "cv_scores": xgb_cv}

    # 轻量模型：MLP
    print("\n--- MLP (lightweight) ---")
    from model_lightweight import build_model as build_lightweight
    mlp = build_lightweight(X_train.shape[1])
    mlp.fit(X_train, y_train)
    results["MLP"] = {"model": mlp, "test_metrics": evaluate(mlp, X_test, y_test), "cv_scores": []}

    # --- 保存 ---
    print("\n" + "=" * 60)
    print("  RESULTS")
    print("=" * 60)
    for name, res in results.items():
        m = res["test_metrics"]
        print(f"  {name:>12s}: MAE={m['MAE_min']:.2f}min  RMSE={m['RMSE_min']:.2f}min  R²={m['R2']:.4f}")

    save_all_models(results)
    save_history({
        name: {"test_metrics": res["test_metrics"], "cv_scores": res["cv_scores"]}
        for name, res in results.items()
    })

    # 保存特征
    import os
    os.makedirs("outputs", exist_ok=True)
    build_features_dataframe(sessions).to_csv("outputs/features.csv", index=False)

    return results, X_test, y_test


if __name__ == "__main__":
    main()
