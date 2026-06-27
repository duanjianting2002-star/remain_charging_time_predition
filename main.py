"""
岚图汽车剩余充电时长预测 — 一键运行入口。

用法:
    python main.py              # 完整流程（数据清洗 → 特征工程 → 训练 → 评估）
    python main.py --skip-train # 仅数据处理与可视化
"""

import sys
import os
from data_utils import (
    load_full_data, clean_data, interpolate_data,
    extract_charging_sessions, split_sessions, session_summary,
    build_features, build_features_dataframe, FEATURE_COLS,
)
from viz_utils import plot_charging_sessions


def main(skip_train: bool = False):
    print("=" * 60)
    print("  岚图汽车剩余充电时长预测 Pipeline")
    print("=" * 60)

    # ===== Step 1-3: 数据准备 =====
    print("\n[Step 1-3/8] Loading, cleaning, interpolating...")
    df = load_full_data()
    df = clean_data(df)
    df = interpolate_data(df)
    print(f"  {len(df):,} rows ready")

    # 保存清洗后数据到 data/
    os.makedirs("data", exist_ok=True)
    df.to_parquet("data/cleaned_data.parquet", index=False)
    print("  Saved: data/cleaned_data.parquet")

    # ===== Step 4: 充电会话 =====
    print("\n[Step 4/8] Extracting charging sessions...")
    sessions = extract_charging_sessions(df)
    print(f"  Found {len(sessions)} valid sessions")
    print(session_summary(sessions).to_string(max_rows=8))

    plot_charging_sessions(sessions, name="charging_sessions.png")

    # ===== Step 5: 特征工程 =====
    print("\n[Step 5/8] Building features...")
    train_s, test_s = split_sessions(sessions)
    print(f"  Train: {len(train_s)} sessions, Test: {len(test_s)} sessions")

    X_train, y_train = build_features(train_s)
    X_test, y_test = build_features(test_s)
    print(f"  Train: {X_train.shape[0]:,} samples, Test: {X_test.shape[0]:,} samples")
    print(f"  Features: {X_train.shape[1]}")

    # 保存结构化数据集到 data/（parquet 格式）
    import pandas as pd
    train_df = pd.DataFrame(X_train, columns=FEATURE_COLS)
    train_df["remaining_seconds"] = y_train
    train_df.to_parquet("data/train_data.parquet", index=False)
    print("  Saved: data/train_data.parquet")

    test_df = pd.DataFrame(X_test, columns=FEATURE_COLS)
    test_df["remaining_seconds"] = y_test
    test_df.to_parquet("data/test_data.parquet", index=False)
    print("  Saved: data/test_data.parquet")

    # 会话摘要
    session_summary(sessions).to_csv("data/session_summary.csv", index=False)
    print("  Saved: data/session_summary.csv")

    # 全量特征（用于探索分析）
    build_features_dataframe(sessions).to_parquet("data/all_features.parquet", index=False)
    print("  Saved: data/all_features.parquet")

    if skip_train:
        print("\n[Skip] Skipping model training (--skip-train).")
        return

    # ===== Step 6: 训练 =====
    print("\n[Step 6/8] Training models...")
    from train_utils import cross_validate, evaluate, save_best_model, save_history

    results = {}

    print("\n--- Random Forest (base) ---")
    from model import build_model as build_base
    rf = build_base()
    rf_cv = cross_validate(rf, X_train, y_train, "RF")
    rf.fit(X_train, y_train)
    results["RF"] = {"model": rf, "test_metrics": evaluate(rf, X_test, y_test), "cv_scores": rf_cv}

    print("\n--- XGBoost (improved) ---")
    from model_improved import build_model as build_improved
    xgb = build_improved()
    xgb_cv = cross_validate(xgb, X_train, y_train, "XGB")
    xgb.fit(X_train, y_train)
    results["XGBoost"] = {"model": xgb, "test_metrics": evaluate(xgb, X_test, y_test), "cv_scores": xgb_cv}

    print("\n--- MLP (lightweight) ---")
    from model_lightweight import build_model as build_lightweight
    mlp = build_lightweight(X_train.shape[1])
    mlp.fit(X_train, y_train)
    results["MLP"] = {"model": mlp, "test_metrics": evaluate(mlp, X_test, y_test), "cv_scores": []}

    # ===== Step 7: 评估与可视化 =====
    print("\n[Step 7/8] Evaluating & visualizing...")
    print("\n" + "=" * 60)
    print(f"  {'Model':>15s}  {'MAE(min)':>10s}  {'RMSE(min)':>10s}  {'R²':>8s}")
    print("  " + "-" * 50)
    for name, res in results.items():
        m = res["test_metrics"]
        print(f"  {name:>15s}  {m['MAE_min']:10.2f}  {m['RMSE_min']:10.2f}  {m['R2']:8.4f}")

    from viz_utils import plot_predictions, plot_error_distribution, plot_feature_importance, plot_mae_by_soc
    for name, res in results.items():
        model = res["model"]
        y_pred = model.predict(X_test)
        plot_predictions(y_test, y_pred, name, f"predictions_{name}.png")
        plot_error_distribution(y_test, y_pred, name, f"error_{name}.png")
        if hasattr(model, "feature_importances_"):
            plot_feature_importance(model, FEATURE_COLS, name=f"feature_importance_{name}.png")
        soc_idx = FEATURE_COLS.index("current_soc")
        plot_mae_by_soc(y_test, y_pred, X_test[:, soc_idx], name, f"mae_by_soc_{name}.png")

    save_best_model(results)
    save_history({
        name: {"test_metrics": res["test_metrics"], "cv_scores": res["cv_scores"]}
        for name, res in results.items()
    })

    # ===== Step 8: 完成 =====
    print("\n[Step 8/8] Done!")
    print("  Figures: outputs/figures/")
    print("  Models:  models/")
    print("=" * 60)


if __name__ == "__main__":
    main(skip_train="--skip-train" in sys.argv)
