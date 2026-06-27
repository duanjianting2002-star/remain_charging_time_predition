"""
模型对比：加载训练好的模型，生成对比表格和图表。
"""

import pickle
import numpy as np
import pandas as pd
from data_utils import load_full_data, clean_data, interpolate_data
from data_utils import extract_charging_sessions, split_sessions, build_features, FEATURE_COLS
from train_utils import evaluate
from viz_utils import plot_predictions, plot_error_distribution, plot_feature_importance, plot_mae_by_soc


def main():
    print("Model Comparison...")
    df = load_full_data(); df = clean_data(df); df = interpolate_data(df)
    sessions = extract_charging_sessions(df)
    _, test_s = split_sessions(sessions)
    X_test, y_test = build_features(test_s)

    models = {}
    for path, name in [
        ("models/best_model_base.pkl", "RandomForest"),
        ("models/best_model_improved.pkl", "XGBoost"),
    ]:
        try:
            with open(path, "rb") as f:
                models[name] = pickle.load(f)
        except FileNotFoundError:
            print(f"  {path} not found, training...")
            if "base" in path:
                from model import build_model
                m = build_model()
                df2 = load_full_data(); df2 = clean_data(df2); df2 = interpolate_data(df2)
                s2 = extract_charging_sessions(df2); tr, _ = split_sessions(s2)
                X_tr, y_tr = build_features(tr)
                m.fit(X_tr, y_tr)
                models[name] = m
            else:
                from model_improved import build_model
                m = build_model()
                df2 = load_full_data(); df2 = clean_data(df2); df2 = interpolate_data(df2)
                s2 = extract_charging_sessions(df2); tr, _ = split_sessions(s2)
                X_tr, y_tr = build_features(tr)
                m.fit(X_tr, y_tr)
                models[name] = m

    # Load MLP
    try:
        from model_lightweight import build_model
        mlp = build_model(X_test.shape[1])
        import torch
        mlp.model.load_state_dict(torch.load("models/best_model_lightweight.pth"))
        models["MLP"] = mlp
    except FileNotFoundError:
        pass

    print("\n" + "=" * 60)
    print(f"{'Model':>15s}  {'MAE(min)':>10s}  {'RMSE(min)':>10s}  {'R²':>8s}")
    print("-" * 60)
    for name, model in models.items():
        m = evaluate(model, X_test, y_test)
        print(f"{name:>15s}  {m['MAE_min']:10.2f}  {m['RMSE_min']:10.2f}  {m['R2']:8.4f}")

        y_pred = model.predict(X_test)
        plot_predictions(y_test, y_pred, name, f"predictions_{name}.png")
        plot_error_distribution(y_test, y_pred, name, f"error_{name}.png")
        if hasattr(model, "feature_importances_"):
            plot_feature_importance(model, FEATURE_COLS, name=f"feature_importance_{name}.png")
        soc_idx = FEATURE_COLS.index("current_soc")
        plot_mae_by_soc(y_test, y_pred, X_test[:, soc_idx], name, f"mae_by_soc_{name}.png")

    print("=" * 60)


if __name__ == "__main__":
    main()
