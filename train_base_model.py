"""
训练基础模型：Random Forest。
"""

import sys
import numpy as np
from data_utils import load_full_data, clean_data, interpolate_data
from data_utils import extract_charging_sessions, split_sessions, build_features
from train_utils import cross_validate, evaluate
from model import build_model


def main():
    print("Training Base Model (Random Forest)...")
    df = load_full_data(); df = clean_data(df); df = interpolate_data(df)
    sessions = extract_charging_sessions(df)
    train_s, test_s = split_sessions(sessions)
    X_train, y_train = build_features(train_s)
    X_test, y_test = build_features(test_s)

    model = build_model()
    cv_scores = cross_validate(model, X_train, y_train, "RF")
    model.fit(X_train, y_train)
    metrics = evaluate(model, X_test, y_test)
    print(f"\nRF Test: MAE={metrics['MAE_min']:.2f}min  RMSE={metrics['RMSE_min']:.2f}min  R²={metrics['R2']:.4f}")

    # 保存
    import pickle, os
    os.makedirs("models", exist_ok=True)
    with open("models/best_model_base.pkl", "wb") as f:
        pickle.dump(model, f)
    return model, metrics


if __name__ == "__main__":
    main()
