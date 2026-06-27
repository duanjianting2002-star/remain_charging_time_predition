"""
训练轻量模型：MLP (PyTorch)。
"""

import torch
from data_utils import load_full_data, clean_data, interpolate_data
from data_utils import extract_charging_sessions, split_sessions, build_features
from train_utils import evaluate
from model_lightweight import build_model


def main():
    print("Training Lightweight Model (MLP)...")
    df = load_full_data(); df = clean_data(df); df = interpolate_data(df)
    sessions = extract_charging_sessions(df)
    train_s, test_s = split_sessions(sessions)
    X_train, y_train = build_features(train_s)
    X_test, y_test = build_features(test_s)

    model = build_model(X_train.shape[1])
    model.fit(X_train, y_train)
    metrics = evaluate(model, X_test, y_test)
    print(f"\nMLP Test: MAE={metrics['MAE_min']:.2f}min  RMSE={metrics['RMSE_min']:.2f}min  R²={metrics['R2']:.4f}")

    import os
    os.makedirs("models", exist_ok=True)
    torch.save(model.model.state_dict(), "models/best_model_lightweight.pth")
    return model, metrics


if __name__ == "__main__":
    main()
