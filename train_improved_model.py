"""
训练改进模型：XGBoost。
"""

from data_utils import load_full_data, clean_data, interpolate_data
from data_utils import extract_charging_sessions, split_sessions, build_features
from train_utils import cross_validate, evaluate
from model_improved import build_model


def main():
    print("Training Improved Model (XGBoost)...")
    df = load_full_data(); df = clean_data(df); df = interpolate_data(df)
    sessions = extract_charging_sessions(df)
    train_s, test_s = split_sessions(sessions)
    X_train, y_train = build_features(train_s)
    X_test, y_test = build_features(test_s)

    model = build_model()
    cv_scores = cross_validate(model, X_train, y_train, "XGB")
    model.fit(X_train, y_train)
    metrics = evaluate(model, X_test, y_test)
    print(f"\nXGB Test: MAE={metrics['MAE_min']:.2f}min  RMSE={metrics['RMSE_min']:.2f}min  R²={metrics['R2']:.4f}")

    import pickle, os
    os.makedirs("models", exist_ok=True)
    with open("models/best_model_improved.pkl", "wb") as f:
        pickle.dump(model, f)
    return model, metrics


if __name__ == "__main__":
    main()
