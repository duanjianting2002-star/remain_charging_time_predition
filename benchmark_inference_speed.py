"""
推理速度测试：对比三种模型的推理耗时。
"""

import time
import pickle
import numpy as np
from data_utils import load_full_data, clean_data, interpolate_data
from data_utils import extract_charging_sessions, split_sessions, build_features


def main():
    print("Benchmarking inference speed...")
    df = load_full_data(); df = clean_data(df); df = interpolate_data(df)
    sessions = extract_charging_sessions(df)
    _, test_s = split_sessions(sessions)
    X_test, _ = build_features(test_s)

    n_runs = 10
    results = {}

    # Random Forest
    try:
        with open("models/best_model_base.pkl", "rb") as f:
            rf = pickle.load(f)
    except FileNotFoundError:
        from model import build_model
        rf = build_model()
        train_s, _ = split_sessions(sessions)
        X_tr, y_tr = build_features(train_s)
        rf.fit(X_tr, y_tr)

    t0 = time.perf_counter()
    for _ in range(n_runs):
        rf.predict(X_test)
    elapsed = (time.perf_counter() - t0) / n_runs
    results["RandomForest"] = {"time_sec": elapsed, "samples_per_sec": len(X_test) / elapsed}

    # XGBoost
    try:
        with open("models/best_model_improved.pkl", "rb") as f:
            xgb = pickle.load(f)
    except FileNotFoundError:
        from model_improved import build_model
        xgb = build_model()
        train_s, _ = split_sessions(sessions)
        X_tr, y_tr = build_features(train_s)
        xgb.fit(X_tr, y_tr)

    t0 = time.perf_counter()
    for _ in range(n_runs):
        xgb.predict(X_test)
    elapsed = (time.perf_counter() - t0) / n_runs
    results["XGBoost"] = {"time_sec": elapsed, "samples_per_sec": len(X_test) / elapsed}

    # MLP
    import torch
    from model_lightweight import build_model
    mlp = build_model(X_test.shape[1])
    try:
        mlp.model.load_state_dict(torch.load("models/best_model_lightweight.pth"))
    except FileNotFoundError:
        mlp.model = None

    if mlp.model is not None:
        mlp.model.eval()
        X_t = torch.FloatTensor(X_test)
        t0 = time.perf_counter()
        for _ in range(n_runs):
            with torch.no_grad():
                mlp.model(X_t)
        elapsed = (time.perf_counter() - t0) / n_runs
        results["MLP"] = {"time_sec": elapsed, "samples_per_sec": len(X_test) / elapsed}

    print(f"\n{'Model':>15s}  {'Time (s)':>10s}  {'Samples/s':>12s}")
    print("-" * 45)
    for name, r in results.items():
        print(f"{name:>15s}  {r['time_sec']:10.4f}  {r['samples_per_sec']:12,.0f}")


if __name__ == "__main__":
    main()
