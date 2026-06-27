"""
可视化工具：充电曲线、预测对比、误差分布、特征重要性。
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from configs.base_config import FIGURES_DIR

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
os.makedirs(FIGURES_DIR, exist_ok=True)


def _save(fig, name: str) -> str:
    path = os.path.join(FIGURES_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")
    return path


def plot_charging_sessions(sessions: list, max_plots: int = 6, name: str = "charging_sessions.png") -> str:
    """充电会话 SOC 和功率曲线。"""
    n = min(len(sessions), max_plots)
    fig, axes = plt.subplots(n, 2, figsize=(14, 2.5 * n))
    if n == 1:
        axes = axes.reshape(1, -1)
    for i in range(n):
        s = sessions[i]
        t = (s["时间轴"] - s["时间轴"].iloc[0]).dt.total_seconds() / 60
        axes[i][0].plot(t, s["SOC"], "b-", lw=0.8)
        axes[i][0].set_ylabel("SOC (%)"); axes[i][0].set_title(f"Session {i+1} — SOC"); axes[i][0].grid(alpha=0.3)
        if "充电功率" in s.columns:
            axes[i][1].plot(t, s["充电功率"], "r-", lw=0.8)
        axes[i][1].set_ylabel("Power (kW)"); axes[i][1].set_xlabel("Time (min)")
        axes[i][1].set_title(f"Session {i+1} — Power"); axes[i][1].grid(alpha=0.3)
    return _save(fig, name)


def plot_predictions(y_true, y_pred, model_name: str = "", name: str = "predictions.png") -> str:
    """预测值 vs 真实值散点图。"""
    t, p = y_true / 60, y_pred / 60
    fig, ax = plt.subplots(figsize=(7, 7))
    n_s = min(len(t), 5000)
    idx = np.random.choice(len(t), n_s, replace=False)
    ax.scatter(t[idx], p[idx], alpha=0.3, s=5, c="steelblue")
    mx = max(t.max(), p.max())
    ax.plot([0, mx], [0, mx], "r--", lw=1.5, label="Perfect")
    ax.set_xlabel("Actual (min)"); ax.set_ylabel("Predicted (min)")
    ax.set_title(f"{model_name} — Predictions vs Actual"); ax.legend(); ax.grid(alpha=0.3)
    return _save(fig, name)


def plot_error_distribution(y_true, y_pred, model_name: str = "", name: str = "error_dist.png") -> str:
    """误差分布直方图。"""
    e = (y_true - y_pred) / 60
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(e, bins=80, color="steelblue", edgecolor="white", alpha=0.8)
    for v, c, lab in [(0, "red", "Zero"), (e.mean(), "orange", f"Mean={e.mean():.2f}"), (np.median(e), "green", f"Median={np.median(e):.2f}")]:
        ax.axvline(v, color=c, linestyle="--", lw=1.5, label=lab)
    ax.set_xlabel("Error (min)"); ax.set_ylabel("Frequency")
    ax.set_title(f"{model_name} — Error Distribution"); ax.legend(); ax.grid(alpha=0.3)
    return _save(fig, name)


def plot_feature_importance(model, feature_names: list[str], top_n: int = 15, name: str = "feature_importance.png") -> str:
    """特征重要性排名（RF / XGBoost）。"""
    if not hasattr(model, "feature_importances_"):
        return ""
    imp = model.feature_importances_
    idx = np.argsort(imp)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(idx)), imp[idx][::-1], color=plt.cm.Blues(np.linspace(0.3, 0.9, len(idx)))[::-1])
    ax.set_yticks(range(len(idx))); ax.set_yticklabels([feature_names[i] for i in idx][::-1])
    ax.set_xlabel("Importance"); ax.set_title(f"Top {top_n} Feature Importance"); ax.grid(alpha=0.3, axis="x")
    return _save(fig, name)


def plot_mae_by_soc(y_true, y_pred, soc_values, model_name: str = "", name: str = "mae_by_soc.png") -> str:
    """不同 SOC 区间 MAE 对比。"""
    e = np.abs(y_true - y_pred) / 60
    bins, labels = [0, 20, 40, 60, 80, 90, 100], ["0-20%", "20-40%", "40-60%", "60-80%", "80-90%", "90-100%"]
    bin_idx = np.clip(np.digitize(soc_values, bins) - 1, 0, len(labels) - 1)
    bmae = [e[bin_idx == i].mean() if (bin_idx == i).sum() > 0 else 0 for i in range(len(labels))]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, bmae, color="steelblue", edgecolor="white")
    ax.set_xlabel("SOC Range"); ax.set_ylabel("MAE (min)")
    ax.set_title(f"{model_name} — MAE by SOC Range"); ax.grid(alpha=0.3, axis="y")
    return _save(fig, name)
