"""
结果可视化：生成所有分析图表。
"""

import numpy as np
from data_utils import load_full_data, clean_data, interpolate_data
from data_utils import extract_charging_sessions, split_sessions, build_features_dataframe
from viz_utils import plot_charging_sessions


def main():
    print("Generating visualizations...")
    df = load_full_data(); df = clean_data(df); df = interpolate_data(df)
    sessions = extract_charging_sessions(df)

    # 充电会话曲线
    plot_charging_sessions(sessions, max_plots=6)

    # 特征数据分布
    feat_df = build_features_dataframe(sessions)
    print(f"  Features: {feat_df.shape}")

    print("Done. See outputs/figures/")


if __name__ == "__main__":
    main()
