# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

岚图汽车剩余充电时长预测 — 基于 39 天真实车辆遥测数据，构建 ML 模型预测充电剩余时间。同济大学车辆工程课程项目。

## Commands

```bash
python main.py                      # 一键运行完整 pipeline
python main.py --skip-train         # 仅数据处理
python train.py                     # 统一训练 3 种模型
python train_base_model.py          # 仅训练 Random Forest
python train_improved_model.py      # 仅训练 XGBoost
python train_lightweight_model.py   # 仅训练 MLP
python compare_models.py            # 模型对比 + 图表
python visualize_results.py         # 充电会话可视化
python benchmark_inference_speed.py # 推理速度测试
```

## Architecture

```
configs/           → base_config.py (路径+RF参数), improved_config.py (XGB), lightweight_config.py (MLP)
data_utils.py      → 数据加载+清洗+插值+会话提取+特征工程 (合并所有数据处理)
model.py           → Random Forest 基础模型
model_improved.py  → XGBoost 改进模型
model_lightweight.py → MLP 轻量模型 (PyTorch)
train_utils.py     → TimeSeriesSplit 交叉验证 + 评估指标 + 模型保存
train.py           → 统一训练入口 (调用上面 3 个 model)
viz_utils.py       → matplotlib 图表生成
main.py            → 最终 demo 入口 (调用上面所有模块)
```

## Data Flow

```
data/DATA.csv → data_utils.load_full_data → clean_data → interpolate_data
    → outputs/cleaned_data.csv
    → extract_charging_sessions → 46 sessions → build_features
    → outputs/features.csv (566K × 17)
    → model/model_improved/model_lightweight.train → models/*.pkl
    → viz_utils → outputs/figures/
```

## Data

- `data/DATA.csv` — 528 MB, 1,687,161 rows × 69 cols, 2026-03-01 ~ 2026-04-09
- 充电状态: 0=未充, 1=充满, 5=在充
- 46 valid charging sessions (filtered from 49)
- AC ~6.6kW / DC up to ~156kW

## Key Decisions

- **时序拆分**: 按会话时间顺序 7:3 split，严禁随机打乱
- **会话切分**: 充电状态中断 >10s = 新会话
- **异常过滤**: duration <1min or >24h excluded
- **目标**: remaining_seconds until session end (not fixed SOC target)
- **内存**: chunksize=100k, 先筛选充电时段再加载
- **Best model**: XGBoost (MAE=9.19min, R²=0.91) → models/best_model_improved.pkl

## Verification

```bash
python verify.py   # 端到端验证：数据→特征→模型→输出，检查 25+ 项断言
```

## Collaboration Notes

- 用户是同济大学车辆工程研究生，用中文交流
- **直接做事，减少仪式感**：简单问题不要进 plan mode，直接回答或改代码
- **理解意图优先**：用户说"整理报告"不是让你机械罗列图表，而是说清项目思路、图要解释含义
- 改代码时顺手更新 README / CLAUDE.md 中相关引用
- 数据文件大（528MB），用 parquet 格式；原始 CSV 不入 git
- 生成报告用 Word (.docx)，不要 PDF

