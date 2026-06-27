# 岚图汽车剩余充电时长预测

基于真实车辆遥测数据的充电行为分析与机器学习建模。同济大学车辆工程课程项目（第三期：数智化时代新能源汽车三电技术发展）。

---

## 数据流

```
data/DATA.csv (528 MB, 169万行 × 69列, 原始遥测数据)
    │
    ├─ [data_utils.load_full_data] ── 分块读取 (chunksize=100k)，解析时间戳
    ├─ [data_utils.clean_data]      ── SOC跳变平滑、功率异常过滤、温度前向填充
    ├─ [data_utils.interpolate_data]── 线性插值，缺口>10s 不跨段
    │
    ▼
data/cleaned_data.parquet ──── 清洗+插值后的全量数据 (169万行, 46 MB)
    │
    ├─ [data_utils.extract_charging_sessions] ── 充电状态==5 筛选 → 中断>10s 切分会话
    │                                               └─ 46个有效会话，按时间 7:3 拆分
    ├─ [data_utils.build_features]            ── 每时间步 → 16维特征 + 剩余秒数目标
    │
    ▼
data/train_data.parquet ────── 训练集 (419,946 样本 × 17列, 5.9 MB)
data/test_data.parquet ─────── 测试集 (146,200 样本 × 17列, 2.1 MB)
data/all_features.parquet ──── 全量特征数据 (566,146 样本 × 17列, 7.5 MB)
data/session_summary.csv ───── 46个充电会话摘要表
    │
    ├─ [model.py]              ── Random Forest     (基础模型, 76,801+ 参数)
    ├─ [model_improved.py]     ── XGBoost           (改进模型, ~200 trees)
    ├─ [model_lightweight.py]  ── MLP (PyTorch)     (轻量模型, 3,297 参数)
    ├─ [train.py]              ── 统一训练入口
    ├─ [train_utils]           ── TimeSeriesSplit(5折) + MAE/RMSE/R² 评估
    │
    ▼
models/best_model_improved.pkl ── 最优模型: XGBoost, MAE=9.19min, R²=0.91
    │
    └─ [viz_utils] / [compare_models] / [visualize_results]
            │
            ▼
        outputs/figures/ (20 张图表)
```

---

## 目录结构

```
voyah_tc/
├── configs/                           # 配置模块
│   ├── base_config.py                 # 基础配置 + Random Forest 参数
│   ├── improved_config.py             # XGBoost 参数
│   └── lightweight_config.py          # MLP 参数
├── data/                              # 数据目录
│   ├── DATA.csv                       # 原始数据 (528 MB, 不纳入版本控制)
│   ├── cleaned_data.parquet           # 清洗+插值后的全量数据
│   ├── train_data.parquet             # 训练集 (419,946 × 17)
│   ├── test_data.parquet              # 测试集 (146,200 × 17)
│   ├── all_features.parquet           # 全量特征数据 (566,146 × 17)
│   └── session_summary.csv            # 46个充电会话摘要
├── models/                            # 模型文件
│   ├── best_model_base.pkl            # 基础模型文件
│   ├── best_model_improved.pkl        # 改进模型文件
│   ├── best_model_lightweight.pth     # 轻量模型文件
│   └── training_history.json          # 训练历史
├── model.py                           # 基础模型（Random Forest）
├── model_improved.py                  # 改进模型（XGBoost）
├── model_lightweight.py               # 轻量模型（MLP, 3,297 参数）
├── train.py                           # 统一训练入口
├── train_base_model.py                # 基础模型训练脚本
├── train_improved_model.py            # 改进模型训练脚本
├── train_lightweight_model.py         # 轻量模型训练脚本
├── data_utils.py                      # 数据工具（加载+清洗+插值+特征工程）
├── train_utils.py                     # 训练工具（交叉验证+评估+保存）
├── viz_utils.py                       # 可视化工具
├── compare_models.py                  # 模型对比
├── visualize_results.py               # 结果可视化
├── benchmark_inference_speed.py       # 推理速度测试
├── generate_report.py                # 综合报告生成脚本
├── notebooks/                         # Jupyter 分析笔记
├── outputs/                           # 输出目录
│   ├── figures/                       # 可视化图表 (20 张 PNG)
│   └── project_report_detailed.docx   # 详细项目报告（Word）
├── main.py                            # 一键运行入口
├── requirements.txt                   # Python 依赖
├── project_report_detailed.pdf        # 详细项目报告
├── CLAUDE.md                          # Claude Code 指南
└── README.md                          # 本文件
```

---

## 快速开始

```bash
pip install -r requirements.txt
python main.py              # 完整流程
python main.py --skip-train # 仅数据处理
```

也可以单独运行：
```bash
python train.py                    # 统一训练 3 种模型
python train_base_model.py         # 仅训练 Random Forest
python train_improved_model.py     # 仅训练 XGBoost
python train_lightweight_model.py  # 仅训练 MLP
python compare_models.py           # 模型对比 + 生成图表
python visualize_results.py        # 充电会话可视化
python benchmark_inference_speed.py # 推理速度测试
```

---

## 模型性能

| 模型 | 类型 | MAE (min) | RMSE (min) | R² |
|------|------|-----------|------------|-----|
| **XGBoost** ★ | 改进模型 | **9.19** | 28.68 | 0.9093 |
| Random Forest | 基础模型 | 11.75 | 37.23 | 0.8472 |
| MLP | 轻量模型 | 11.62 | 30.57 | 0.8970 |

---

## 关键技术决策

| 决策 | 选择 | 理由 |
|------|------|------|
| 预测目标 | 距会话结束剩余秒数 | 大多数会话充到 ~100%，以自然结束点为终点 |
| 会话划分 | 中断 >10s = 新会话 | 秒级采样，10s 足够区分不同充电事件 |
| 数据拆分 | 按时间顺序 7:3 | 严禁随机打乱，避免未来信息泄露 |
| 内存策略 | chunksize=100k 分块读取 | 528MB CSV 无法直接全量加载 |
