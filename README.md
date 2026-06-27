# 岚图汽车剩余充电时长预测

基于真实车辆遥测数据的充电行为分析与机器学习建模。同济大学车辆工程课程项目（第三期：数智化时代新能源汽车三电技术发展）。

---

## 数据流

```
data/DATA.csv (528 MB, 169万行 × 69列, 原始遥测)
    │
    ├─ 分块读取 → 数据清洗 → 线性插值
    │
    ▼
data/cleaned_data.parquet ──── 清洗+插值后全量数据
    │
    ├─ 充电状态=5 筛选 → 中断>10s 切分会话 → 46个有效会话
    ├─ 16维特征工程 → 每时间步一条样本
    │
    ▼
data/train_data.parquet ── 训练集 (按时间 7:3 拆分)
data/test_data.parquet  ── 测试集
data/all_features.parquet ── 全量特征
data/session_summary.csv ── 会话摘要
    │
    ▼
models/best_model_improved.pkl ── XGBoost: MAE=9.19min, R²=0.91
    │
    ▼
outputs/figures/ (20 张图表) + outputs/project_report.docx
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
│   ├── train_data.parquet             # 训练集
│   ├── test_data.parquet              # 测试集
│   ├── all_features.parquet           # 全量特征数据
│   └── session_summary.csv            # 46个充电会话摘要
├── models/                            # 模型文件
│   └── best_model_improved.pkl        # 最优 XGBoost 模型
├── outputs/                           # 输出目录
│   ├── figures/                       # 可视化图表 (20 张 PNG)
│   └── project_report.docx            # 项目报告（Word）
├── data_utils.py                      # 数据工具：加载+清洗+插值+会话提取+特征工程
├── train_utils.py                     # 训练工具：TimeSeriesSplit + 评估 + 模型保存
├── model.py                           # Random Forest 基础模型
├── model_improved.py                  # XGBoost 改进模型
├── model_lightweight.py               # MLP 轻量模型 (PyTorch, 3297 参数)
├── train.py                           # 统一训练入口
├── train_base_model.py                # RF 训练脚本
├── train_improved_model.py            # XGBoost 训练脚本
├── train_lightweight_model.py         # MLP 训练脚本
├── compare_models.py                  # 模型对比 + 生成图表
├── visualize_results.py               # 充电会话可视化
├── benchmark_inference_speed.py       # 推理速度测试
├── generate_report.py                 # 报告生成脚本
├── verify.py                           # 端到端验证脚本
├── main.py                            # 一键运行入口
├── requirements.txt                   # Python 依赖
├── .gitignore
├── CLAUDE.md
└── README.md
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
python train.py                     # 统一训练 3 种模型
python train_base_model.py          # 仅训练 Random Forest
python train_improved_model.py      # 仅训练 XGBoost
python train_lightweight_model.py   # 仅训练 MLP
python compare_models.py            # 模型对比 + 生成图表
python visualize_results.py         # 充电会话可视化
python benchmark_inference_speed.py # 推理速度测试
python generate_report.py           # 生成 Word 报告
python verify.py                    # 端到端验证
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
| 特征设计 | 16维（含3尺度SOC变化率） | 将时序预测转化为表格回归问题 |
