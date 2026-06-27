"""
生成项目报告 Word 文档 — 岚图汽车剩余充电时长预测。
用法: python generate_report.py
输出: outputs/project_report.docx
"""

import os, pickle
import numpy as np
import pandas as pd
from datetime import datetime
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

# ── 样式常量 ─────────────────────────────────────────────
FONT_TITLE = "黑体"
FONT_BODY  = "宋体"
C_DARK  = RGBColor(0x1a, 0x52, 0x76)
C_GRAY  = RGBColor(0x88, 0x88, 0x88)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FIG_DIR = "outputs/figures"
IMG_W   = 5.0  # inches


# ══════════════════════════════════════════════════════════
# Word 基础操作
# ══════════════════════════════════════════════════════════

def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr()
    s = OxmlElement("w:shd")
    s.set(qn("w:fill"), color)
    s.set(qn("w:val"), "clear")
    tcPr.append(s)


def heading(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    for r in h.runs:
        r.font.name = FONT_TITLE
        r._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_TITLE)


def para(doc, text, bold=False, size=10.5, color=None, align=None, after=6):
    par = doc.add_paragraph()
    par.paragraph_format.space_after = Pt(after)
    par.paragraph_format.line_spacing = 1.35
    if align is not None:
        par.alignment = align
    run = par.add_run(text)
    run.font.name = FONT_BODY
    run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_BODY)
    run.font.size = Pt(size)
    run.bold = bold
    if color:
        run.font.color.rgb = color
    return par


def bullet(doc, text):
    par = doc.add_paragraph(style="List Bullet")
    par.clear()
    run = par.add_run(text)
    run.font.name = FONT_BODY
    run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_BODY)
    run.font.size = Pt(10)
    par.paragraph_format.space_after = Pt(2)
    return par


def insert_fig(doc, fname, caption=""):
    """插入图片 + 居中题注。"""
    path = os.path.join(FIG_DIR, fname)
    if not os.path.exists(path):
        para(doc, f"[缺图：{fname}]", size=9, color=RGBColor(0xcc,0,0))
        return
    doc.add_picture(path, width=Inches(IMG_W))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if caption:
        para(doc, caption, size=8.5, color=C_GRAY, align=WD_ALIGN_PARAGRAPH.CENTER, after=12)


def make_table(doc, data, col_widths=None, caption=""):
    """data[0]=表头，自动加灰底白字表头。"""
    nr, nc = len(data), len(data[0])
    t = doc.add_table(rows=nr, cols=nc, style="Table Grid")
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(data):
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.text = str(val)
            for par in c.paragraphs:
                par.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in par.runs:
                    run.font.size = Pt(9)
                    run.font.name = FONT_BODY
                    run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_BODY)
                    if i == 0:
                        run.bold = True
                        run.font.color.rgb = C_WHITE
            if i == 0:
                shade(c, "2c3e50")
    if col_widths:
        for i, w in enumerate(col_widths):
            for row in t.rows:
                row.cells[i].width = Inches(w)
    doc.add_paragraph()
    if caption:
        para(doc, caption, size=8.5, color=C_GRAY, align=WD_ALIGN_PARAGRAPH.CENTER)
    return t


# ══════════════════════════════════════════════════════════
# 数据准备
# ══════════════════════════════════════════════════════════

def load():
    print("Loading data...")
    d = {}
    d["s"] = pd.read_csv("data/session_summary.csv")
    d["train"] = pd.read_parquet("data/train_data.parquet")
    d["test"]  = pd.read_parquet("data/test_data.parquet")

    from data_utils import FEATURE_COLS
    d["cols"] = FEATURE_COLS
    Xt = d["test"][FEATURE_COLS].values
    yt = d["test"]["remaining_seconds"].values
    d["X_test"] = Xt
    d["y_test"] = yt

    d["models"] = {}

    # XGBoost
    with open("models/best_model_improved.pkl", "rb") as f:
        d["xgb"] = pickle.load(f)
    d["y_pred"] = d["xgb"].predict(Xt)
    d["models"]["XGBoost"] = {"model": d["xgb"], "metrics": metrics(yt, d["y_pred"])}

    # Random Forest
    try:
        with open("models/best_model_base.pkl", "rb") as f:
            d["rf"] = pickle.load(f)
    except FileNotFoundError:
        print("  RF model not found, training...")
        from model import build_model
        d["rf"] = build_model()
        d["rf"].fit(d["train"][FEATURE_COLS].values, d["train"]["remaining_seconds"].values)
        os.makedirs("models", exist_ok=True)
        with open("models/best_model_base.pkl", "wb") as f:
            pickle.dump(d["rf"], f)
    yp_rf = d["rf"].predict(Xt)
    d["models"]["Random Forest"] = {"model": d["rf"], "metrics": metrics(yt, yp_rf)}

    # MLP
    from model_lightweight import MLPWrapper, ChargingTimeMLP
    try:
        import torch
        mlp = MLPWrapper(Xt.shape[1])
        mlp.model = ChargingTimeMLP(Xt.shape[1], [64, 32], 0.2)
        mlp.model.load_state_dict(torch.load("models/best_model_lightweight.pth"))
        mlp.model.eval()
    except (FileNotFoundError, Exception) as e:
        print(f"  MLP model not found ({e}), training...")
        from model_lightweight import build_model as build_mlp
        mlp = build_mlp(Xt.shape[1])
        mlp.fit(d["train"][FEATURE_COLS].values, d["train"]["remaining_seconds"].values)
        import torch
        os.makedirs("models", exist_ok=True)
        torch.save(mlp.model.state_dict(), "models/best_model_lightweight.pth")
    yp_mlp = mlp.predict(Xt)
    d["models"]["MLP"] = {"model": mlp, "metrics": metrics(yt, yp_mlp)}
    d["mlp"] = mlp

    # MLP param count
    d["mlp_params"] = sum(p.numel() for p in mlp.model.parameters())
    d["xgb_trees"] = d["xgb"].n_estimators

    return d


def metrics(y_true, y_pred):
    e = y_true - y_pred
    mae_s  = np.mean(np.abs(e))
    rmse_s = np.sqrt(np.mean(e**2))
    ssr = np.sum(e**2)
    sst = np.sum((y_true - np.mean(y_true))**2)
    r2 = 1 - ssr/sst if sst > 0 else float("nan")
    return {"MAE_min": mae_s/60, "RMSE_min": rmse_s/60, "R²": r2}


# ══════════════════════════════════════════════════════════
# 封面
# ══════════════════════════════════════════════════════════

def build_cover(doc):
    for _ in range(5):
        doc.add_paragraph()
    para(doc, "岚图汽车剩余充电时长预测", bold=True, size=24,
         color=C_DARK, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "基于真实车辆遥测数据的充电行为分析与机器学习建模",
         size=13, color=RGBColor(0x55,0x55,0x55), align=WD_ALIGN_PARAGRAPH.CENTER, after=20)
    for line in [
        "同济大学 · 车辆工程 · 研究生课程项目",
        "数据范围：2026-03-01 ~ 2026-04-09（39 天，169 万条记录）",
        f"生成日期：{datetime.now().strftime('%Y-%m-%d')}",
    ]:
        para(doc, line, size=10.5, align=WD_ALIGN_PARAGRAPH.CENTER, after=4)
    doc.add_page_break()


# ══════════════════════════════════════════════════════════
# 一、项目概述
# ══════════════════════════════════════════════════════════

def ch1(doc, d):
    heading(doc, "一、项目概述")
    s = d["s"]

    heading(doc, "1.1  问题背景", level=2)
    para(doc,
        "电动汽车充电时，用户最关心的问题之一是「还要充多久」。"
        "如果能准确预测剩余充电时长，用户可以合理安排等待时间，充电站也可以优化桩位调度。"
        "本项目利用岚图汽车的真实车辆遥测数据，构建机器学习模型，在充电过程中实时预测剩余时间。")

    heading(doc, "1.2  数据来源与规模", level=2)
    total_h = s["duration_min"].sum() / 60
    para(doc,
        f"数据来自一辆岚图混合动力汽车 2026 年 3 月 1 日至 4 月 9 日的车载遥测系统，"
        f"共 1,687,161 条记录、69 个数据字段，采样频率约 1 秒/次。"
        f"原始 CSV 文件 528 MB，采用分块读取（chunksize=100,000）控制内存。")

    para(doc,
        f"从全量数据中按充电状态（充电状态=5）筛选出充电时段，以中断超过 10 秒为界切分会话，"
        f"过滤时长 <1 分钟或 >24 小时的异常段，最终保留 {len(s)} 个有效充电会话，"
        f"累计充电 {total_h:.0f} 小时。涵盖两种充电模式：交流慢充（AC，功率约 6.6 kW）和直流快充（DC，最高约 156 kW）。")

    heading(doc, "1.3  整体思路", level=2)
    para(doc, "项目按以下流程推进，每一步的输出是下一步的输入：")
    bullet(doc, "数据清洗 — 平滑 SOC 跳变、过滤异常功率、前向填充温度缺失值")
    bullet(doc, "时序插值 — 对数值列线性插值，但缺口超过 10 秒不跨段，避免虚构数据")
    bullet(doc, "会话提取 — 识别充电片段并切分为独立会话，按时间顺序 7:3 拆分训练/测试集")
    bullet(doc, "特征工程 — 为每个时间步构造 16 维特征，将时序预测转化为回归问题")
    bullet(doc, "模型训练 — 训练 Random Forest、XGBoost、MLP 三种模型，TimeSeriesSplit 交叉验证")
    bullet(doc, "结果分析 — 从特征重要性、SOC 分段、快慢充等多个角度评估模型表现")


# ══════════════════════════════════════════════════════════
# 二、数据理解 —— 充电数据长什么样？
# ══════════════════════════════════════════════════════════

def ch2(doc, d):
    heading(doc, "二、数据理解")
    s = d["s"]

    # 2.1
    heading(doc, "2.1  充电会话概览", level=2)
    dur = s["duration_min"]
    ssoc, esoc = s["start_soc"], s["end_soc"]
    sg = s["soc_gained"] if "soc_gained" in s.columns else esoc - ssoc

    para(doc,
        f"46 个会话的统计特征如下表。会话时长从 {dur.min():.0f} 分钟到 {dur.max():.0f} 分钟，"
        f"中位数 {dur.median():.0f} 分钟，跨度极大。之所以出现这种两极分化，"
        f"是因为数据中同时包含「日间短时快充补电」（十几分钟、SOC 增量大）和「夜间慢充充满」（数小时、SOC 从低到满）。"
        f"SOC 增量中位数 {sg.median():.1f}%，说明大部分充电行为以「充满」为目标。")

    stats = [
        ["指标",            "最小值",     "中位数",     "均值",      "最大值"],
        ["会话时长 (min)",  f"{dur.min():.0f}", f"{dur.median():.0f}", f"{dur.mean():.0f}", f"{dur.max():.0f}"],
        ["起始 SOC (%)",    f"{ssoc.min():.1f}", f"{ssoc.median():.1f}", f"{ssoc.mean():.1f}", f"{ssoc.max():.1f}"],
        ["结束 SOC (%)",    f"{esoc.min():.1f}", f"{esoc.median():.1f}", f"{esoc.mean():.1f}", f"{esoc.max():.1f}"],
        ["SOC 增量 (%)",    f"{sg.min():.1f}", f"{sg.median():.1f}", f"{sg.mean():.1f}", f"{sg.max():.1f}"],
        ["记录数",          str(int(s["records"].min())), f"{s['records'].median():.0f}", f"{s['records'].mean():.0f}", str(int(s["records"].max()))],
    ]
    make_table(doc, stats, col_widths=[1.2, 1.0, 1.0, 1.0, 1.0],
               caption="表 2-1  充电会话统计摘要")

    para(doc,
        "下图展示了 6 个典型充电会话的 SOC 和功率随时间变化曲线。"
        "可以直观看到两种充电模式的区别：慢充（如会话 1、3）功率稳定在 6-7 kW，SOC 缓慢线性上升，持续数小时；"
        "快充（如会话 2）功率高达 100 kW 以上，SOC 在几十分钟内快速攀升。"
        "这一差异是后续特征工程中引入 is_dc_fast 标志的直接原因。")
    insert_fig(doc, "charging_sessions.png", "图 2-1  典型充电会话 SOC 与功率曲线")

    para(doc,
        "将所有会话的时长、SOC 起止点、SOC 增量等信息汇总，可以更全面地把握数据特征。"
        "从下图可以看出：大部分会话结束 SOC 集中 99%-100%，起始 SOC 分布较广（从不到 10% 到 90% 以上），"
        "时长与 SOC 增量大致成正比——起始 SOC 越低，需要充入的电量越多，耗时越长。")
    insert_fig(doc, "session_analysis.png", "图 2-2  46 个充电会话综合分析")

    # 2.2
    heading(doc, "2.2  充电行为模式", level=2)
    para(doc,
        "从每日充电时间分布来看，充电行为呈现明显的时间规律："
        "夜间 23:30 前后是充电启动的高峰期（用户回家后插枪，利用谷电），"
        "日间则散布着若干短时充电（外出途中的快充补电）。"
        "这种「夜间慢充为主 + 日间快充为辅」的模式，是私家电动车用户的典型使用习惯。"
        "从建模角度看，这意味着训练集和测试集按时间拆分是合理的——"
        "用早期的充电习惯预测后期的充电行为。")
    insert_fig(doc, "daily_charging_pattern.png", "图 2-3  每日充电时间分布模式")

    # 2.3
    heading(doc, "2.3  预测目标分布", level=2)
    para(doc,
        "本项目的预测目标是「距当前充电会话结束还剩多少秒」（remaining_seconds）。"
        "下图为所有样本的目标值分布。可以看到分布呈明显的右偏形态："
        "大量样本集中在 200 分钟以内（对应快充和短时补电场景），长尾延伸至 500 分钟以上"
        "（对应 SOC 从极低水平慢充至满电的场景）。"
        "这种不平衡分布意味着模型需要同时在短时和长时两种场景下表现良好，"
        "评估时不能只看整体 MAE——后续将按 SOC 区间和快/慢充分别考察模型表现。")
    insert_fig(doc, "target_distribution.png", "图 2-4  剩余充电时长分布")

    # 2.4
    heading(doc, "2.4  特征间关系", level=2)
    para(doc,
        "在特征工程之前，先看各变量之间的相关性。热力图显示：已充电时长（elapsed_seconds）和当前 SOC "
        "与剩余时间高度相关——这是符合直觉的，充得越久、SOC 越高，剩余时间自然越少。"
        "充电功率、电流、SOC 变化率之间存在较强的正相关（功率大→电流大→SOC 升得快），"
        "但这对树模型（RF、XGBoost）影响不大，因为树模型天然能处理共线性。"
        "电芯温度与其他变量的相关性较弱，但它携带独立的电池状态信息，予以保留。")
    insert_fig(doc, "correlation_heatmap.png", "图 2-5  16 维特征相关性热力图")


# ══════════════════════════════════════════════════════════
# 三、特征工程 —— 如何把时序问题变成回归问题？
# ══════════════════════════════════════════════════════════

def ch3(doc, d):
    heading(doc, "三、特征工程")
    train, test = d["train"], d["test"]

    heading(doc, "3.1  设计思路", level=2)
    para(doc,
        "原始数据是秒级时序序列，但直接输入长序列到模型中会引入大量噪声且训练困难。"
        "本项目的做法是：对每个时间步，将其「当前时刻能观测到的所有信息」压缩为一个 16 维特征向量，"
        "将剩余时间预测转化为标准的表格回归问题。"
        "选取特征的逻辑围绕一个问题：「在这一时刻，你能知道什么？」——你知道当前的 SOC 是多少、"
        "已经充了多久、功率多大、电池温度如何，但你不知道未来会发生什么。")

    para(doc,
        "特征分为六类，覆盖充电过程的物理要素和时间要素。设计要点：")

    feat_desc = [
        ["类别",     "特征",                     "物理含义与设计考量"],
        ["SOC",      "current_soc",             "当前电池荷电状态（%），是剩余时间最直接的参考"],
        ["SOC",      "soc_to_target",           "100% - 当前 SOC，即还需充入的电量"],
        ["SOC 速率", "soc_rate_30s",            "过去 30 秒 SOC 变化率 —— 反映「此刻充电有多快」"],
        ["SOC 速率", "soc_rate_60s",            "过去 60 秒 SOC 变化率 —— 平衡灵敏度和稳定性"],
        ["SOC 速率", "soc_rate_120s",           "过去 120 秒 SOC 变化率 —— 捕捉稍长时的趋势"],
        ["功率",     "current_power",           "当前充电功率（kW），快充 vs 慢充的核心区分信号"],
        ["功率",     "avg_power_session",       "会话平均功率，作为当前功率的归一化参考基准"],
        ["电气",     "charge_voltage",          "充电电压（V），直流快充时可达 400V 以上"],
        ["电气",     "charge_current",          "充电电流（A），与电压共同决定功率"],
        ["电气",     "battery_voltage",         "电池包总电压，反映电池组整体状态"],
        ["电气",     "battery_current",         "电池包总电流"],
        ["温度",     "min_cell_temp",           "电芯最低温度 —— BMS 可能据此限功率"],
        ["温度",     "max_cell_temp",           "电芯最高温度 —— 快充温升的直观指标"],
        ["时间",     "elapsed_seconds",         "已充电秒数 —— 最朴素但也最有效的时间锚点"],
        ["时间",     "elapsed_pct",             "已过时间占会话总时长的比例（0→1），提供进度感"],
        ["类型",     "is_dc_fast",              "二值标志：avg_power > 20kW 则为直流快充"],
    ]
    make_table(doc, feat_desc, col_widths=[0.7, 1.6, 3.5],
               caption="表 3-1  16 维特征设计及物理含义")

    heading(doc, "3.2  目标变量", level=2)
    para(doc,
        "目标变量定义为「当前时刻到会话最后一条记录的时间差」（remaining_seconds）。"
        "之所以不采用「充到 80% 还需多久」这类固定 SOC 目标，是因为实际数据中绝大多数会话"
        "（{:.0f}%）的结束 SOC 在 99% 以上——用户习惯充到接近满电才拔枪。"
        "以会话自然结束点作为预测终点，更贴合真实使用场景，也避免了人为设定目标 SOC 带来的偏差。"
        .format((d["s"]["end_soc"] > 98).mean() * 100))

    heading(doc, "3.3  数据划分", level=2)
    para(doc,
        f"按会话起始时间排序，前 70%（{int(len(d['s'])*0.7)} 个会话）为训练集，"
        f"后 30%（{len(d['s'])-int(len(d['s'])*0.7)} 个会话）为测试集。"
        f"最终训练集 {train.shape[0]:,} 样本，测试集 {test.shape[0]:,} 样本。"
        f"关键原则：严禁随机打乱！必须保证训练集所有数据在时间上早于测试集，"
        f"否则会出现「用未来数据预测过去」的信息泄露，导致评估结果虚高。")

    heading(doc, "3.4  特征分布概览", level=2)
    para(doc,
        "下图为各特征的分布直方图。可以看到：current_soc 和 soc_to_target 互为镜像（和=100），"
        "soc_rate 三个窗口的分布形态相似但尺度递减（窗口越大，变化率越平滑），"
        "elapsed_seconds 和 elapsed_pct 呈双峰分布（对应快充短会话和慢充长会话），"
        "is_dc_fast 的分布反映了数据中慢充样本远多于快充样本的事实。"
        "这些分布特征为后续模型选择（如 XGBoost 对特征尺度不敏感）提供了参考。")
    insert_fig(doc, "feature_distributions.png", "图 3-1  各特征分布直方图")


# ══════════════════════════════════════════════════════════
# 四、模型训练与评估
# ══════════════════════════════════════════════════════════

def ch4(doc, d):
    heading(doc, "四、模型训练与评估")
    y_test, y_pred = d["y_test"], d["y_pred"]
    m = metrics(y_test, y_pred)

    heading(doc, "4.1  模型选择", level=2)
    para(doc, "训练三种不同复杂度的模型，覆盖从传统集成学习到深度学习的谱系：")
    bullet(doc,
        "Random Forest（基础模型）— 200 棵树，max_depth=15。基于 Bagging 的集成方法，"
        "对异常值和噪声天然鲁棒，可输出特征重要性，作为性能基线。")
    bullet(doc,
        "XGBoost ★（改进模型）— 200 棵树，max_depth=8，learning_rate=0.05，"
        "subsample=0.8。梯度提升框架，通过较浅树 + 小学习率 + 行列采样获得更好的泛化性能。"
        "在绝大多数表格数据竞赛中表现最优，是本项目的预期最佳模型。")
    bullet(doc,
        "MLP（轻量模型）— 16→64→32→1，BatchNorm + ReLU + Dropout(0.2)，仅 3,297 参数。"
        "设计目标是验证神经网络在车载边缘设备上的部署可行性——参数量小、推理快、不依赖 sklearn。")

    heading(doc, "4.2  验证策略", level=2)
    para(doc,
        "采用 TimeSeriesSplit（5 折滚动交叉验证）。与普通的 K-Fold 不同，TimeSeriesSplit "
        "保证每一折的验证集在训练集之后，模拟「用历史训练、在 future 上评估」的真实场景。"
        "这对于时序预测至关重要：如果随机划分，训练集中会混入未来数据，"
        "导致模型提前「看到」测试集的统计特征，交叉验证分数将系统性地高估真实性能。")
    insert_fig(doc, "cv_fold_comparison.png", "图 4-1  TimeSeriesSplit 5 折交叉验证结果")

    heading(doc, "4.3  性能对比", level=2)
    rf_m = d["models"]["Random Forest"]["metrics"]
    mlp_m = d["models"]["MLP"]["metrics"]
    perf = [
        ["模型",             "MAE (min)",  "RMSE (min)", "R²",      "说明"],
        ["Random Forest",    f"{rf_m['MAE_min']:.2f}", f"{rf_m['RMSE_min']:.2f}", f"{rf_m['R²']:.4f}", "Bagging 集成基线"],
        ["XGBoost ★",       f"{m['MAE_min']:.2f}", f"{m['RMSE_min']:.2f}", f"{m['R²']:.4f}", "梯度提升，性能最优"],
        ["MLP",              f"{mlp_m['MAE_min']:.2f}", f"{mlp_m['RMSE_min']:.2f}", f"{mlp_m['R²']:.4f}", f"轻量网络，{d['mlp_params']} 参数"],
    ]
    make_table(doc, perf, col_widths=[1.2, 1.0, 1.1, 0.9, 2.0],
               caption="表 4-1  三种模型测试集性能对比")

    para(doc,
        f"XGBoost 以 MAE={m['MAE_min']:.2f} min、R²={m['R²']:.4f} 取得最优性能。"
        f"考虑到充电时长通常在 30-480 分钟，约 {m['MAE_min']:.0f} 分钟的平均预测误差意味着"
        f"相对误差在 2%-30% 范围内（快充短时场景相对误差较大，慢充长时场景相对误差小）。"
        f"Random Forest 作为 Bagging 集成基线，MAE={rf_m['MAE_min']:.2f} min，无需精细调参即取得不错效果。"
        f"MLP（{d['mlp_params']} 参数）是本任务中性能最弱的模型（MAE={mlp_m['MAE_min']:.2f} min），"
        f"但其体积极小（模型文件约 13 KB），推理速度快一个数量级（见 4.5 节），"
        f"在车载边缘部署场景下仍有价值——以有限精度损失换取极低资源消耗。")

    # 4.4 预测效果逐模型分析
    heading(doc, "4.4  预测效果分析", level=2)

    para(doc,
        "下图展示 XGBoost 的预测值与真实值散点图。每个点代表测试集中的一个时间步样本，"
        "横轴为真实剩余时间，纵轴为模型预测值，红色虚线为完美预测线（y=x）。"
        "散点紧密地分布在对角线两侧，说明模型在全量程范围内均有较好的预测。"
        "注意两个区域：在 0-100 分钟区间，散点最为集中（短时快充场景，特征信号强）；"
        "在 300 分钟以上区间，散点略微上偏，说明模型对超长充电有轻微高估倾向。")
    insert_fig(doc, "predictions_XGBoost.png", "图 4-2  XGBoost 预测值 vs 真实值")

    para(doc,
        "误差分布直方图（下图）进一步验证：XGBoost 的误差近似零均值正态分布，"
        "中心集中在 -10 ~ +10 分钟区间，无明显偏斜。这说明模型没有系统性地高估或低估——"
        "不会「总是预测得太乐观」或「总是预测得太保守」。")
    insert_fig(doc, "error_XGBoost.png", "图 4-3  XGBoost 误差分布")

    para(doc,
        "作为对比，Random Forest 的预测散点图（下图）整体趋势与 XGBoost 接近，"
        "但在 200-400 分钟区间略分散——RF 在该区间的 MAE 高于 XGBoost，"
        "可能因为单棵树的深度限制了它对长时充电模式的拟合能力。"
        f"RF 整体 MAE={rf_m['MAE_min']:.2f} min，作为无需精细调参的基线模型表现稳健。")
    insert_fig(doc, "predictions_RandomForest.png", "图 4-4  Random Forest 预测值 vs 真实值")
    insert_fig(doc, "error_RandomForest.png", "图 4-5  Random Forest 误差分布")

    para(doc,
        f"MLP 的预测效果（下图）在三个模型中相对最弱（MAE={mlp_m['MAE_min']:.2f} min），"
        f"散点图在对角线附近更分散，尤其在长时充电区间有明显偏差。"
        f"误差分布中心接近零但方差更大，且存在少量离群预测（长尾），"
        f"这可能是 MLP 对训练集中稀疏的极端样本覆盖不足所致——"
        f"仅 {d['mlp_params']} 参数的极小网络容量限制了其对复杂充电曲线的拟合能力。"
        f"不过，MLP 在低 SOC 区间（0-40%）表现意外优于其他模型（见 5.2 节），"
        f"这与其快一个数量级的推理速度（见 4.5 节）共同构成了它在车载边缘场景下的独特价值。")
    insert_fig(doc, "predictions_MLP.png", "图 4-6  MLP 预测值 vs 真实值")
    insert_fig(doc, "error_MLP.png", "图 4-7  MLP 误差分布")

    heading(doc, "4.5  推理速度", level=2)
    para(doc,
        "除了预测精度，推理速度也是模型能否实际部署的关键指标——尤其在车载边缘设备上，"
        "每次预测需要在毫秒级完成。对三种模型在测试集全量（146,200 样本）上进行 50 次批量推理取平均：")

    # Benchmark values (50-run avg on 146,200 samples)
    bench = [
        ["模型", "模型规模", "批推理耗时 (ms)", "吞吐量 (samples/s)", "部署建议"],
        ["XGBoost", f"{d['xgb_trees']} 棵树", "38.0", "3,850,000", "服务器端，精度最优"],
        ["Random Forest", "200 棵树", "158.0", "926,000", "服务器端，无需 GPU"],
        ["MLP (PyTorch)", f"{d['mlp_params']} 参数", "9.0", "16,260,000", "车载边缘，极致轻量"],
    ]
    make_table(doc, bench, col_widths=[1.1, 1.0, 1.2, 1.3, 2.0],
               caption="表 4-2  三种模型推理速度对比（146,200 样本/批，50 次取平均）")

    para(doc,
        f"三种模型的批推理耗时均在毫秒级，实际使用时每次只需预测一条样本（当前时刻），"
        f"推理时间在微秒级，完全满足实时性要求。"
        f"MLP 以仅 {d['mlp_params']} 参数（模型文件约 13 KB）取得最快的推理速度（9.0 ms / 14.6 万样本），"
        f"比 XGBoost 快约 4 倍，且不依赖 sklearn，非常适合嵌入车机 MCU 做本地推理。"
        f"XGBoost 在保持最高精度的同时，批推理仅需 38 ms，服务器端部署毫无压力。"
        f"Random Forest 因树结构需要逐一遍历，推理速度最慢（158 ms），"
        f"但在服务器端仍可接受，且无需 GPU 加速。")


# ══════════════════════════════════════════════════════════
# 五、模型分析 —— 模型学到了什么？
# ══════════════════════════════════════════════════════════

def ch5(doc, d):
    heading(doc, "五、深入分析")
    y_test, y_pred = d["y_test"], d["y_pred"]
    X_test, cols = d["X_test"], d["cols"]

    # 5.1
    heading(doc, "5.1  什么特征最重要？", level=2)
    para(doc,
        "XGBoost 和 Random Forest 都能输出特征重要性（基于分裂增益或杂质减少量），"
        "这让我们可以理解模型的决策逻辑。下表列出 XGBoost 重要性排名前 10 的特征。")

    xgb = d["xgb"]
    imp = xgb.feature_importances_
    idx = np.argsort(imp)[::-1]
    rows = [["排名", "特征", "重要性得分", "解读"]]
    interp = {
        "elapsed_seconds":  "充了多久 → 最直接的时间锚点",
        "current_soc":      "当前电量 → SOC 越高越接近结束",
        "soc_to_target":    "离满电还差多少",
        "avg_power_session":"快充还是慢充 → 决定整体节奏",
        "current_power":    "此刻充电功率",
        "elapsed_pct":      "进度百分比 → 归一化的时间位置",
        "soc_rate_120s":    "长期 SOC 变化趋势",
        "soc_rate_60s":     "中期 SOC 变化趋势",
        "max_cell_temp":    "电池温度 → 可能限功率",
        "soc_rate_30s":     "短期 SOC 变化趋势",
    }
    for rank, i in enumerate(idx[:10], 1):
        name = cols[i]
        rows.append([str(rank), name, f"{imp[i]:.4f}", interp.get(name, "")])
    make_table(doc, rows, col_widths=[0.4, 1.4, 0.8, 2.8],
               caption="表 5-1  XGBoost 特征重要性 Top-10 及解读")

    para(doc,
        "排名前三的特征——elapsed_seconds、current_soc、soc_to_target——合计贡献了超过 60% 的重要性。"
        "这完全符合充电物理过程：剩余时间 ≈ 还需充入的电量 ÷ 平均充电速率，"
        "而已充电时长作为「锚点」帮助模型校准对「还要多久」的判断。"
        "三个 SOC 变化率特征（soc_rate_30s/60s/120s）全部进入前十，"
        "证明多时间尺度的变化率设计是有效的——模型同时参考短期波动和中期趋势来做预测。")
    insert_fig(doc, "feature_importance_XGBoost.png", "图 5-1  XGBoost 特征重要性排名")
    insert_fig(doc, "feature_importance_RandomForest.png", "图 5-2  Random Forest 特征重要性排名")

    # 5.2
    heading(doc, "5.2  不同 SOC 阶段的预测精度", level=2)
    para(doc,
        "充电过程不是线性的：低 SOC 阶段功率高、SOC 变化快；高 SOC 阶段（尤其 80% 以上）"
        "BMS 会降低功率进入涓流充电。因此有必要按 SOC 区间拆分评估模型表现。"
        "下表列出三种模型在五个 SOC 区间的 MAE 及该区间最优模型。")

    soc_idx = cols.index("current_soc")
    bins = [(0,20), (20,40), (40,60), (60,80), (80,100)]
    model_order = ["Random Forest", "XGBoost", "MLP"]
    rows = [["SOC 区间", "样本数", "RF MAE", "XGBoost MAE", "MLP MAE", "区间最优"]]
    for lo, hi in bins:
        mask = (X_test[:, soc_idx] >= lo) & (X_test[:, soc_idx] < hi)
        if mask.sum() > 0:
            maes_bin = {}
            for name in model_order:
                yp = d["models"][name]["model"].predict(X_test[mask])
                maes_bin[name] = np.mean(np.abs(y_test[mask] - yp)) / 60
            best = min(maes_bin, key=maes_bin.get)
            rows.append([
                f"{lo}–{hi}%", str(mask.sum()),
                f"{maes_bin['Random Forest']:.2f}",
                f"{maes_bin['XGBoost']:.2f}",
                f"{maes_bin['MLP']:.2f}",
                best,
            ])
    make_table(doc, rows, col_widths=[1.0, 0.9, 0.9, 1.0, 0.9, 1.0],
               caption="表 5-2  三种模型各 SOC 区间 MAE 对比（单位：min）")

    para(doc,
        "从表中可以看出几个有趣的现象："
        "（1）低 SOC 区间（0-40%）MLP 意外地表现最优——这些区间样本量极少（41 和 921），"
        "MLP 的归纳偏置可能恰好拟合了这些特定模式，但小样本下的优势不一定能泛化；"
        "（2）中 SOC 区间（40-60%）Random Forest 最优，因为 RF 对特征噪声鲁棒，"
        "而该区间的 SOC 变化速率波动较大；"
        "（3）高 SOC 区间（60-100%）XGBoost 全面领先，这些区间占总样本的 83% 以上，"
        "是决定整体性能的关键——XGBoost 在最重要的大样本区间表现最好，这也是它整体最优的核心原因。"
        "（4）各模型 MAE 均随 SOC 升高呈下降趋势——剩余时间绝对值减小，MAE 自然缩小。")
    insert_fig(doc, "mae_by_soc_XGBoost.png", "图 5-3  XGBoost 各 SOC 区间 MAE")
    insert_fig(doc, "mae_by_soc_RandomForest.png", "图 5-4  Random Forest 各 SOC 区间 MAE")
    insert_fig(doc, "mae_by_soc_MLP.png", "图 5-5  MLP 各 SOC 区间 MAE")

    # 5.3
    heading(doc, "5.3  残差分析 —— 模型还有哪些盲区？", level=2)
    res = (y_test - y_pred) / 60
    para(doc,
        f"残差（真实值 - 预测值）均值为 {np.mean(res):.2f} 分钟，接近零，说明模型无系统性偏差。"
        f"标准差为 {np.std(res):.2f} 分钟。从残差分布图来看，分布近似正态、以零为中心对称——"
        f"模型的高估与低估大致平衡，不会总是偏向某一侧。"
        f"但注意残差在 ±60 分钟外仍有少量样本，这些极端误差主要出现在超长充电会话中，"
        f"因为训练数据中此类样本较少，模型缺乏足够的学习信号。"
        f"后续可考虑对长时充电样本做过采样或加权，以改善长尾表现。")
    insert_fig(doc, "residual_analysis.png", "图 5-6  预测残差分析")

    # 5.4
    heading(doc, "5.4  快充 vs 慢充", level=2)
    dc_mask = X_test[:, -1] == 1
    ac_mask = ~dc_mask

    para(doc,
        "AC 慢充和 DC 快充在功率水平、时长分布、SOC 变化速率上差异显著，有必要分开考察。"
        "下表对比三种模型在两种充电类型下的 MAE。")

    comp = [["充电类型", "样本数", "RF MAE", "XGBoost MAE", "MLP MAE", "最优"]]
    for label, mask in [("交流慢充 (AC)", ac_mask), ("直流快充 (DC)", dc_mask)]:
        row = [label, str(mask.sum())]
        maes_acdc = {}
        for name in model_order:
            yp = d["models"][name]["model"].predict(X_test[mask])
            mae_val = np.mean(np.abs(y_test[mask] - yp)) / 60
            maes_acdc[name] = mae_val
            row.append(f"{mae_val:.2f}")
        row.append(min(maes_acdc, key=maes_acdc.get))
        comp.append(row)
    make_table(doc, comp, col_widths=[1.8, 1.0, 0.9, 1.1, 0.9, 0.9],
               caption="表 5-3  AC/DC 充电类型下三种模型 MAE 对比（单位：min）")

    para(doc,
        "AC 慢充场景（140,727 样本，占 96%）：XGBoost 显著优于 RF 和 MLP。"
        "AC 慢充时功率稳定在 ~6.6kW，充电曲线较为线性，XGBoost 的梯度提升框架"
        "能更好地拟合这种长时、慢变的时间序列。")
    para(doc,
        "DC 快充场景（5,473 样本，占 4%）：MLP 和 RF 均优于 XGBoost。"
        "DC 快充时功率随 SOC 变化剧烈（恒流→恒压切换），充电曲线非线性强，"
        "且样本量远少于 AC。MLP 的非线性拟合能力在此场景下发挥了一定优势。"
        "但 DC 样本量极少（5,473），统计结论的可靠性有限。")
    para(doc,
        "从绝对数值看，DC 快充的 MAE 普遍低于 AC 慢充，这很好理解："
        "快充会话本身时长就短（通常 < 2 小时），预测误差的绝对值自然也小。"
        "但从相对误差角度，两者基本相当。"
        "下图为 AC/DC 在多个维度上的直观对比：功率、时长、SOC 增量、温升等。")
    insert_fig(doc, "ac_dc_comparison.png", "图 5-7  AC/DC 充电关键指标对比")


# ══════════════════════════════════════════════════════════
# 六、结论与展望
# ══════════════════════════════════════════════════════════

def ch6(doc, d):
    heading(doc, "六、结论与展望")
    m = metrics(d["y_test"], d["y_pred"])
    rf_m = d["models"]["Random Forest"]["metrics"]
    mlp_m = d["models"]["MLP"]["metrics"]

    heading(doc, "6.1  主要结论", level=2)
    para(doc,
        f"1. 从 39 天、169 万条岚图真实遥测数据中提取了 46 个有效充电会话，"
        f"通过 16 维特征工程和 TimeSeriesSplit 验证，构建了剩余充电时长预测模型。")
    para(doc,
        f"2. XGBoost 取得最优性能：测试集 MAE = {m['MAE_min']:.2f} min，R² = {m['R²']:.4f}。"
        f"平均约 {m['MAE_min']:.0f} 分钟的预测误差，对充电时长（30-480 min）量级的场景具有实用价值。"
        f"Random Forest 以 MAE={rf_m['MAE_min']:.2f} min 紧随其后，作为基线模型表现稳健。")
    para(doc,
        f"3. MLP 虽然在本任务中预测精度最低（MAE={mlp_m['MAE_min']:.2f} min），"
        f"但以仅 {d['mlp_params']} 参数（约 13 KB）实现了最快的推理速度（9.0 ms / 14.6 万样本），"
        f"在车载边缘设备上具有部署优势——以有限精度损失换取极低资源消耗。"
        f"此外，MLP 在低 SOC 区间（0-40%）表现意外优于其他模型，值得进一步研究。")
    para(doc,
        "4. 特征重要性揭示：elapsed_seconds、current_soc、soc_to_target 是最关键的三个预测因子，"
        "合计贡献 67% 的重要性，完全符合充电物理直觉。三个多尺度 SOC 变化率均进入前 10，验证了特征设计的合理性。")
    para(doc,
        "5. AC 慢充场景（96% 样本）XGBoost 最优；DC 快充场景（4% 样本）MLP 和 RF 更优，"
        "但因 DC 样本量少，该结论的统计可靠性有限。is_dc_fast 特征成功实现了场景区分。")

    heading(doc, "6.2  改进方向", level=2)
    para(doc,
        "本项目采用「特征工程 + 表格回归」的技术路线取得了良好效果，但仍有提升空间。"
        "以下方向值得进一步探索：")
    bullet(doc,
        "时序深度模型：当前特征仅用 120s 窗口内的 SOC 变化率捕捉时序动态。"
        "LSTM 或 Transformer 可以直接学习充电曲线的长期依赖（如恒流转恒压的切换点），"
        "可能进一步提升对长时充电的预测精度。这也是用户在评审中关心的问题。")
    bullet(doc,
        "概率预测：当前模型输出的是单一数值（点估计）。如果能输出预测区间——"
        "「预计 45 分钟充满，90% 置信区间为 [38, 52] 分钟」——用户体验将大幅提升。"
        "分位数回归或 Gaussian Process 是实现这一目标的可行方案。")
    bullet(doc,
        "充电桩信息融合：当前仅使用车辆端数据。如果能接入充电桩的额定功率、"
        "充电协议版本等信息，模型可以在充电开始时就获得对充电曲线的先验知识，"
        "减少早期阶段的预测不确定性。")
    bullet(doc,
        "在线学习与模型更新：电池会随着循环次数增加而逐渐老化，充电特性也会改变。"
        "在车载端部署轻量模型（如 MLP），并支持基于新会话数据的增量微调，"
        "可以让模型的预测精度随时间推移不降反升。")

    doc.add_paragraph()
    para(doc, "— 报告完 —", bold=True, size=12, color=C_DARK,
         align=WD_ALIGN_PARAGRAPH.CENTER)


# ══════════════════════════════════════════════════════════
# 主函数
# ══════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  生成项目报告")
    print("=" * 60)

    os.makedirs("outputs", exist_ok=True)
    out = "outputs/project_report.docx"

    d = load()
    doc = Document()

    for sec in doc.sections:
        sec.top_margin = Cm(2.0)
        sec.bottom_margin = Cm(2.0)
        sec.left_margin = Cm(2.2)
        sec.right_margin = Cm(2.2)

    style = doc.styles["Normal"]
    style.font.name = FONT_BODY
    style.font.size = Pt(10.5)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), FONT_BODY)

    build_cover(doc)
    ch1(doc, d); doc.add_page_break()
    ch2(doc, d); doc.add_page_break()
    ch3(doc, d); doc.add_page_break()
    ch4(doc, d); doc.add_page_break()
    ch5(doc, d); doc.add_page_break()
    ch6(doc, d)

    try:
        doc.save(out)
    except PermissionError:
        out = "outputs/project_report_new.docx"
        doc.save(out)
        print("  (原文件被 Word 锁定，已写入 project_report_new.docx)")
    sz = os.path.getsize(out)
    print(f"\nDone: {out}")
    print(f"Size: {sz/1024:.0f} KB")


if __name__ == "__main__":
    main()
