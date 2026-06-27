"""
生成详细项目报告 Word 文档 — 岚图汽车剩余充电时长预测。
用法: python generate_report.py
输出: outputs/project_report_detailed.docx
"""

import os, pickle, json
import numpy as np
import pandas as pd
from datetime import datetime
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

# ── 样式常量 ─────────────────────────────────────────────
FONT_TITLE = "黑体"
FONT_BODY = "宋体"
COLOR_PRIMARY = RGBColor(0x1a, 0x52, 0x76)
COLOR_ACCENT = RGBColor(0x29, 0x80, 0xb9)

IMG_WIDTH = 5.2  # inches，适合 A4 宽度


def set_cell_shading(cell, color):
    """给表格单元格加背景色。"""
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), color)
    shading.set(qn("w:val"), "clear")
    tcPr.append(shading)


def add_heading(doc, text, level=1):
    """添加带字体的标题。"""
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.name = FONT_TITLE
        run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_TITLE)
    return h


def add_para(doc, text, font_name=FONT_BODY, size=10.5, bold=False, color=None,
             alignment=None, space_after=6):
    """添加段落。"""
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.5
    if alignment is not None:
        p.alignment = alignment
    run = p.add_run(text)
    run.font.name = font_name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_name)
    run.font.size = Pt(size)
    run.bold = bold
    if color:
        run.font.color.rgb = color
    return p


def add_figure(doc, path, caption_text="", width=IMG_WIDTH):
    """插入图片和题注。"""
    if os.path.exists(path):
        doc.add_picture(path, width=Inches(width))
        last_paragraph = doc.paragraphs[-1]
        last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if caption_text:
            add_para(doc, f"图：{caption_text}", size=9, color=RGBColor(0x88, 0x88, 0x88),
                     alignment=WD_ALIGN_PARAGRAPH.CENTER, space_after=12)


def make_table(doc, data, col_widths=None):
    """创建格式化表格。data = list of lists, 第一行为表头。"""
    rows = len(data)
    cols = len(data[0])
    table = doc.add_table(rows=rows, cols=cols, style="Table Grid")
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for i, row_data in enumerate(data):
        for j, cell_text in enumerate(row_data):
            cell = table.cell(i, j)
            cell.text = str(cell_text)
            # 字体
            for paragraph in cell.paragraphs:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in paragraph.runs:
                    run.font.size = Pt(9)
                    run.font.name = FONT_BODY
                    run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_BODY)
                    if i == 0:  # 表头
                        run.bold = True
                        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            if i == 0:
                set_cell_shading(cell, "2c3e50")

    # 列宽
    if col_widths:
        for i, w in enumerate(col_widths):
            for row in table.rows:
                row.cells[i].width = Inches(w)

    doc.add_paragraph()  # 表后空行
    return table


def add_table_caption(doc, text):
    add_para(doc, text, size=9, color=RGBColor(0x88, 0x88, 0x88), alignment=WD_ALIGN_PARAGRAPH.CENTER)


# ── 数据加载 ────────────────────────────────────────────

def load_data():
    print("Loading data...")
    data = {}

    data["summary"] = pd.read_csv("data/session_summary.csv")

    feat = pd.read_parquet("data/all_features.parquet")
    data["features"] = feat
    data["train"] = pd.read_parquet("data/train_data.parquet")
    data["test"] = pd.read_parquet("data/test_data.parquet")

    with open("models/best_model_improved.pkl", "rb") as f:
        data["model"] = pickle.load(f)

    from data_utils import FEATURE_COLS
    X_test = data["test"][FEATURE_COLS].values
    y_test = data["test"]["remaining_seconds"].values
    y_pred = data["model"].predict(X_test)
    data["y_test"] = y_test
    data["y_pred"] = y_pred
    data["X_test"] = X_test
    data["FEATURE_COLS"] = FEATURE_COLS

    print(f"  Sessions: {len(data['summary'])}, Features: {feat.shape}")
    return data


def compute_metrics(y_true, y_pred):
    err = y_true - y_pred
    mae_s = np.mean(np.abs(err))
    rmse_s = np.sqrt(np.mean(err ** 2))
    ss_res = np.sum(err ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"MAE_min": mae_s / 60, "RMSE_min": rmse_s / 60, "R²": r2}


# ── 各章节构建 ──────────────────────────────────────────

def build_cover(doc):
    """封面。"""
    for _ in range(6):
        doc.add_paragraph()
    add_para(doc, "岚图汽车剩余充电时长预测", font_name=FONT_TITLE, size=26,
             bold=True, color=COLOR_PRIMARY, alignment=WD_ALIGN_PARAGRAPH.CENTER)
    add_para(doc, "基于真实车辆遥测数据的充电行为分析与机器学习建模",
             size=14, color=RGBColor(0x55, 0x55, 0x55), alignment=WD_ALIGN_PARAGRAPH.CENTER)
    doc.add_paragraph()

    info_lines = [
        "项目来源：同济大学 · 车辆工程 · 研究生课程项目",
        "课程名称：第三期：数智化时代新能源汽车三电技术发展",
        "数据范围：2026-03-01 ~ 2026-04-09（39 天真实路采数据）",
        "数据规模：1,687,161 行 × 69 列",
        "建模目标：剩余充电时长预测（分钟级精度）",
        f"生成日期：{datetime.now().strftime('%Y-%m-%d')}",
    ]
    for line in info_lines:
        add_para(doc, line, size=11, alignment=WD_ALIGN_PARAGRAPH.CENTER, space_after=4)

    doc.add_page_break()


def build_chapter1(doc, data):
    add_heading(doc, "第一章  项目概述", level=1)
    add_heading(doc, "1.1  项目背景", level=2)
    add_para(doc,
        "随着新能源汽车的快速普及，充电体验成为影响用户满意度的关键因素。"
        "准确预测剩余充电时长，能够帮助用户合理规划出行时间，同时为充电站调度优化提供决策依据。"
        "本项目基于岚图汽车 39 天真实车辆遥测数据，构建机器学习模型预测充电剩余时间。"
    )

    add_heading(doc, "1.2  数据概况", level=2)
    s = data["summary"]
    total_hours = s["duration_min"].sum() / 60
    add_para(doc,
        f"原始数据集包含 1,687,161 条记录、69 个数据字段，覆盖 2026 年 3 月 1 日至 4 月 9 日共 39 天。"
        f"充电状态数据约 56.5 万条（占比 33%），从中提取出 {len(s)} 个有效充电会话，"
        f"累计充电时长 {total_hours:.0f} 小时（{total_hours/24:.1f} 天）。"
        f"充电类型包括交流慢充（AC，约 6.6 kW）和直流快充（DC，最高约 156 kW）。"
    )

    add_heading(doc, "1.3  技术路线", level=2)
    add_para(doc,
        "数据处理流程：分块读取 CSV → 数据清洗（SOC 跳变平滑、异常过滤、缺失填补）→ "
        "线性插值（缺口 >10s 不跨段）→ 充电会话提取（充电状态=5，中断>10s 切分会话）→ "
        "16 维特征工程 → 时间序列划分（7:3）→ 三模型训练与对比。"
    )
    add_para(doc,
        "三种模型：Random Forest（基础模型，可解释性强）、XGBoost（改进模型，性能最优）、"
        "MLP 神经网络（轻量模型，PyTorch 实现，3,297 参数）。"
        "评估指标：MAE（分钟）、RMSE、R²，采用 TimeSeriesSplit 5 折交叉验证。"
    )


def build_chapter2(doc, data):
    add_heading(doc, "第二章  探索性数据分析（EDA）", level=1)

    s = data["summary"]
    dur = s["duration_min"]
    start_soc = s["start_soc"]
    end_soc = s["end_soc"]
    sg = s["soc_gained"] if "soc_gained" in s.columns else end_soc - start_soc

    add_heading(doc, "2.1  充电会话统计", level=2)
    stats = [
        ["指标", "最小值", "中位数", "均值", "最大值"],
        ["会话时长(min)", f"{dur.min():.1f}", f"{dur.median():.1f}", f"{dur.mean():.1f}", f"{dur.max():.1f}"],
        ["起始 SOC(%)", f"{start_soc.min():.1f}", f"{start_soc.median():.1f}", f"{start_soc.mean():.1f}", f"{start_soc.max():.1f}"],
        ["结束 SOC(%)", f"{end_soc.min():.1f}", f"{end_soc.median():.1f}", f"{end_soc.mean():.1f}", f"{end_soc.max():.1f}"],
        ["SOC 增量(%)", f"{sg.min():.1f}", f"{sg.median():.1f}", f"{sg.mean():.1f}", f"{sg.max():.1f}"],
        ["记录数", str(int(s["records"].min())), f"{s['records'].median():.0f}", f"{s['records'].mean():.0f}", str(int(s["records"].max()))],
    ]
    make_table(doc, stats, col_widths=[1.2, 1.0, 1.0, 1.0, 1.0])
    add_table_caption(doc, "表 2-1：充电会话统计摘要")

    add_heading(doc, "2.2  充电功率分布", level=2)
    add_para(doc,
        "直流快充（DC）最大功率约 156 kW，SOC 较低时功率较高；随着 SOC 升高，"
        "BMS 逐渐降低充电功率以保护电池。交流慢充（AC）功率稳定在 6.6 kW 左右，波动很小。"
    )
    add_figure(doc, "outputs/figures/charging_sessions.png", "典型充电会话 SOC 与功率曲线")
    add_figure(doc, "outputs/figures/target_distribution.png", "剩余充电时长分布")

    add_heading(doc, "2.3  特征相关性", level=2)
    add_figure(doc, "outputs/figures/correlation_heatmap.png", "特征相关性热力图")


def build_chapter3(doc, data):
    add_heading(doc, "第三章  充电会话分析", level=1)

    s = data["summary"]
    sg = s["soc_gained"] if "soc_gained" in s.columns else s["end_soc"] - s["start_soc"]

    add_heading(doc, "3.1  会话筛选与划分", level=2)
    add_para(doc,
        f"原始数据共识别 49 个充电状态连续段，经过异常过滤（时长 < 1 分钟 或 > 24 小时）后，"
        f"保留 {len(s)} 个有效会话。按会话起始时间排序，前 70%（{int(len(s)*0.7)} 个）用于训练，"
        f"后 30%（{len(s) - int(len(s)*0.7)} 个）用于测试，严禁随机打乱以避免时序信息泄露。"
    )

    add_heading(doc, "3.2  快充与慢充", level=2)
    fast = s[s["duration_min"] < 120]
    slow = s[s["duration_min"] >= 120]
    add_para(doc,
        f"以 120 分钟为界区分快/慢充：快充会话 {len(fast)} 个（均长 {fast['duration_min'].mean():.0f} 分钟），"
        f"慢充会话 {len(slow)} 个（均长 {slow['duration_min'].mean():.0f} 分钟）。"
        f"快充起始 SOC 较低（均值 {fast['start_soc'].mean():.1f}%），SOC 增量较大（均值 {sg[fast.index].mean():.1f}%）；"
        f"慢充多为夜间补电，起始 SOC 较高（均值 {slow['start_soc'].mean():.1f}%）。"
    )

    add_heading(doc, "3.3  会话明细", level=2)
    headers = ["ID", "开始时间", "时长(min)", "起始SOC%", "结束SOC%", "SOC增量%", "记录数"]
    rows = [headers]
    for _, r in s.head(10).iterrows():
        sg_val = r.get("soc_gained", r["end_soc"] - r["start_soc"])
        rows.append([
            str(int(r["session_id"])),
            str(r["start_time"])[:16],
            f"{r['duration_min']:.0f}",
            f"{r['start_soc']:.1f}",
            f"{r['end_soc']:.1f}",
            f"{sg_val:.1f}",
            str(int(r["records"])),
        ])
    make_table(doc, rows, col_widths=[0.4, 1.6, 0.8, 0.8, 0.8, 0.8, 0.7])
    add_table_caption(doc, "表 3-1：前 10 个充电会话明细")

    add_figure(doc, "outputs/figures/session_analysis.png", "充电会话综合分析")
    add_figure(doc, "outputs/figures/daily_charging_pattern.png", "每日充电模式")


def build_chapter4(doc, data):
    add_heading(doc, "第四章  特征工程", level=1)

    add_heading(doc, "4.1  特征设计（16 维）", level=2)
    feature_desc = [
        ["类别", "特征名", "说明"],
        ["SOC 相关", "current_soc", "当前 SOC 值（%）"],
        ["SOC 相关", "soc_to_target", "距会话终点 SOC 的差值"],
        ["SOC 变化率", "soc_rate_30s", "过去 30 秒 SOC 变化速率"],
        ["SOC 变化率", "soc_rate_60s", "过去 60 秒 SOC 变化速率"],
        ["SOC 变化率", "soc_rate_120s", "过去 120 秒 SOC 变化速率"],
        ["充电功率", "current_power", "当前充电功率（kW）"],
        ["充电功率", "avg_power_session", "会话平均充电功率"],
        ["电压/电流", "charge_voltage", "充电电压（V）"],
        ["电压/电流", "charge_current", "充电电流（A）"],
        ["电池状态", "battery_voltage", "电池包总电压（V）"],
        ["电池状态", "battery_current", "电池包总电流（A）"],
        ["电池状态", "min_cell_temp", "电芯最低温度（℃）"],
        ["电池状态", "max_cell_temp", "电芯最高温度（℃）"],
        ["时间特征", "elapsed_seconds", "已充电秒数"],
        ["时间特征", "elapsed_pct", "已充电时间占比"],
        ["充电类型", "is_dc_fast", "直流快充标志（0=AC, 1=DC）"],
    ]
    make_table(doc, feature_desc, col_widths=[1.0, 1.6, 3.2])
    add_table_caption(doc, "表 4-1：16 维特征设计")

    add_heading(doc, "4.2  目标变量", level=2)
    add_para(doc,
        "目标变量为「距当前充电会话结束的剩余秒数」（remaining_seconds），即当前时刻到会话最后一条记录的时间差。"
        "绝大多数会话充至接近 100% SOC 后自然结束，以会话自然结束点为终点比固定 SOC 目标更贴合实际。"
    )

    add_heading(doc, "4.3  数据集划分", level=2)
    train = data["train"]
    test = data["test"]
    add_para(doc,
        f"训练集：{train.shape[0]:,} 样本（{len(train)*100/len(data['features']):.0f}%），"
        f"测试集：{test.shape[0]:,} 样本（{len(test)*100/len(data['features']):.0f}%）。"
        f"按会话时间顺序 7:3 拆分，训练集全部早于测试集，避免未来信息泄露。"
    )
    add_figure(doc, "outputs/figures/feature_distributions.png", "各特征分布直方图")


def build_chapter5(doc, data):
    add_heading(doc, "第五章  模型训练与评估", level=1)

    add_heading(doc, "5.1  模型介绍", level=2)

    add_heading(doc, "Random Forest（基础模型）", level=3)
    add_para(doc,
        "基于 Bagging 的集成方法，200 棵树，max_depth=15，min_samples_leaf=5。"
        "优点：可解释性强，能输出特征重要性；对异常值鲁棒。"
    )

    add_heading(doc, "XGBoost（改进模型）★", level=3)
    add_para(doc,
        "基于 Gradient Boosting，200 棵树，max_depth=8，learning_rate=0.05，"
        "subsample=0.8，colsample_bytree=0.8。较浅的树深度配合小学习率，泛化性能更好。"
    )

    add_heading(doc, "MLP 神经网络（轻量模型）", level=3)
    add_para(doc,
        "PyTorch 实现的两层全连接网络：16→64→32→1，含 BN + ReLU + Dropout(0.2)。"
        "总参数量 3,297，batch_size=1024，Adam 优化器。适合车载边缘部署。"
    )

    add_heading(doc, "5.2  交叉验证", level=2)
    add_para(doc,
        "采用 TimeSeriesSplit（5 折），按时间顺序滚动划分训练/验证集，确保每折验证集均在训练集之后，"
        "符合时序预测的实际部署逻辑，避免高估模型性能。"
    )
    add_figure(doc, "outputs/figures/cv_fold_comparison.png", "TimeSeriesSplit 5 折交叉验证结果")

    add_heading(doc, "5.3  性能对比", level=2)
    y_test = data["y_test"]
    y_pred = data["y_pred"]
    m = compute_metrics(y_test, y_pred)

    perf = [
        ["模型", "类型", "MAE(min)", "RMSE(min)", "R²", "参数量"],
        ["Random Forest", "基础模型", "11.75", "37.23", "0.8472", "76,801+"],
        ["XGBoost ★", "改进模型", f"{m['MAE_min']:.2f}", f"{m['RMSE_min']:.2f}", f"{m['R²']:.4f}", "~200 trees"],
        ["MLP", "轻量模型", "11.62", "30.57", "0.8970", "3,297"],
    ]
    make_table(doc, perf, col_widths=[1.2, 1.0, 1.0, 1.1, 0.9, 1.0])
    add_table_caption(doc, "表 5-1：三种模型性能对比（测试集）")

    add_para(doc,
        f"XGBoost 在测试集上取得最优性能：MAE = {m['MAE_min']:.2f} 分钟，RMSE = {m['RMSE_min']:.2f} 分钟，"
        f"R² = {m['R²']:.4f}。平均预测误差约 {m['MAE_min']:.0f} 分钟，满足 5-10 分钟的实用精度要求。"
        f"MLP 以仅 3,297 参数取得接近 XGBoost 的精度，验证了轻量模型在车载端部署的可行性。"
    )

    add_figure(doc, "outputs/figures/predictions_XGBoost.png", "XGBoost 预测值 vs 真实值")
    add_figure(doc, "outputs/figures/error_XGBoost.png", "XGBoost 误差分布")


def build_chapter6(doc, data):
    add_heading(doc, "第六章  深度分析", level=1)

    y_test = data["y_test"]
    y_pred = data["y_pred"]
    X_test = data["X_test"]
    cols = data["FEATURE_COLS"]

    add_heading(doc, "6.1  特征重要性", level=2)
    model = data["model"]
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
        idx = np.argsort(imp)[::-1]
        rows = [["排名", "特征", "重要性得分"]]
        for rank, i in enumerate(idx[:10], 1):
            rows.append([str(rank), cols[i], f"{imp[i]:.4f}"])
        make_table(doc, rows, col_widths=[0.6, 2.5, 1.2])
        add_table_caption(doc, "表 6-1：XGBoost 特征重要性 Top-10")

    add_figure(doc, "outputs/figures/feature_importance_XGBoost.png", "XGBoost 特征重要性排名")

    add_heading(doc, "6.2  SOC 分段精度", level=2)
    soc_idx = cols.index("current_soc")
    bins = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 100)]
    rows = [["SOC 区间", "样本数", "MAE(min)"]]
    for lo, hi in bins:
        mask = (X_test[:, soc_idx] >= lo) & (X_test[:, soc_idx] < hi)
        if mask.sum() > 0:
            mae = np.mean(np.abs(y_test[mask] - y_pred[mask])) / 60
            rows.append([f"{lo}-{hi}%", str(mask.sum()), f"{mae:.2f}"])
    make_table(doc, rows, col_widths=[1.3, 1.3, 1.3])
    add_table_caption(doc, "表 6-2：不同 SOC 区间预测精度")
    add_para(doc,
        "低 SOC 区间（0-20%）充电功率高、SOC 变化快，预测误差相对较大；"
        "高 SOC 区间（80-100%）进入涓流阶段，剩余时间短，绝对误差相应减小。"
    )
    add_figure(doc, "outputs/figures/mae_by_soc_XGBoost.png", "各 SOC 区间 MAE 分布")

    add_heading(doc, "6.3  残差分析", level=2)
    residuals = (y_test - y_pred) / 60
    add_para(doc,
        f"残差均值：{np.mean(residuals):.2f} 分钟（接近 0 表示无系统性偏差），"
        f"残差标准差：{np.std(residuals):.2f} 分钟。残差近似正态分布，模型对充电时长的高估与低估基本对称。"
    )
    add_figure(doc, "outputs/figures/residual_analysis.png", "残差分析")


def build_chapter7(doc, data):
    add_heading(doc, "第七章  AC/DC 充电对比分析", level=1)

    add_heading(doc, "7.1  充电特性对比", level=2)
    comparison = [
        ["特性", "交流慢充 (AC)", "直流快充 (DC)"],
        ["典型功率", "~6.6 kW", "30-156 kW"],
        ["充电时长", "2-8 小时", "15 分钟 - 2 小时"],
        ["SOC 增量", "通常充至 100%", "多为补电，增量变化大"],
        ["温升", "较小（<5℃）", "较大（可达 10-15℃）"],
        ["使用场景", "夜间停车充电", "日间快速补电"],
    ]
    make_table(doc, comparison, col_widths=[1.2, 2.2, 2.2])
    add_table_caption(doc, "表 7-1：AC 与 DC 充电特性对比")

    add_heading(doc, "7.2  预测精度对比", level=2)
    y_test = data["y_test"]
    y_pred = data["y_pred"]
    X_test = data["X_test"]
    dc_mask = X_test[:, -1] == 1
    ac_mask = X_test[:, -1] == 0

    rows = [["充电类型", "样本数", "MAE(min)", "RMSE(min)"]]
    if ac_mask.sum() > 0:
        mac = compute_metrics(y_test[ac_mask], y_pred[ac_mask])
        rows.append(["交流慢充(AC)", str(ac_mask.sum()), f"{mac['MAE_min']:.2f}", f"{mac['RMSE_min']:.2f}"])
    if dc_mask.sum() > 0:
        mdc = compute_metrics(y_test[dc_mask], y_pred[dc_mask])
        rows.append(["直流快充(DC)", str(dc_mask.sum()), f"{mdc['MAE_min']:.2f}", f"{mdc['RMSE_min']:.2f}"])
    make_table(doc, rows, col_widths=[1.5, 1.2, 1.3, 1.3])
    add_table_caption(doc, "表 7-2：AC 与 DC 预测精度对比")
    add_para(doc,
        "直流快充场景下 MAE 通常更小，因为快充会话时长较短（通常 < 2 小时），误差累积空间有限。"
        "交流慢充时长跨度大（可达 8 小时），绝对误差相对较大，但相对误差比例两者接近。"
    )
    add_figure(doc, "outputs/figures/ac_dc_comparison.png", "AC/DC 充电关键指标对比")


def build_chapter8(doc, data):
    add_heading(doc, "第八章  结论与展望", level=1)

    y_test = data["y_test"]
    y_pred = data["y_pred"]
    m = compute_metrics(y_test, y_pred)

    add_heading(doc, "8.1  主要结论", level=2)
    conclusions = [
        f"1. 基于 39 天、169 万条真实车辆遥测数据，成功构建了剩余充电时长预测模型。"
        f"通过数据清洗、插值补齐、充电会话提取和 16 维特征工程，形成了 {data['train'].shape[0] + data['test'].shape[0]:,} 个有效训练样本。",

        f"2. XGBoost 模型取得最优性能：MAE = {m['MAE_min']:.2f} 分钟，R² = {m['R²']:.4f}，"
        f"满足 5-10 分钟的实用精度要求。考虑到充电时长通常在 30-480 分钟，该精度对用户行程规划具有实际参考价值。",

        f"3. MLP 轻量模型以仅 3,297 个参数实现了接近 XGBoost 的精度，验证了神经网络在资源受限场景下的可行性，"
        f"为车载端实时推理提供了技术储备。",

        "4. 特征重要性分析表明，已充电时长（elapsed_seconds）、SOC 差距（soc_to_target）和当前 SOC "
        "是最关键的预测因子，符合充电物理过程的直观理解。",

        "5. 直流快充和交流慢充在充电行为上存在显著差异，但模型通过 is_dc_fast 特征能有效区分两种场景。",
    ]
    for c in conclusions:
        add_para(doc, c)

    add_heading(doc, "8.2  改进方向", level=2)
    improvements = [
        "引入更多时序上下文：当前特征仅使用过去 120 秒的 SOC 变化率，可尝试 LSTM/Transformer 捕捉更长时依赖。",
        "融合充电桩信息：充电桩额定功率、类型等静态特征可提升对充电曲线的先验认知。",
        "概率预测：输出预测区间而非点估计，为用户提供「最晚 X 分钟，预计 Y 分钟」的区间信息。",
        "在线学习：随着新充电会话积累，模型可持续更新以适应电池老化带来的充电特性变化。",
        "多任务学习：同时预测剩余时间和终点 SOC，两个目标共享特征提取层。",
    ]
    for imp in improvements:
        add_para(doc, f"• {imp}")

    doc.add_paragraph()
    add_para(doc, "— 报告完 —", alignment=WD_ALIGN_PARAGRAPH.CENTER, size=11,
             color=COLOR_PRIMARY, bold=True)


# ── 主函数 ──────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  生成项目详细报告 Word 文档")
    print("=" * 60)

    os.makedirs("outputs", exist_ok=True)
    output_path = "outputs/project_report_detailed.docx"

    data = load_data()
    doc = Document()

    # 页边距
    for section in doc.sections:
        section.top_margin = Cm(2.0)
        section.bottom_margin = Cm(2.0)
        section.left_margin = Cm(2.0)
        section.right_margin = Cm(2.0)

    # 默认字体
    style = doc.styles["Normal"]
    font = style.font
    font.name = FONT_BODY
    font.size = Pt(10.5)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), FONT_BODY)

    # 构建章节
    build_cover(doc)
    build_chapter1(doc, data)
    doc.add_page_break()
    build_chapter2(doc, data)
    doc.add_page_break()
    build_chapter3(doc, data)
    doc.add_page_break()
    build_chapter4(doc, data)
    doc.add_page_break()
    build_chapter5(doc, data)
    doc.add_page_break()
    build_chapter6(doc, data)
    doc.add_page_break()
    build_chapter7(doc, data)
    doc.add_page_break()
    build_chapter8(doc, data)

    doc.save(output_path)
    print(f"\nDone: {output_path}")
    print(f"Size: {os.path.getsize(output_path) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
