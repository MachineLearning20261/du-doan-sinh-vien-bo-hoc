"""
Các biểu đồ Plotly dùng chung. Mỗi hàm trả về plotly.graph_objects.Figure, trang gọi st.plotly_chart(fig).

Phụ trách : Vũ
Việc      : V1 (Ngày 1)
Tiên quyết: T1
Mở khóa   : V2, V3, V4, T3 (gauge_chart), T4 (shap_waterfall_chart)
Phục vụ   : tính năng 2, 3, 4, 5, 6, 7
Quy ước   : Màu thống nhất: bỏ học = cam/đỏ, không bỏ học = xanh lá/xanh ngọc. Nhãn trục bằng tiếng Việt.
            Số viết kiểu Việt: dấu phẩy thập phân (0,836 · 84,5%), cả trong biểu đồ lẫn câu chữ (fmt_num, fmt_pct).

File này là "bộ nhận diện" chung của app. Trang nào cần màu, tên mô hình hay cách hiện giá trị
một đặc trưng thì import từ đây, KHÔNG tự định nghĩa lại:

    from components.charts import COLOR_DROPOUT, CLASS_COLORS, RISK_COLORS, model_name, feature_text

Bảng màu, tên, định dạng ......... COLOR_*, CLASS_COLORS, RISK_COLORS, MODEL_COLORS, model_name,
                                   best_model_key, format_value, feature_text, fmt_num, fmt_pct,
                                   HIGHLIGHT_GOOD, HIGHLIGHT_ATTENTION (tô ô bảng)
Trang 2 (Vũ) ..................... confusion_matrix_chart, roc_chart, pr_chart, imbalance_chart
Trang 3 (Vũ) ..................... confusion_matrix_chart, probability_histogram, threshold_chart
Trang 4, 5 (Tiến) ................ gauge_chart, shap_waterfall_chart, feature_text
Trang 6 (Dũng) ................... RISK_COLORS, feature_text
Trang 7 (Vũ) ..................... horizontal_bar
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:   # để import được src.* khi file này được nạp trước utils.py
    sys.path.insert(0, str(ROOT))

from config.feature_labels import CODE_MAPS, TARGET_LABELS, label  # noqa: E402
from src import config  # noqa: E402

# =====================================================================
# 1. Bảng màu và tên dùng chung
# =====================================================================
COLOR_DROPOUT = "#E4572E"   # bỏ học (lớp 1) · yếu tố làm TĂNG nguy cơ
COLOR_STAY = "#2A9D8F"      # không bỏ học (lớp 0) · yếu tố làm GIẢM nguy cơ
COLOR_WARNING = "#F4A261"   # mức rủi ro trung bình
COLOR_NEUTRAL = "#3D5A80"   # giá trị không mang nghĩa tốt / xấu (vd độ quan trọng)
COLOR_MUTED = "#ADB5BD"     # đường tham chiếu, cấu hình "không xử lý"

CLASS_COLORS = {TARGET_LABELS[1]: COLOR_DROPOUT, TARGET_LABELS[0]: COLOR_STAY}   # {"Bỏ học": ..., "Không bỏ học": ...}
RISK_LEVELS = ("Thấp", "Trung bình", "Cao")                                      # đúng chuỗi DropoutPredictor.risk_level trả về
RISK_COLORS = {"Thấp": COLOR_STAY, "Trung bình": COLOR_WARNING, "Cao": COLOR_DROPOUT}
MODEL_COLORS = {"lr": "#3D5A80", "rf": "#8E6BBF", "xgb": "#E9B44C"}

FONT = dict(family="Inter, Segoe UI, Arial, sans-serif", size=13)


def model_name(key: str) -> str:
    """'lr' -> 'Logistic Regression'. Tên lạ thì giữ nguyên."""
    return config.MODEL_DISPLAY_NAMES.get(key, key)


_MODEL_KEYS = {"LogisticRegression": "lr", "RandomForestClassifier": "rf", "XGBClassifier": "xgb"}


def best_model_key(predictor) -> str | None:
    """Khóa "lr"/"rf"/"xgb" của mô hình app đang dùng (best_model.joblib), None nếu là mô hình giả / không rõ."""
    if predictor is None:
        return None
    return _MODEL_KEYS.get(type(predictor.pipeline.named_steps["model"]).__name__)


def fmt_num(x: float, digits: int = 3, signed: bool = False) -> str:
    """0.8362 -> '0,836' (dấu phẩy thập phân). signed=True -> '+0,836'."""
    return f"{x:{'+' if signed else ''}.{digits}f}".replace(".", ",")


def fmt_pct(x: float, digits: int = 1) -> str:
    """0.3214 -> '32,1%' (dấu phẩy thập phân, giống trang 1)."""
    return f"{x:.{digits}%}".replace(".", ",")


def risk_level(p: float) -> str:
    """Mức rủi ro theo ngưỡng trong src/config.py (cùng quy tắc với DropoutPredictor.risk_level)."""
    if p < config.RISK_LOW_MAX:
        return "Thấp"
    if p < config.RISK_MEDIUM_MAX:
        return "Trung bình"
    return "Cao"


def format_value(col: str, value) -> str:
    """Giá trị của 1 đặc trưng ở dạng đọc được: cột mã -> tên (CODE_MAPS), số nguyên bỏ '.0'.

    format_value("Tuition fees up to date", 0) -> "Không" · format_value("Age at enrollment", 19.0) -> "19"
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    codes = CODE_MAPS.get(col)
    if codes is not None:
        try:
            return codes.get(int(value), str(value))
        except (TypeError, ValueError):
            return str(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        v = float(value)
        return str(int(v)) if v.is_integer() else f"{v:.2f}".rstrip("0").rstrip(".").replace(".", ",")
    return str(value)


def feature_text(col: str, value) -> str:
    """'Đóng học phí đúng hạn = Không'. Dùng cho nhãn waterfall, câu tóm tắt (T4), cột yếu tố chính (trang 6)."""
    return f"{label(col)} = {format_value(col, value)}"


def _style(fig: go.Figure, title: str = "", height: int = 420, **layout) -> go.Figure:
    """Khung chung cho mọi biểu đồ: cùng font, nền, lề, chú thích. layout=... ghi đè mặc định (vd margin).

    Bố cục từ trên xuống: tiêu đề (hàng riêng, sát mép trên) -> chú thích (ngay trên vùng vẽ, căn trái) -> vùng vẽ.
    Chú thích dài tự xuống dòng và lớn dần lên phía trên, nên lề trên chừa đủ chỗ để không đè lên tiêu đề.
    """
    has_legend = layout.get("showlegend", True)
    top = (40 if title else 10) + (70 if has_legend else 0)
    base = dict(
        title=dict(text=title, x=0, xanchor="left", y=1, yref="container", yanchor="top", pad=dict(t=12),
                   font=dict(size=16)) if title else None,
        template="plotly_white",
        font=FONT,
        height=height + (40 if has_legend else 0),
        margin=dict(l=10, r=10, t=top, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None),
        hoverlabel=dict(font=FONT),
        separators=",.",   # dấu phẩy thập phân, dấu chấm phân cách nghìn (kiểu Việt)
    )
    fig.update_layout(**{**base, **layout})
    return fig


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


_pct = fmt_pct   # tên cũ dùng trong file này


# CSS tô ô trong st.dataframe(... .style): ô tốt nhất (xanh) và ô cần chú ý (cam)
HIGHLIGHT_GOOD = f"font-weight:700; background-color:{_rgba(COLOR_STAY, 0.18)}"
HIGHLIGHT_ATTENTION = f"font-weight:700; background-color:{_rgba(COLOR_DROPOUT, 0.14)}"


# =====================================================================
# 2. Tính năng 4 (Tiến): đồng hồ xác suất
# =====================================================================
def gauge_chart(p: float, title: str = "Xác suất bỏ học") -> go.Figure:
    """Đồng hồ 0–100%, 3 vùng màu theo config.RISK_LOW_MAX / RISK_MEDIUM_MAX. Tính năng 4 (Tiến dùng)."""
    if not 0 <= p <= 1:
        raise ValueError(f"p phải nằm trong [0, 1], nhận được {p}")
    level = risk_level(p)
    low, mid = config.RISK_LOW_MAX * 100, config.RISK_MEDIUM_MAX * 100
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=p * 100,
        number=dict(suffix="%", valueformat=".1f", font=dict(size=44, color=RISK_COLORS[level])),
        title=dict(text=f"{title}<br><span style='font-size:16px;color:{RISK_COLORS[level]}'><b>Mức rủi ro: {level}</b></span>",
                   font=dict(size=17)),
        gauge=dict(
            axis=dict(range=[0, 100], ticksuffix="%", tickvals=[0, low, mid, 100]),
            bar=dict(color=RISK_COLORS[level], thickness=0.3),
            steps=[
                dict(range=[0, low], color=_rgba(RISK_COLORS["Thấp"], 0.18)),
                dict(range=[low, mid], color=_rgba(RISK_COLORS["Trung bình"], 0.22)),
                dict(range=[mid, 100], color=_rgba(RISK_COLORS["Cao"], 0.18)),
            ],
            threshold=dict(line=dict(color=RISK_COLORS[level], width=4), thickness=0.85, value=p * 100),
        ),
    ))
    return _style(fig, height=300, margin=dict(l=30, r=30, t=80, b=10), showlegend=False)


# =====================================================================
# 3. Tính năng 2, 3 (Vũ): ma trận nhầm lẫn
# =====================================================================
_CM_NAMES = [["Loại trừ đúng", "Báo nhầm"], ["Bỏ lọt", "Bắt đúng"]]


def confusion_matrix_chart(cm: list[list[int]], title: str = "") -> go.Figure:
    """Heatmap 2x2 từ [[TN, FP], [FN, TP]], ghi số và tên ô (bắt đúng / bỏ lọt / báo nhầm). Tính năng 2, 3.

    Ô đúng tô xanh, ô sai tô cam đỏ; độ đậm = tỷ lệ trong hàng (vd "Bỏ lọt" đậm = bỏ lọt nhiều sinh viên bỏ học).
    """
    cm = np.asarray(cm, dtype=float)
    if cm.shape != (2, 2):
        raise ValueError(f"cm phải là ma trận 2x2 [[TN, FP], [FN, TP]], nhận được kích thước {cm.shape}")
    row_share = cm / np.where(cm.sum(axis=1, keepdims=True) == 0, 1, cm.sum(axis=1, keepdims=True))
    # Ô đúng > 0 (xanh), ô sai < 0 (cam đỏ). Ô sai thường chỉ 10–20% nên nhân 2.5 cho đủ đậm để nhìn thấy.
    signed = np.array([[row_share[0, 0], -min(1.0, 2.5 * row_share[0, 1])],
                       [-min(1.0, 2.5 * row_share[1, 0]), row_share[1, 1]]])
    x = ["Dự đoán:<br>Không bỏ học", "Dự đoán:<br>Bỏ học"]   # <br> cho nhãn gọn, ô rộng hơn khi cột hẹp
    y = ["Thực tế:<br>Không bỏ học", "Thực tế:<br>Bỏ học"]
    fig = go.Figure(go.Heatmap(
        z=signed, x=x, y=y, customdata=cm, hovertemplate="%{y}<br>%{x}<br>%{customdata:.0f} sinh viên<extra></extra>",
        colorscale=[[0, COLOR_DROPOUT], [0.5, "#FFFFFF"], [1, COLOR_STAY]], zmin=-1, zmax=1,
        showscale=False, xgap=3, ygap=3,
    ))
    for i in range(2):
        for j in range(2):
            fig.add_annotation(
                x=x[j], y=y[i], showarrow=False, font=dict(size=14, color="#FFFFFF" if abs(signed[i, j]) > 0.55 else "#212529"),
                text=f"<b style='font-size:20px'>{int(cm[i, j])}</b><br>{_CM_NAMES[i][j]}<br>{_pct(row_share[i, j])}",
            )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(tickangle=0, automargin=True)
    return _style(fig, title, height=380, showlegend=False)


# =====================================================================
# 4. Tính năng 2 (Vũ): đường ROC, PR, thí nghiệm mất cân bằng
# =====================================================================
def roc_chart(curves: dict[str, pd.DataFrame]) -> go.Figure:
    """Nhiều đường ROC trên 1 biểu đồ. curves = {tên mô hình: DataFrame(fpr, tpr)}. Tính năng 2.

    Khóa là "lr"/"rf"/"xgb" (tự đổi sang tên đầy đủ và màu chung). AUC ghi trong chú thích = roc_auc trong metrics.json.
    """
    fig = go.Figure()
    for key, df in curves.items():
        auc = float(np.trapezoid(df["tpr"], df["fpr"]))
        fig.add_trace(go.Scatter(
            x=df["fpr"], y=df["tpr"], mode="lines", name=f"{model_name(key)} (AUC = {fmt_num(auc)})",
            line=dict(color=MODEL_COLORS.get(key), width=2.5),
            hovertemplate="Báo nhầm (FPR): %{x:.2f}<br>Bắt đúng (TPR): %{y:.2f}<extra>" + model_name(key) + "</extra>",
        ))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Đoán ngẫu nhiên",
                             line=dict(color=COLOR_MUTED, dash="dash"), hoverinfo="skip"))
    fig.update_xaxes(title="Tỷ lệ báo nhầm (FPR)", range=[0, 1])
    fig.update_yaxes(title="Tỷ lệ bắt đúng – Recall (TPR)", range=[0, 1.02])
    return _style(fig, "Đường ROC", height=480)


def pr_chart(curves: dict[str, pd.DataFrame], positive_rate: float | None = None) -> go.Figure:
    """Nhiều đường Precision–Recall. curves = {tên mô hình: DataFrame(recall, precision)}. Tính năng 2.

    AP trong chú thích tính giống sklearn average_precision_score = pr_auc trong metrics.json.
    positive_rate (tỷ lệ bỏ học, ≈ 0.32): vẽ đường tham chiếu của mô hình đoán ngẫu nhiên.
    """
    fig = go.Figure()
    for key, df in curves.items():
        r, p = df["recall"].to_numpy(), df["precision"].to_numpy()
        ap = float(-np.sum(np.diff(r) * p[:-1]))
        fig.add_trace(go.Scatter(
            x=r, y=p, mode="lines", name=f"{model_name(key)} (AP = {fmt_num(ap)})",
            line=dict(color=MODEL_COLORS.get(key), width=2.5, shape="hv"),
            hovertemplate="Recall: %{x:.2f}<br>Precision: %{y:.2f}<extra>" + model_name(key) + "</extra>",
        ))
    if positive_rate is not None:
        fig.add_hline(y=positive_rate, line=dict(color=COLOR_MUTED, dash="dash"),
                      annotation_text=f"Đoán ngẫu nhiên ({_pct(positive_rate)})", annotation_position="bottom left")
    fig.update_xaxes(title="Recall (tỷ lệ bắt được sinh viên bỏ học)", range=[0, 1])
    fig.update_yaxes(title="Precision (tỷ lệ cảnh báo đúng)", range=[0, 1.02])
    return _style(fig, "Đường Precision–Recall", height=480)


_METRIC_LABELS = {"recall": "Recall", "precision": "Precision", "f1": "F1", "f2": "F2",
                  "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}


def imbalance_chart(df: pd.DataFrame, metric: str = "recall") -> go.Figure:
    """Cột nhóm: mỗi mô hình 2 cột "Không xử lý" / "Có xử lý". df = imbalance_experiment.csv. Tính năng 2 (V5)."""
    names = {"none": "Không xử lý", "auto": "Có xử lý (class_weight / scale_pos_weight)"}
    colors = {"none": COLOR_MUTED, "auto": COLOR_NEUTRAL}
    fig = go.Figure()
    for balancing in ("none", "auto"):
        part = df[df["balancing"] == balancing]
        fig.add_trace(go.Bar(
            x=[model_name(m) for m in part["model"]], y=part[metric], name=names[balancing],
            marker_color=colors[balancing], text=[fmt_num(v) for v in part[metric]], textposition="outside",
            hovertemplate="%{x}<br>" + _METRIC_LABELS.get(metric, metric) + ": %{y:.4f}<extra>" + names[balancing] + "</extra>",
        ))
    fig.update_yaxes(title=_METRIC_LABELS.get(metric, metric) + " (CV 5-fold trên train)", range=[0, 1.05])
    return _style(fig, f"{_METRIC_LABELS.get(metric, metric)}: có / không xử lý mất cân bằng", barmode="group")


# =====================================================================
# 5. Tính năng 3 (Vũ): phân bố xác suất và ngưỡng
# =====================================================================
def probability_histogram(y_true, proba, threshold: float) -> go.Figure:
    """Histogram xác suất của 2 lớp chồng lên nhau + đường dọc tại ngưỡng. Tính năng 3.

    Bên phải đường ngưỡng = mô hình dự đoán "Bỏ học". Cột xanh bên phải = báo nhầm, cột cam bên trái = bỏ lọt.
    """
    y, p = np.asarray(y_true), np.asarray(proba, dtype=float)
    fig = go.Figure()
    for cls in (0, 1):
        name = TARGET_LABELS[cls]
        fig.add_trace(go.Histogram(
            x=p[y == cls], name=f"Thực tế: {name}", marker_color=CLASS_COLORS[name], opacity=0.65,
            xbins=dict(start=0, end=1, size=0.05),
            hovertemplate="Xác suất %{x}<br>%{y} sinh viên<extra>" + name + "</extra>",
        ))
    fig.add_vline(x=threshold, line=dict(color="#212529", width=2, dash="dash"),
                  annotation_text=f"Ngưỡng {fmt_num(threshold, 2)}", annotation_position="top right", annotation_yanchor="top")
    fig.update_xaxes(title="Xác suất bỏ học mô hình dự đoán", range=[0, 1], tickformat=".0%")
    fig.update_yaxes(title="Số sinh viên")
    return _style(fig, "Phân bố xác suất theo nhãn thực tế", barmode="overlay")


_THRESHOLD_LINES = {   # cột trong bảng Evaluator.metrics_by_threshold (+ f2) -> (tên, màu, kiểu nét)
    "recall": ("Recall", COLOR_DROPOUT, "solid"),
    "precision": ("Precision", COLOR_NEUTRAL, "solid"),
    "f2": ("F2", "#8E6BBF", "solid"),
    "f1": ("F1", COLOR_MUTED, "dot"),
}


def threshold_chart(table: pd.DataFrame, threshold: float, best_threshold: float | None = None) -> go.Figure:
    """Recall, Precision, F1, F2 theo ngưỡng + đường dọc tại ngưỡng đang chọn. Tính năng 3.

    table = Evaluator.metrics_by_threshold(...) (cột threshold, recall, precision, f1), có thể thêm cột f2.
    best_threshold: đánh dấu ngưỡng cho F2 cao nhất (chấm tròn trên đường F2).
    """
    fig = go.Figure()
    for col, (name, color, dash) in _THRESHOLD_LINES.items():
        if col in table:
            fig.add_trace(go.Scatter(
                x=table["threshold"], y=table[col], mode="lines", name=name,
                line=dict(color=color, width=2.5 if dash == "solid" else 2, dash=dash),
                hovertemplate="Ngưỡng %{x:.2f}<br>" + name + ": %{y:.3f}<extra></extra>",
            ))
    if best_threshold is not None and "f2" in table:
        row = table.loc[(table["threshold"] - best_threshold).abs().idxmin()]
        fig.add_trace(go.Scatter(x=[row["threshold"]], y=[row["f2"]], mode="markers", name="F2 cao nhất",
                                 marker=dict(color="#8E6BBF", size=11, line=dict(color="#FFFFFF", width=2)),
                                 hovertemplate="F2 cao nhất tại ngưỡng %{x:.2f}: %{y:.3f}<extra></extra>"))
    fig.add_vline(x=threshold, line=dict(color="#212529", width=2, dash="dash"),
                  annotation_text=f"Đang chọn {fmt_num(threshold, 2)}", annotation_position="top right", annotation_yanchor="top")
    fig.update_xaxes(title="Ngưỡng cảnh báo (xác suất ≥ ngưỡng → dự đoán Bỏ học)", range=[0, 1], tickformat=".0%")
    fig.update_yaxes(title="Giá trị chỉ số", range=[0, 1.02])
    return _style(fig, "Các chỉ số thay đổi theo ngưỡng")


# =====================================================================
# 6. Tính năng 7 (Vũ): cột ngang top-k
# =====================================================================
def horizontal_bar(df: pd.DataFrame, value_col: str, label_col: str, title: str = "", signed: bool = False,
                   top_k: int | None = None, translate: bool = True) -> go.Figure:
    """Biểu đồ cột ngang top-k. signed=True: tô 2 màu cho giá trị âm/dương (hệ số LR). Tính năng 7.

    - top_k: lấy k dòng có |giá trị| lớn nhất (None = vẽ hết df như được truyền vào).
    - translate=True: label_col đang là tên cột tiếng Anh -> đổi sang tiếng Việt bằng feature_labels.label.
    - Cột dài nhất nằm trên cùng. signed: dương (cam) = làm tăng nguy cơ bỏ học, âm (xanh) = làm giảm.
    """
    data = df[[label_col, value_col]].dropna().copy()
    data["_abs"] = data[value_col].abs()
    if top_k is not None:
        data = data.nlargest(top_k, "_abs")
    data = data.sort_values("_abs")   # Plotly vẽ dòng đầu ở dưới cùng -> lớn nhất lên trên
    labels = [label(v) if translate else str(v) for v in data[label_col]]
    values = data[value_col]
    if signed:
        colors = [COLOR_DROPOUT if v > 0 else COLOR_STAY for v in values]
    else:
        colors = COLOR_NEUTRAL
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", marker_color=colors,
        text=[fmt_num(v, 3, signed) for v in values], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.4f}<extra></extra>",
    ))
    if signed:
        fig.add_vline(x=0, line=dict(color="#495057", width=1))
    lo, hi = min(0.0, float(values.min())), max(0.0, float(values.max()))
    pad = 0.22 * (hi - lo or 1.0)   # chừa chỗ cho số ghi ngoài đầu cột, không đè lên tên đặc trưng
    fig.update_yaxes(automargin=True)
    fig.update_xaxes(title=None, zeroline=False, range=[lo - pad if lo < 0 else 0, hi + pad])
    return _style(fig, title, height=max(320, 34 * len(data) + 90), showlegend=False)


# =====================================================================
# 7. Tính năng 5 (Tiến): waterfall SHAP cho 1 sinh viên
# =====================================================================
def shap_waterfall_chart(explain_df: pd.DataFrame, base_value: float | None = None,
                         proba: float | None = None, title: str = "Vì sao mô hình đưa ra dự đoán này?") -> go.Figure:
    """Waterfall ngang từ bảng (feature, value, shap) của DropoutPredictor.explain(). Tính năng 5 (T4).

    - Mỗi thanh: "Tên tiếng Việt = giá trị". Cam = đẩy nguy cơ bỏ học lên, xanh = kéo xuống.
    - Có base_value (Explainer.base_value) và proba: thêm "Mức nền", "Các yếu tố khác" (phần còn lại ngoài top-k)
      và "Kết quả" để tổng khớp đúng log-odds của xác suất dự đoán.
    - Đơn vị là log-odds (SHAP), đọc theo chiều và độ lớn tương đối, không đọc như % xác suất.
    """
    data = explain_df.copy()
    data = data.reindex(data["shap"].abs().sort_values(ascending=False).index)
    y = [feature_text(f, v) for f, v in zip(data["feature"], data["value"])]
    x = list(data["shap"].astype(float))
    measure = ["relative"] * len(x)

    full = base_value is not None and proba is not None
    if full:
        p = min(max(float(proba), 1e-6), 1 - 1e-6)
        logit = math.log(p / (1 - p))
        rest = logit - base_value - sum(x)
        y = ["Mức nền (sinh viên trung bình)"] + y + ["Các yếu tố khác", f"Kết quả: {_pct(proba)} bỏ học"]
        x = [base_value] + x + [rest, 0]
        measure = ["absolute"] + measure + ["relative", "total"]

    fig = go.Figure(go.Waterfall(
        orientation="h", y=y, x=x, measure=measure,
        increasing=dict(marker=dict(color=COLOR_DROPOUT)),
        decreasing=dict(marker=dict(color=COLOR_STAY)),
        totals=dict(marker=dict(color=COLOR_NEUTRAL)),
        connector=dict(line=dict(color=COLOR_MUTED, width=1, dash="dot")),
        text=[fmt_num(v, 2, True) if m == "relative" else "" for v, m in zip(x, measure)], textposition="outside",
        cliponaxis=False,
        hovertemplate="%{y}<br>Tác động: %{x:+.3f}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", automargin=True)   # đọc từ trên xuống: nền -> yếu tố -> kết quả
    fig.update_xaxes(title="Tác động lên nguy cơ bỏ học (log-odds, SHAP)", zeroline=True, zerolinecolor="#495057")
    return _style(fig, title, height=max(360, 34 * len(y) + 110), showlegend=False)
