"""
Các biểu đồ Plotly dùng chung. Mỗi hàm trả về plotly.graph_objects.Figure, trang gọi st.plotly_chart(fig).

Phụ trách : Vũ
Việc      : V1 (Ngày 1)
Tiên quyết: T1
Mở khóa   : V2, V3, V4, T3 (gauge_chart)
Phục vụ   : tính năng 2, 3, 4, 7
Quy ước   : Màu thống nhất: bỏ học = cam/đỏ, không bỏ học = xanh lá/xanh ngọc. Nhãn trục bằng tiếng Việt.
"""
from __future__ import annotations

import pandas as pd


def gauge_chart(p: float, title: str = "Xác suất bỏ học"):
    """Đồng hồ 0–100%, 3 vùng màu theo config.RISK_LOW_MAX / RISK_MEDIUM_MAX. Tính năng 4 (Tiến dùng)."""
    raise NotImplementedError("TODO (Vũ, V1)")


def confusion_matrix_chart(cm: list[list[int]], title: str = ""):
    """Heatmap 2x2 từ [[TN, FP], [FN, TP]], ghi số và tên ô (bắt đúng / bỏ lọt / báo nhầm). Tính năng 2, 3."""
    raise NotImplementedError("TODO (Vũ, V1)")


def roc_chart(curves: dict[str, pd.DataFrame]):
    """Nhiều đường ROC trên 1 biểu đồ. curves = {tên mô hình: DataFrame(fpr, tpr)}. Tính năng 2."""
    raise NotImplementedError("TODO (Vũ, V1)")


def pr_chart(curves: dict[str, pd.DataFrame]):
    """Nhiều đường Precision–Recall. curves = {tên mô hình: DataFrame(recall, precision)}. Tính năng 2."""
    raise NotImplementedError("TODO (Vũ, V1)")


def probability_histogram(y_true, proba, threshold: float):
    """Histogram xác suất của 2 lớp chồng lên nhau + đường dọc tại ngưỡng. Tính năng 3."""
    raise NotImplementedError("TODO (Vũ, V1)")


def horizontal_bar(df: pd.DataFrame, value_col: str, label_col: str, title: str = "", signed: bool = False):
    """Biểu đồ cột ngang top-k. signed=True: tô 2 màu cho giá trị âm/dương (hệ số LR). Tính năng 7."""
    raise NotImplementedError("TODO (Vũ, V1)")
