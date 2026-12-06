"""
TÍNH NĂNG 5 · Giải thích dự đoán cho 1 sinh viên (hiện ngay dưới kết quả của trang 4).

Phụ trách : Tiến
Việc      : T4 (Ngày 3)
Tiên quyết: T3, L4 (DropoutPredictor.explain)
Mở khóa   : T5, V7
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from components.charts import COLOR_DROPOUT, COLOR_STAY, feature_text, shap_waterfall_chart


def _top_factor_texts(df: pd.DataFrame, positive: bool, limit: int = 2) -> list[str]:
    if positive:
        subset = df[df["shap"] > 0].sort_values("shap", ascending=False)
    else:
        subset = df[df["shap"] < 0].sort_values("shap", ascending=True)
    return [feature_text(row.feature, row.value) for row in subset.head(limit).itertuples(index=False)]


def _build_summary(explain_df: pd.DataFrame) -> str:
    increasing = _top_factor_texts(explain_df, positive=True, limit=2)
    decreasing = _top_factor_texts(explain_df, positive=False, limit=2)

    parts: list[str] = []
    if increasing:
        parts.append(
            f"<span style='color:{COLOR_DROPOUT};font-weight:600'>Yếu tố làm tăng nguy cơ nhiều nhất:</span> "
            + ", ".join(increasing) + "."
        )
    else:
        parts.append("Không có yếu tố nổi bật nào đẩy nguy cơ bỏ học tăng lên.")

    if decreasing:
        parts.append(
            f"<span style='color:{COLOR_STAY};font-weight:600'>Yếu tố giúp giảm nguy cơ nhiều nhất:</span> "
            + ", ".join(decreasing) + "."
        )
    return " ".join(parts)


def render_explanation(
    explain_df: pd.DataFrame,
    proba: float,
    base_value: float | None = None,
) -> None:
    """Vẽ phần giải thích từ bảng (feature, value, shap) do DropoutPredictor.explain() trả về.

    Hiện:
    - 1–2 câu tóm tắt các yếu tố đẩy nguy cơ tăng/giảm nhiều nhất
    - Biểu đồ waterfall: các yếu tố đẩy nguy cơ lên (cam) và kéo xuống (xanh), tên tiếng Việt
    - Chú thích nhỏ: SHAP tính theo log-odds, đọc theo chiều tác động, không đọc như % chính xác
    """
    st.subheader("Giải thích dự đoán (SHAP)")
    if explain_df is None or explain_df.empty:
        st.info("Chưa có dữ liệu giải thích SHAP cho sinh viên này.")
        return

    st.markdown(_build_summary(explain_df), unsafe_allow_html=True)

    fig = shap_waterfall_chart(explain_df, base_value=base_value, proba=proba)
    st.plotly_chart(fig, width="stretch")

    st.caption(
        "Chú thích: Giá trị SHAP được tính theo log-odds của mô hình — đọc theo chiều tác động "
        "(cam = đẩy nguy cơ bỏ học lên, xanh = kéo nguy cơ xuống) và độ lớn tương đối, "
        "không đọc như phần trăm xác suất chính xác."
    )
