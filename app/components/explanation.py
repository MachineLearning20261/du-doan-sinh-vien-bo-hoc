"""
TÍNH NĂNG 5 · Giải thích dự đoán cho 1 sinh viên (hiện ngay dưới kết quả của trang 4).

Phụ trách : Tiến
Việc      : T4 (Ngày 3)
Tiên quyết: T3, L4 (DropoutPredictor.explain)
Mở khóa   : T5, V7
"""
from __future__ import annotations

import pandas as pd


def render_explanation(explain_df: pd.DataFrame, proba: float) -> None:
    """Vẽ phần giải thích từ bảng (feature, value, shap) do DropoutPredictor.explain() trả về.

    Cần hiện:
    - Biểu đồ waterfall: các yếu tố đẩy nguy cơ lên (cam) và kéo xuống (xanh), tên tiếng Việt (feature_labels.label)
    - 1–2 câu tóm tắt, vd "Yếu tố làm tăng nguy cơ nhiều nhất: Đóng học phí đúng hạn = Không, HK2 · số môn qua = 1"
    - Chú thích nhỏ: SHAP tính theo log-odds, nên đọc theo chiều tác động, không đọc như % chính xác
    """
    raise NotImplementedError("TODO (Tiến, T4)")
