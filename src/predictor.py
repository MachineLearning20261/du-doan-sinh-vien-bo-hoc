"""
Cầu nối giữa mô hình và app. App CHỈ gọi lớp này, không gọi trực tiếp sklearn hay SHAP.

Phụ trách : Linh
Việc      : L4 (Ngày 2). __init__, predict_proba, risk_level đã có sẵn trong khung để nhóm app dùng ngay.
Tiên quyết: L4 cần L3
Mở khóa   : T4, D4
Phục vụ   : tính năng 4 (Dự đoán 1 sinh viên) · tính năng 5 (Giải thích) · tính năng 6 (Dự đoán hàng loạt)
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from src import config


class DropoutPredictor:
    """Nạp 1 Pipeline đã lưu, dự đoán xác suất bỏ học, xếp mức rủi ro và giải thích."""

    def __init__(self, model_path=config.MODEL_FILES["best"], background: pd.DataFrame | None = None):
        self.pipeline = joblib.load(model_path)
        self.background = background   # ~100 dòng từ train, dùng để tạo Explainer
        self._explainer = None         # L4: tạo Explainer lần đầu khi gọi explain()

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Xác suất BỎ HỌC (lớp 1) cho từng dòng. df phải có đủ các cột đặc trưng gốc."""
        return self.pipeline.predict_proba(df)[:, 1]

    @staticmethod
    def risk_level(p: float) -> str:
        """Thấp / Trung bình / Cao theo ngưỡng trong config."""
        if p < config.RISK_LOW_MAX:
            return "Thấp"
        if p < config.RISK_MEDIUM_MAX:
            return "Trung bình"
        return "Cao"

    def explain(self, row: pd.DataFrame, top_k: int = 10) -> pd.DataFrame:
        """L4: bảng feature, value, shap cho 1 sinh viên (gọi Explainer.explain_one)."""
        raise NotImplementedError("TODO (Linh, L4)")

    def predict_batch(self, df: pd.DataFrame, id_col: str = config.ID_COL, top_k: int = 2) -> pd.DataFrame:
        """L4: dự đoán cả file cho tính năng 6.

        - Tách id_col ra (không đưa vào mô hình), dự đoán, rồi ghép lại.
        - Cột ra: MSSV, xac_suat, muc_rui_ro, yeu_to_chinh (Explainer.top_factors)
        - Sắp giảm dần theo xac_suat.
        """
        raise NotImplementedError("TODO (Linh, L4)")
