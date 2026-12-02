"""
Giải thích mô hình bằng SHAP.

Phụ trách : Linh
Việc      : L3 giải thích 1 sinh viên + toàn cục (Ngày 2) · L5 bảng feature_importance (Ngày 3)
Tiên quyết: L3 cần M2 (LinearExplainer cho lr) và M3 (TreeExplainer cho rf, xgb); L5 cần L3
Mở khóa   : L4, T4
Phục vụ   : tính năng 5 (giải thích 1 sinh viên) · tính năng 6 (cột "Yếu tố chính") · tính năng 7 (yếu tố chung)
Đầu ra    : results/feature_importance.csv (cột: feature, rf_importance, shap_mean_abs, lr_coef)
Lưu ý     : - SHAP với XGBoost / LR mặc định tính theo log-odds, không phải %.
            - Tên đặc trưng sau One-Hot: pipeline["preprocessor"].get_feature_names_out().
            - Nên gộp SHAP của các cột One-Hot về cột gốc (vd mọi cột "Course_*" -> "Course") để dễ đọc.
"""
from __future__ import annotations

import pandas as pd
from sklearn.pipeline import Pipeline


class Explainer:
    """Bọc SHAP cho một Pipeline đã huấn luyện."""

    def __init__(self, pipeline: Pipeline, background: pd.DataFrame):
        """TreeExplainer cho rf / xgb, LinearExplainer cho lr. background: ~100 dòng lấy từ train."""
        raise NotImplementedError("TODO (Linh, L3)")

    @property
    def base_value(self) -> float:
        """Giá trị nền (mức trung bình) của mô hình."""
        raise NotImplementedError("TODO (Linh, L3)")

    def explain_one(self, row: pd.DataFrame, top_k: int = 10) -> pd.DataFrame:
        """Cột feature, value, shap cho 1 sinh viên, sắp theo |shap| giảm dần. Dùng cho tính năng 5."""
        raise NotImplementedError("TODO (Linh, L3)")

    def top_factors(self, rows: pd.DataFrame, k: int = 2) -> list[str]:
        """Với mỗi dòng: chuỗi k yếu tố làm TĂNG nguy cơ nhiều nhất. Dùng cho cột "Yếu tố chính" ở tính năng 6."""
        raise NotImplementedError("TODO (Linh, L3)")

    def global_importance(self, X: pd.DataFrame) -> pd.DataFrame:
        """Cột feature, shap_mean_abs (trung bình |SHAP| trên X). Dùng cho tính năng 7."""
        raise NotImplementedError("TODO (Linh, L3)")


def build_feature_importance_table(rf_pipeline: Pipeline, lr_pipeline: Pipeline,
                                   shap_importance: pd.DataFrame) -> pd.DataFrame:
    """L5: ghép 3 cách đo thành 1 bảng: feature, rf_importance, shap_mean_abs, lr_coef.

    - rf_importance: rf_pipeline["model"].feature_importances_
    - lr_coef      : lr_pipeline["model"].coef_[0] (có dấu: dương = tăng nguy cơ)
    """
    raise NotImplementedError("TODO (Linh, L5)")
