"""
Đánh giá mô hình và xuất kết quả cho app.

Phụ trách : Linh
Việc      : L2 các hàm tính chỉ số (Ngày 1) · L5 các hàm xuất file chạy được trong train.py (Ngày 3)
Tiên quyết: L2 cần L1 (thử trên dummy.joblib); L5 cần L2, L3, M3
Mở khóa   : V3 (metrics_by_threshold), L5, M6
Phục vụ   : Lõi · tính năng 2 (So sánh mô hình) · tính năng 3 (Điều chỉnh ngưỡng)
Đầu ra    : results/metrics.json, results/test_predictions.csv (định dạng: sheet Quy ước)
Lưu ý     : Không dùng accuracy làm chỉ số chính (dữ liệu mất cân bằng).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config


class Evaluator:
    """Tính chỉ số trên tập test và xuất file kết quả."""

    def compute_metrics(self, y_true, proba, threshold: float = config.DEFAULT_DECISION_THRESHOLD) -> dict:
        """Trả về dict: recall, precision, f1, roc_auc, pr_auc, confusion_matrix ([[TN, FP], [FN, TP]])."""
        raise NotImplementedError("TODO (Linh, L2)")

    def metrics_by_threshold(self, y_true, proba, thresholds=np.arange(0.05, 0.96, 0.01)) -> pd.DataFrame:
        """Mỗi dòng 1 ngưỡng: threshold, recall, precision, f1, tp, fp, fn, tn. Trang 3 (V3) dùng hàm này."""
        raise NotImplementedError("TODO (Linh, L2)")

    def roc_points(self, y_true, proba) -> pd.DataFrame:
        """Cột fpr, tpr (sklearn.metrics.roc_curve). Trang 2 (V2) vẽ đường ROC."""
        raise NotImplementedError("TODO (Linh, L2)")

    def pr_points(self, y_true, proba) -> pd.DataFrame:
        """Cột recall, precision (sklearn.metrics.precision_recall_curve). Trang 2 (V2) vẽ đường PR."""
        raise NotImplementedError("TODO (Linh, L2)")

    def export_metrics(self, metrics_by_model: dict, path=config.METRICS_JSON) -> None:
        """L5: ghi {"lr": {...}, "rf": {...}, "xgb": {...}} ra JSON (ensure_ascii=False, indent=2)."""
        raise NotImplementedError("TODO (Linh, L5)")

    def export_test_predictions(self, y_true, probas: dict, path=config.TEST_PREDICTIONS_CSV) -> None:
        """L5: ghi CSV cột y_true, proba_lr, proba_rf, proba_xgb (1 dòng = 1 sinh viên tập test)."""
        raise NotImplementedError("TODO (Linh, L5)")
