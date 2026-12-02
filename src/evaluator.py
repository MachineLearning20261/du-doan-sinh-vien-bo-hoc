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
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src import config


def _validate_binary_inputs(y_true, proba) -> tuple[np.ndarray, np.ndarray]:
    """Chuẩn hóa và kiểm tra nhãn nhị phân (1 = Dropout) cùng xác suất lớp dương."""
    y = np.asarray(y_true)
    p = np.asarray(proba, dtype=float)

    if y.ndim != 1:
        raise ValueError("y_true phải là một mảng một chiều.")
    if p.ndim != 1:
        raise ValueError("proba phải là vector xác suất của lớp dương (1 = Dropout).")
    if y.size == 0:
        raise ValueError("y_true và proba không được rỗng.")
    if y.size != p.size:
        raise ValueError(f"Số nhãn ({y.size}) phải bằng số xác suất ({p.size}).")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y_true chỉ được chứa 0 (không bỏ học) và 1 (Dropout).")
    if not np.isfinite(p).all():
        raise ValueError("proba chứa NaN hoặc giá trị vô hạn.")
    if ((p < 0) | (p > 1)).any():
        raise ValueError("Mọi giá trị trong proba phải nằm trong [0, 1].")

    return y.astype(int, copy=False), p


def _require_both_classes(y: np.ndarray) -> None:
    """ROC-AUC/PR-AUC và các đường ROC/PR cần có cả hai lớp trong dữ liệu."""
    if np.unique(y).size != 2:
        raise ValueError(
            "Cần có cả hai lớp 0 và 1 trong y_true để tính ROC-AUC/PR-AUC hoặc đường ROC/PR."
        )


class Evaluator:
    """Tính chỉ số trên tập test và xuất file kết quả."""

    def compute_metrics(
        self,
        y_true,
        proba,
        threshold: float = config.DEFAULT_DECISION_THRESHOLD,
    ) -> dict:
        """Tính các chỉ số với lớp dương là Dropout (1).

        confusion_matrix luôn có thứ tự [[TN, FP], [FN, TP]].
        PR-AUC dùng average precision để thống nhất với script tạo dummy artifacts.
        """
        y, p = _validate_binary_inputs(y_true, proba)
        _require_both_classes(y)

        try:
            threshold = float(threshold)
        except (TypeError, ValueError) as exc:
            raise ValueError("threshold phải là một số trong [0, 1].") from exc
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("threshold phải là một số trong [0, 1].")

        y_pred = (p >= threshold).astype(int)
        matrix = confusion_matrix(y, y_pred, labels=[0, 1])

        return {
            "recall": round(float(recall_score(y, y_pred, pos_label=1, zero_division=0)), 4),
            "precision": round(float(precision_score(y, y_pred, pos_label=1, zero_division=0)), 4),
            "f1": round(float(f1_score(y, y_pred, pos_label=1, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y, p)), 4),
            "pr_auc": round(float(average_precision_score(y, p)), 4),
            "confusion_matrix": matrix.tolist(),
        }

    def metrics_by_threshold(
        self,
        y_true,
        proba,
        thresholds=np.arange(0.05, 0.96, 0.01),
    ) -> pd.DataFrame:
        """Trả bảng threshold, recall, precision, f1, tp, fp, fn, tn cho trang điều chỉnh ngưỡng."""
        y, p = _validate_binary_inputs(y_true, proba)
        values = np.asarray(thresholds, dtype=float)
        if values.ndim != 1 or values.size == 0:
            raise ValueError("thresholds phải là một danh sách ngưỡng một chiều, không rỗng.")
        if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError("Mọi ngưỡng trong thresholds phải nằm trong [0, 1].")

        rows = []
        for threshold in values:
            y_pred = (p >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
            rows.append({
                "threshold": round(float(threshold), 6),
                "recall": float(recall_score(y, y_pred, pos_label=1, zero_division=0)),
                "precision": float(precision_score(y, y_pred, pos_label=1, zero_division=0)),
                "f1": float(f1_score(y, y_pred, pos_label=1, zero_division=0)),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
            })

        return pd.DataFrame(
            rows,
            columns=["threshold", "recall", "precision", "f1", "tp", "fp", "fn", "tn"],
        )

    def roc_points(self, y_true, proba) -> pd.DataFrame:
        """Trả các điểm fpr, tpr từ sklearn.metrics.roc_curve (lớp dương = 1)."""
        y, p = _validate_binary_inputs(y_true, proba)
        _require_both_classes(y)
        fpr, tpr, _ = roc_curve(y, p, pos_label=1)
        return pd.DataFrame({"fpr": fpr, "tpr": tpr})

    def pr_points(self, y_true, proba) -> pd.DataFrame:
        """Trả các điểm recall, precision từ sklearn.metrics.precision_recall_curve."""
        y, p = _validate_binary_inputs(y_true, proba)
        _require_both_classes(y)
        precision, recall, _ = precision_recall_curve(y, p, pos_label=1)
        return pd.DataFrame({"recall": recall, "precision": precision})

    def export_metrics(self, metrics_by_model: dict, path=config.METRICS_JSON) -> None:
        """L5: ghi {"lr": {...}, "rf": {...}, "xgb": {...}} ra JSON (ensure_ascii=False, indent=2)."""
        raise NotImplementedError("TODO (Linh, L5)")

    def export_test_predictions(self, y_true, probas: dict, path=config.TEST_PREDICTIONS_CSV) -> None:
        """L5: ghi CSV cột y_true, proba_lr, proba_rf, proba_xgb (1 dòng = 1 sinh viên tập test)."""
        raise NotImplementedError("TODO (Linh, L5)")
