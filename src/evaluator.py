"""
Đánh giá mô hình và xuất kết quả cho ứng dụng.

Phụ trách : Linh
Việc      : L2 (Ngày 1) các hàm tính chỉ số · L5 (Ngày 3) các hàm xuất kết quả
Tiên quyết: L2 cần L1; L5 cần L2 và L3
Mở khóa   : V3, M6
Phục vụ   : tính năng 2 (So sánh mô hình) · tính năng 3 (Điều chỉnh ngưỡng)
Đầu ra    : results/metrics.json, results/test_predictions.csv
Lưu ý     : Không dùng accuracy làm chỉ số chính vì dữ liệu mất cân bằng.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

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

MODEL_KEYS = ("lr", "rf", "xgb")
METRIC_KEYS = ("recall", "precision", "f1", "roc_auc", "pr_auc", "confusion_matrix")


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
    """Tính chỉ số trên tập test và xuất file kết quả đúng schema của nhóm."""

    def compute_metrics(
        self,
        y_true,
        proba,
        threshold: float = config.DEFAULT_DECISION_THRESHOLD,
    ) -> dict:
        """Tính Recall, Precision, F1, ROC-AUC, PR-AUC và confusion matrix cho lớp Dropout (1).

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

    @staticmethod
    def _validate_metrics_payload(metrics_by_model: Mapping[str, Mapping]) -> dict:
        """Kiểm tra schema JSON của ba mô hình trước khi ghi file."""
        if not isinstance(metrics_by_model, Mapping):
            raise TypeError("metrics_by_model phải là mapping {lr, rf, xgb}.")
        missing_models = [name for name in MODEL_KEYS if name not in metrics_by_model]
        extra_models = [name for name in metrics_by_model if name not in MODEL_KEYS]
        if missing_models or extra_models:
            raise ValueError(
                f"metrics_by_model phải có đúng ba khóa {MODEL_KEYS}; "
                f"thiếu={missing_models}, thừa={extra_models}."
            )

        payload = {}
        for model_name in MODEL_KEYS:
            values = metrics_by_model[model_name]
            if not isinstance(values, Mapping):
                raise TypeError(f"metrics của '{model_name}' phải là mapping.")
            missing_metrics = [key for key in METRIC_KEYS if key not in values]
            if missing_metrics:
                raise ValueError(f"metrics của '{model_name}' thiếu các trường: {missing_metrics}.")

            item = {}
            for key in METRIC_KEYS[:-1]:
                try:
                    value = float(values[key])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{model_name}.{key} phải là số trong [0, 1].") from exc
                if not np.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(f"{model_name}.{key} phải là số hữu hạn trong [0, 1].")
                item[key] = round(value, 4)

            matrix = np.asarray(values["confusion_matrix"])
            if matrix.shape != (2, 2) or not np.issubdtype(matrix.dtype, np.number):
                raise ValueError(
                    f"{model_name}.confusion_matrix phải là ma trận số 2x2 theo thứ tự [[TN, FP], [FN, TP]]."
                )
            if not np.isfinite(matrix.astype(float)).all() or (matrix < 0).any():
                raise ValueError(f"{model_name}.confusion_matrix không được chứa số âm/không hữu hạn.")
            if not np.equal(matrix, np.floor(matrix)).all():
                raise ValueError(f"{model_name}.confusion_matrix phải chứa số nguyên.")
            item["confusion_matrix"] = matrix.astype(int).tolist()
            payload[model_name] = item
        return payload

    def export_metrics(self, metrics_by_model: dict, path=config.METRICS_JSON) -> None:
        """L5: ghi metrics.json theo schema {lr, rf, xgb}, UTF-8, tiếng Việt không bị escape."""
        payload = self._validate_metrics_payload(metrics_by_model)
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    def export_test_predictions(
        self,
        y_true,
        probas: Mapping[str, object],
        path=config.TEST_PREDICTIONS_CSV,
    ) -> None:
        """L5: ghi một dòng cho mỗi mẫu test, đúng thứ tự cột y_true/proba_lr/proba_rf/proba_xgb."""
        if not isinstance(probas, Mapping):
            raise TypeError("probas phải là mapping chứa xác suất của lr, rf và xgb.")
        missing_models = [name for name in MODEL_KEYS if name not in probas]
        extra_models = [name for name in probas if name not in MODEL_KEYS]
        if missing_models or extra_models:
            raise ValueError(
                f"probas phải có đúng ba khóa {MODEL_KEYS}; thiếu={missing_models}, thừa={extra_models}."
            )

        first_y, first_p = _validate_binary_inputs(y_true, probas[MODEL_KEYS[0]])
        columns = {"y_true": first_y}
        for model_name in MODEL_KEYS:
            y_checked, p_checked = _validate_binary_inputs(y_true, probas[model_name])
            if not np.array_equal(y_checked, first_y):
                raise ValueError("Các vector nhãn trong quá trình kiểm tra phải nhất quán.")
            if p_checked.size != first_p.size:
                raise ValueError(f"probas['{model_name}'] không có cùng số mẫu với y_true.")
            columns[f"proba_{model_name}"] = p_checked

        output = pd.DataFrame(columns, columns=["y_true", "proba_lr", "proba_rf", "proba_xgb"])
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output.to_csv(output_path, index=False, encoding="utf-8")
