"""
Giải thích mô hình bằng SHAP.

Phụ trách : Linh
Việc      : L3 (Ngày 2) giải thích một sinh viên + toàn cục
Tiên quyết: M2 (LinearExplainer cho Logistic Regression) và M3 (TreeExplainer cho RF, XGBoost)
Mở khóa   : L4, T4
Phục vụ   : tính năng 5 (giải thích một sinh viên), tính năng 6 (yếu tố chính), tính năng 7 (yếu tố chung)

Quy ước:
- Lớp dương 1 = Dropout (Bỏ học), theo sheet "Quy ước".
- SHAP được tính trên đầu ra gốc của mô hình; không diễn giải SHAP như phần trăm xác suất.
- Các SHAP value thuộc nhiều cột One-Hot được CỘNG về cột gốc để giữ tính cộng được.
- global_importance tính mean(|SHAP đã gộp|) trên các sinh viên.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src import config
from src.preprocessor import FEATURE_COLS, check_columns


class Explainer:
    """Bọc SHAP cho một sklearn Pipeline đã huấn luyện."""

    def __init__(self, pipeline: Pipeline, background: pd.DataFrame):
        if not hasattr(pipeline, "named_steps"):
            raise TypeError("pipeline phải là sklearn Pipeline có các bước 'preprocessor' và 'model'.")
        if "preprocessor" not in pipeline.named_steps or "model" not in pipeline.named_steps:
            raise ValueError("Pipeline phải có đúng các bước tên 'preprocessor' và 'model'.")

        try:
            import shap
        except ImportError as exc:  # pragma: no cover - dependency message
            raise ImportError("Thiếu thư viện SHAP. Cài bằng: python -m pip install shap") from exc

        self.pipeline = pipeline
        self.preprocessor = pipeline.named_steps["preprocessor"]
        self.model = pipeline.named_steps["model"]
        self._input_columns = self._get_input_columns()

        background_df = self._prepare_raw_frame(background)
        if background_df.empty:
            raise ValueError("background không được rỗng.")
        # Giữ background gọn và có thể tái lập để SHAP chạy ổn định hơn.
        if len(background_df) > 100:
            background_df = background_df.sample(n=100, random_state=42)
        self.background = background_df.reset_index(drop=True)
        background_matrix = self._transform(self.background)

        self.transformed_feature_names = self._get_transformed_feature_names()
        if len(self.transformed_feature_names) != background_matrix.shape[1]:
            raise ValueError(
                "Không khớp số cột sau tiền xử lý: "
                f"get_feature_names_out()={len(self.transformed_feature_names)}, "
                f"transform()={background_matrix.shape[1]}."
            )
        self._group_indices = self._build_group_indices(self.transformed_feature_names)

        # LR là mô hình tuyến tính; RF/XGBoost là mô hình cây.
        if hasattr(self.model, "coef_"):
            self._shap_explainer = shap.LinearExplainer(self.model, background_matrix)
        else:
            self._shap_explainer = shap.TreeExplainer(
                self.model,
                data=background_matrix,
                feature_perturbation="interventional",
            )
        self._base_value = self._select_positive_base_value(self._shap_explainer.expected_value)

    def _get_input_columns(self) -> list[str]:
        """Lấy đúng schema đầu vào mà preprocessor được fit, hỗ trợ cả dummy 32 cột và Pipeline M2/M3."""
        names = getattr(self.preprocessor, "feature_names_in_", None)
        if names is not None:
            return [str(name) for name in names]
        return list(FEATURE_COLS)

    def _prepare_raw_frame(self, data: pd.DataFrame) -> pd.DataFrame:
        if isinstance(data, pd.Series):
            data = data.to_frame().T
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Dữ liệu giải thích phải là pandas.DataFrame hoặc pandas.Series.")
        frame = data.copy()
        frame.columns = frame.columns.astype(str).str.replace("\ufeff", "", regex=False).str.strip()
        # Target / MSSV không phải đặc trưng đầu vào của mô hình.
        frame = frame.drop(
            columns=[c for c in (config.TARGET_COL, config.ID_COL) if c in frame.columns],
            errors="ignore",
        )
        check_columns(frame)
        missing = [col for col in self._input_columns if col not in frame.columns]
        required_missing = [col for col in missing if col in FEATURE_COLS]
        if required_missing:
            raise ValueError(f"Thiếu đặc trưng bắt buộc cho mô hình: {required_missing}")
        if missing:
            # M2/M3 fit ColumnTransformer trên DataFrame gốc 36 cột nhưng remainder='drop'
            # chỉ giữ 32 FEATURE_COLS. Cho phép form 32 cột: bổ sung giá trị trung tính cho
            # các cột bị loại để sklearn nhận đúng schema đã fit; các cột này không đi vào model.
            if getattr(self.preprocessor, "remainder", None) != "drop":
                raise ValueError(f"Thiếu cột đầu vào mà Pipeline yêu cầu: {missing}")
            for col in missing:
                frame[col] = 0
        return frame.loc[:, self._input_columns].copy()

    def _transform(self, frame: pd.DataFrame) -> np.ndarray:
        matrix = self.preprocessor.transform(frame)
        if hasattr(matrix, "toarray"):
            matrix = matrix.toarray()
        matrix = np.asarray(matrix, dtype=float)
        if matrix.ndim != 2:
            raise ValueError("Kết quả tiền xử lý phải là ma trận hai chiều.")
        if not np.isfinite(matrix).all():
            raise ValueError("Dữ liệu sau tiền xử lý chứa NaN hoặc giá trị vô hạn; kiểm tra bộ tiền xử lý.")
        return matrix

    def _get_transformed_feature_names(self) -> list[str]:
        try:
            return [str(x) for x in self.preprocessor.get_feature_names_out()]
        except Exception as exc:
            raise ValueError(
                "Preprocessor cần hỗ trợ get_feature_names_out() để gộp SHAP One-Hot về cột gốc."
            ) from exc

    @staticmethod
    def _build_group_indices(transformed_names: list[str]) -> dict[str, list[int]]:
        """Ánh xạ tên sau biến đổi (vd Course_1) về tên cột gốc (Course)."""
        groups = {name: [] for name in FEATURE_COLS}
        # Tên cột có thể chứa dấu cách/ký tự đặc biệt; ưu tiên prefix dài nhất.
        candidates = sorted(FEATURE_COLS, key=len, reverse=True)
        for idx, transformed_name in enumerate(transformed_names):
            cleaned = transformed_name.split("__")[-1]
            matched = None
            for original_name in candidates:
                if cleaned == original_name or cleaned.startswith(original_name + "_"):
                    matched = original_name
                    break
            if matched is None:
                raise ValueError(
                    f"Không thể ánh xạ đặc trưng sau tiền xử lý '{transformed_name}' "
                    "về FEATURE_COLS. Kiểm tra tên cột trong src/preprocessor.py."
                )
            groups[matched].append(idx)
        return groups

    @staticmethod
    def _select_positive_base_value(value: Any) -> float:
        arr = np.asarray(value, dtype=float)
        if arr.ndim == 0:
            return float(arr)
        flat = arr.reshape(-1)
        if flat.size >= 2:
            return float(flat[1])
        return float(flat[0])

    @staticmethod
    def _select_positive_shap_values(values: Any, n_rows: int, n_features: int) -> np.ndarray:
        """Chuẩn hóa các định dạng SHAP cũ/mới về ma trận (n_rows, n_features) của lớp 1."""
        if hasattr(values, "values"):
            values = values.values
        if isinstance(values, (list, tuple)):
            # SHAP phiên bản cũ trả một ma trận cho mỗi lớp.
            if len(values) == 2:
                values = values[1]
            elif len(values) == 1:
                values = values[0]
            else:
                raise ValueError(f"SHAP trả về {len(values)} đầu ra, không xác định được lớp Dropout (1).")

        arr = np.asarray(values, dtype=float)
        if arr.ndim == 1 and n_rows == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim == 3:
            # Định dạng phổ biến: (n_rows, n_features, n_classes).
            if arr.shape == (n_rows, n_features, 2):
                arr = arr[:, :, 1]
            # Một số phiên bản / model trả (n_classes, n_rows, n_features).
            elif arr.shape == (2, n_rows, n_features):
                arr = arr[1, :, :]
            # Hoặc (n_rows, n_classes, n_features).
            elif arr.shape == (n_rows, 2, n_features):
                arr = arr[:, 1, :]
            else:
                raise ValueError(f"Không nhận diện được shape SHAP cho phân lớp nhị phân: {arr.shape}.")
        if arr.shape != (n_rows, n_features):
            raise ValueError(
                f"SHAP trả shape {arr.shape}, kỳ vọng {(n_rows, n_features)} "
                "cho lớp Dropout (1)."
            )
        if not np.isfinite(arr).all():
            raise ValueError("SHAP trả về NaN hoặc giá trị vô hạn.")
        return arr

    def _compute_grouped_shap(self, rows: pd.DataFrame, chunk_size: int = 256) -> tuple[pd.DataFrame, np.ndarray]:
        frame = self._prepare_raw_frame(rows)
        if frame.empty:
            raise ValueError("Không có dòng dữ liệu để giải thích.")

        grouped_chunks = []
        for start in range(0, len(frame), chunk_size):
            chunk = frame.iloc[start:start + chunk_size]
            transformed = self._transform(chunk)
            raw_values = self._shap_explainer.shap_values(transformed)
            values = self._select_positive_shap_values(
                raw_values,
                n_rows=len(chunk),
                n_features=len(self.transformed_feature_names),
            )

            grouped = np.zeros((len(chunk), len(FEATURE_COLS)), dtype=float)
            feature_position = {name: idx for idx, name in enumerate(FEATURE_COLS)}
            # Cộng các SHAP contribution của One-Hot columns về đúng cột gốc.
            for original_name, transformed_indices in self._group_indices.items():
                if transformed_indices:
                    grouped[:, feature_position[original_name]] = values[:, transformed_indices].sum(axis=1)
            grouped_chunks.append(grouped)

        grouped_values = np.vstack(grouped_chunks)
        return frame, grouped_values

    @property
    def base_value(self) -> float:
        """Giá trị nền của đầu ra SHAP cho lớp Dropout (1); không phải xác suất phần trăm."""
        return self._base_value

    def explain_one(self, row: pd.DataFrame, top_k: int = 10) -> pd.DataFrame:
        """Trả feature, value, shap cho một sinh viên; sắp theo |SHAP| giảm dần."""
        if top_k < 1:
            raise ValueError("top_k phải là số nguyên >= 1.")
        frame, grouped = self._compute_grouped_shap(row)
        if len(frame) != 1:
            raise ValueError(f"explain_one chỉ nhận đúng 1 sinh viên, nhận được {len(frame)} dòng.")

        result = pd.DataFrame({
            "feature": FEATURE_COLS,
            "value": [frame.iloc[0][name] for name in FEATURE_COLS],
            "shap": grouped[0],
        })
        result["abs_shap"] = result["shap"].abs()
        result = result.sort_values("abs_shap", ascending=False, kind="stable").head(top_k)
        return result.drop(columns="abs_shap").reset_index(drop=True)

    @staticmethod
    def _format_value(value: Any) -> str:
        if pd.isna(value):
            return "N/A"
        if isinstance(value, (int, np.integer)):
            return str(int(value))
        if isinstance(value, (float, np.floating)):
            if float(value).is_integer():
                return str(int(value))
            return f"{float(value):.3g}"
        return str(value)

    def top_factors(self, rows: pd.DataFrame, k: int = 2) -> list[str]:
        """Mỗi dòng trả một chuỗi gồm tối đa k yếu tố có SHAP dương lớn nhất (làm tăng nguy cơ bỏ học)."""
        if k < 1:
            raise ValueError("k phải là số nguyên >= 1.")
        frame, grouped = self._compute_grouped_shap(rows)
        output: list[str] = []
        for row_idx, shap_row in enumerate(grouped):
            positive = np.flatnonzero(shap_row > 0)
            ranked = positive[np.argsort(shap_row[positive])[::-1]][:k]
            factors = [
                f"{FEATURE_COLS[idx]}={self._format_value(frame.iloc[row_idx][FEATURE_COLS[idx]])}"
                for idx in ranked
            ]
            output.append("; ".join(factors) if factors else "Không có yếu tố làm tăng nguy cơ nổi bật")
        return output

    def global_importance(self, X: pd.DataFrame) -> pd.DataFrame:
        """Trả feature, shap_mean_abs = mean(|SHAP đã gộp về cột gốc|), sắp giảm dần."""
        _, grouped = self._compute_grouped_shap(X)
        importance = np.mean(np.abs(grouped), axis=0)
        result = pd.DataFrame({"feature": FEATURE_COLS, "shap_mean_abs": importance})
        return result.sort_values("shap_mean_abs", ascending=False, kind="stable").reset_index(drop=True)


def build_feature_importance_table(rf_pipeline: Pipeline, lr_pipeline: Pipeline,
                                   shap_importance: pd.DataFrame) -> pd.DataFrame:
    """L5 (Ngày 3): ghép RF importance, SHAP và hệ số LR vào bảng kết quả chung."""
    raise NotImplementedError("TODO (Linh, L5 - Ngày 3)")
