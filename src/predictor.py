"""
Cầu nối giữa mô hình và app. App gọi lớp này, không gọi trực tiếp sklearn hay SHAP.

Phụ trách : Linh
Việc      : L4 (Ngày 2). explain(), predict_batch(); predict_proba() và risk_level() đã có trong khung.
Tiên quyết: L4 cần L3
Mở khóa   : T4, D4
Phục vụ   : tính năng 4 (dự đoán 1 sinh viên), 5 (giải thích), 6 (dự đoán hàng loạt)

Quy ước:
- Xác suất trả về là P(Dropout=1 | X), theo sheet "Quy ước".
- Cột MSSV/Target không được đưa vào mô hình.
- Mức rủi ro lấy từ src.config: Thấp < 30%; Trung bình 30%–<60%; Cao >=60%.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config
from src.explainer import Explainer
from src.preprocessor import FEATURE_COLS, check_columns


class DropoutPredictor:
    """Nạp một Pipeline, dự đoán xác suất bỏ học, xếp mức rủi ro và giải thích."""

    def __init__(self, model_path=config.MODEL_FILES["best"], background: pd.DataFrame | None = None):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Không tìm thấy mô hình: {model_path}")
        self.pipeline = joblib.load(model_path)
        if not hasattr(self.pipeline, "named_steps") or not {"preprocessor", "model"}.issubset(self.pipeline.named_steps):
            raise ValueError("Mô hình phải là sklearn Pipeline có hai bước 'preprocessor' và 'model'.")
        self.background = background
        self._explainer: Explainer | None = None

    def _expected_input_columns(self) -> list[str]:
        preprocessor = self.pipeline.named_steps["preprocessor"]
        names = getattr(preprocessor, "feature_names_in_", None)
        if names is not None:
            return [str(name) for name in names]
        return list(FEATURE_COLS)

    @staticmethod
    def _coerce_frame(df: pd.DataFrame | pd.Series) -> pd.DataFrame:
        if isinstance(df, pd.Series):
            df = df.to_frame().T
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Đầu vào phải là pandas.DataFrame hoặc pandas.Series.")
        frame = df.copy()
        frame.columns = frame.columns.astype(str).str.replace("\ufeff", "", regex=False).str.strip()
        return frame

    def _model_frame(self, df: pd.DataFrame | pd.Series) -> pd.DataFrame:
        frame = self._coerce_frame(df)
        # Cột định danh và nhãn thật chỉ phục vụ hiển thị/đối chiếu, tuyệt đối không đưa vào mô hình.
        frame = frame.drop(columns=[config.ID_COL, config.TARGET_COL], errors="ignore")
        check_columns(frame)
        expected = self._expected_input_columns()
        missing = [name for name in expected if name not in frame.columns]
        required_missing = [name for name in missing if name in FEATURE_COLS]
        if required_missing:
            raise ValueError(f"Thiếu đặc trưng bắt buộc cho mô hình: {required_missing}")
        if missing:
            preprocessor = self.pipeline.named_steps["preprocessor"]
            # Pipeline M2/M3 được fit trên 36 cột gốc, nhưng ColumnTransformer có remainder='drop'
            # và chỉ sử dụng 32 FEATURE_COLS. Form theo proposal có thể chỉ gửi 32 cột; thêm 0
            # cho các cột bị loại để đáp ứng schema sklearn, không làm thay đổi đầu vào thực của model.
            if getattr(preprocessor, "remainder", None) != "drop":
                raise ValueError(f"Thiếu các cột đầu vào mà mô hình yêu cầu: {missing}")
            for name in missing:
                frame[name] = 0
        return frame.loc[:, expected].copy()

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Trả vector xác suất BỎ HỌC (lớp 1) cho từng dòng."""
        model_df = self._model_frame(df)
        raw = np.asarray(self.pipeline.predict_proba(model_df), dtype=float)
        classes = np.asarray(self.pipeline.named_steps["model"].classes_)
        positive_index = np.flatnonzero(classes == 1)
        if positive_index.size != 1:
            raise ValueError(f"Mô hình phải có đúng một lớp dương 1 (Dropout); classes_={classes.tolist()}.")
        probabilities = raw[:, int(positive_index[0])]
        if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
            raise ValueError("Mô hình trả xác suất không hợp lệ (phải nằm trong [0, 1]).")
        return probabilities

    @staticmethod
    def risk_level(p: float) -> str:
        """Thấp / Trung bình / Cao theo ngưỡng trong src.config."""
        p = float(p)
        if not np.isfinite(p) or not 0 <= p <= 1:
            raise ValueError("Xác suất rủi ro phải là số hữu hạn trong [0, 1].")
        if p < config.RISK_LOW_MAX:
            return "Thấp"
        if p < config.RISK_MEDIUM_MAX:
            return "Trung bình"
        return "Cao"

    def _get_background(self) -> pd.DataFrame:
        if self.background is not None:
            return self._coerce_frame(self.background)

        train_path = Path(config.TRAIN_CSV)
        if not train_path.exists():
            raise FileNotFoundError(
                f"Chưa có background cho SHAP và không tìm thấy {train_path}. "
                "Hãy chạy M1 để tạo data/processed/train.csv hoặc truyền background vào DropoutPredictor."
            )
        background = pd.read_csv(train_path)
        background = background.drop(columns=[config.TARGET_COL, config.ID_COL], errors="ignore")
        return background.sample(n=min(100, len(background)), random_state=config.RANDOM_STATE)

    def _get_explainer(self) -> Explainer:
        if self._explainer is None:
            self._explainer = Explainer(self.pipeline, self._get_background())
        return self._explainer

    def explain(self, row: pd.DataFrame, top_k: int = 10) -> pd.DataFrame:
        """Trả bảng feature, value, shap cho một sinh viên; SHAP được tính cho lớp Dropout (1)."""
        model_row = self._model_frame(row)
        if len(model_row) != 1:
            raise ValueError(f"explain() chỉ nhận đúng một sinh viên, nhận được {len(model_row)} dòng.")
        return self._get_explainer().explain_one(model_row, top_k=top_k)

    def predict_batch(self, df: pd.DataFrame, id_col: str = config.ID_COL, top_k: int = 2) -> pd.DataFrame:
        """Dự đoán hàng loạt, trả MSSV, xac_suat, muc_rui_ro, yeu_to_chinh; sắp theo xác suất giảm dần."""
        frame = self._coerce_frame(df)
        if frame.empty:
            raise ValueError("File dự đoán hàng loạt không có dòng dữ liệu.")
        if id_col not in frame.columns:
            raise ValueError(f"File dự đoán hàng loạt phải có cột định danh '{id_col}'.")
        ids = frame[id_col].reset_index(drop=True)
        if ids.isna().any():
            raise ValueError(f"Cột định danh '{id_col}' không được chứa giá trị rỗng.")

        features = frame.drop(columns=[id_col, config.TARGET_COL], errors="ignore")
        probabilities = self.predict_proba(features)
        risk_levels = [self.risk_level(p) for p in probabilities]
        main_factors = self._get_explainer().top_factors(features, k=top_k)

        result = pd.DataFrame({
            id_col: ids,
            "xac_suat": probabilities,
            "muc_rui_ro": risk_levels,
            "yeu_to_chinh": main_factors,
        })
        return result.sort_values("xac_suat", ascending=False, kind="stable").reset_index(drop=True)
