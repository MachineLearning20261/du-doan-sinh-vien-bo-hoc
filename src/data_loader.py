"""
Đọc dữ liệu, kiểm tra phân bố nhãn, gộp nhãn nhị phân và chia train/test.

Phụ trách : Mạnh
Việc      : M1 (Ngày 1)
Tiên quyết: T1 (repo có data/raw/dataset.csv)
Mở khóa   : M2, T3 (cần test.csv để lấy sinh viên ngẫu nhiên)
Phục vụ   : Lõi · tính năng 1 có thể dùng label_distribution() và quick_check()
Đầu ra    : data/processed/train.csv, data/processed/test.csv
"""
from __future__ import annotations

import pandas as pd

from src import config


class DataLoader:
    """Đọc CSV gốc, gộp nhãn nhị phân và chia train/test phân tầng."""

    def load_raw(self, path=config.DATA_RAW) -> pd.DataFrame:
        """Đọc CSV gốc và trả về DataFrame.

        Gợi ý:
        - Bản UCI dùng dấu ';', bản Kaggle dùng ','. Dùng pd.read_csv(path, sep=None, engine="python")
          để pandas tự nhận dấu phân cách.
        - strip() tên cột, vì một số bản có khoảng trắng/tab thừa (vd "Daytime/evening attendance\\t").
        - Đếm số cột: 35 cột thì KHÔNG có "Admission grade" và "Previous qualification (grade)".
        """
        raise NotImplementedError("TODO (Mạnh, M1)")

    def label_distribution(self, df: pd.DataFrame) -> pd.DataFrame:
        """Số lượng và tỷ lệ của từng nhãn gốc (Dropout / Enrolled / Graduate) và sau khi gộp 2 lớp.

        Kết quả quyết định cách xử lý mất cân bằng ở M3, M4. Trang 1 (D2) hiển thị bảng này.
        """
        raise NotImplementedError("TODO (Mạnh, M1)")

    def quick_check(self, df: pd.DataFrame) -> dict:
        """Xác nhận nhanh dữ liệu sạch: {"n_rows", "n_cols", "n_missing", "n_duplicates"}. Kỳ vọng 0 thiếu, 0 trùng."""
        raise NotImplementedError("TODO (Mạnh, M1)")

    def binarize_target(self, df: pd.DataFrame) -> pd.DataFrame:
        """Gộp nhãn: "Dropout" -> 1, "Enrolled" / "Graduate" -> 0 (xem sheet Quy ước)."""
        raise NotImplementedError("TODO (Mạnh, M1)")

    def split(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Chia 80/20 phân tầng theo config.TARGET_COL, random_state = config.RANDOM_STATE."""
        raise NotImplementedError("TODO (Mạnh, M1)")

    def save_split(self, train: pd.DataFrame, test: pd.DataFrame) -> None:
        """Lưu ra config.TRAIN_CSV và config.TEST_CSV (index=False)."""
        raise NotImplementedError("TODO (Mạnh, M1)")

    def load_split(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Đọc lại train/test đã lưu. Mọi người dùng hàm này, không tự chia lại."""
        raise NotImplementedError("TODO (Mạnh, M1)")
