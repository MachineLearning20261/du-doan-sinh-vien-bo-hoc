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
from pandas.api.types import is_numeric_dtype
from sklearn.model_selection import train_test_split

from src import config

NEGATIVE_LABELS = ("Enrolled", "Graduate")   # gộp thành 0


class DataLoader:
    """Đọc CSV gốc, gộp nhãn nhị phân và chia train/test phân tầng."""

    def load_raw(self, path=config.DATA_RAW) -> pd.DataFrame:
        """Đọc CSV gốc và trả về DataFrame.

        - sep=None + engine="python": tự nhận ';' (bản UCI) hoặc ',' (bản Kaggle).
        - encoding="utf-8-sig": bỏ ký tự BOM ở đầu file (file hiện tại có BOM, nếu không cột đầu
          sẽ thành "\\ufeffMarital status").
        - strip() tên cột vì một số bản có khoảng trắng/tab thừa.
        """
        df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
        df.columns = df.columns.str.strip()
        if config.TARGET_COL not in df.columns:
            raise ValueError(f"Không thấy cột nhãn '{config.TARGET_COL}' trong {path}")
        if not is_numeric_dtype(df[config.TARGET_COL]):
            df[config.TARGET_COL] = df[config.TARGET_COL].str.strip()
        return df

    def label_distribution(self, df: pd.DataFrame) -> pd.DataFrame:
        """Số lượng và tỷ lệ từng nhãn, trước và sau khi gộp 2 lớp.

        Trả về DataFrame cột: nhom ("3 lớp" / "2 lớp"), nhan, so_luong, ty_le (0..1).
        Nhận được cả df gốc (nhãn chữ) lẫn df đã gộp (nhãn 0/1, khi đó chỉ có phần "2 lớp").
        """
        target = df[config.TARGET_COL]
        parts = []
        if not is_numeric_dtype(target):
            counts = target.value_counts()
            parts.append(pd.DataFrame({"nhom": "3 lớp", "nhan": counts.index, "so_luong": counts.values}))
            binary = (target == config.TARGET_POSITIVE).astype(int)
        else:
            binary = target.astype(int)
        counts = binary.value_counts().reindex([1, 0], fill_value=0)
        names = {1: "Bỏ học (1)", 0: "Không bỏ học (0)"}
        parts.append(pd.DataFrame({"nhom": "2 lớp", "nhan": [names[i] for i in counts.index],
                                   "so_luong": counts.values}))
        out = pd.concat(parts, ignore_index=True)
        out["ty_le"] = (out["so_luong"] / len(df)).round(4)
        return out

    def quick_check(self, df: pd.DataFrame) -> dict:
        """Xác nhận nhanh dữ liệu sạch: {"n_rows", "n_cols", "n_missing", "n_duplicates"}. Kỳ vọng 0 thiếu, 0 trùng."""
        return {
            "n_rows": int(df.shape[0]),
            "n_cols": int(df.shape[1]),
            "n_missing": int(df.isna().sum().sum()),
            "n_duplicates": int(df.duplicated().sum()),
        }

    def binarize_target(self, df: pd.DataFrame) -> pd.DataFrame:
        """Gộp nhãn: "Dropout" -> 1, "Enrolled" / "Graduate" -> 0 (xem sheet Quy ước). Không sửa df đầu vào."""
        target = df[config.TARGET_COL]
        unknown = set(target.unique()) - {config.TARGET_POSITIVE, *NEGATIVE_LABELS}
        if unknown:
            raise ValueError(f"Nhãn lạ trong cột '{config.TARGET_COL}': {sorted(map(str, unknown))}")
        out = df.copy()
        out[config.TARGET_COL] = (target == config.TARGET_POSITIVE).astype(int)
        return out

    def split(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Chia 80/20 phân tầng theo config.TARGET_COL, random_state = config.RANDOM_STATE."""
        train, test = train_test_split(
            df,
            test_size=config.TEST_SIZE,
            stratify=df[config.TARGET_COL],
            random_state=config.RANDOM_STATE,
        )
        return train.reset_index(drop=True), test.reset_index(drop=True)

    def save_split(self, train: pd.DataFrame, test: pd.DataFrame) -> None:
        """Lưu ra config.TRAIN_CSV và config.TEST_CSV (index=False)."""
        config.TRAIN_CSV.parent.mkdir(parents=True, exist_ok=True)
        train.to_csv(config.TRAIN_CSV, index=False)
        test.to_csv(config.TEST_CSV, index=False)

    def load_split(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Đọc lại train/test đã lưu. Mọi người dùng hàm này, không tự chia lại."""
        if not (config.TRAIN_CSV.exists() and config.TEST_CSV.exists()):
            raise FileNotFoundError("Chưa có train/test. Chạy: python -m src.data_loader")
        return pd.read_csv(config.TRAIN_CSV), pd.read_csv(config.TEST_CSV)


if __name__ == "__main__":
    # Chạy riêng M1 (ở thư mục gốc dự án):  python -m src.data_loader
    loader = DataLoader()
    raw = loader.load_raw()
    print("Kiểm tra nhanh:", loader.quick_check(raw))
    print(loader.label_distribution(raw).to_string(index=False))
    tr, te = loader.split(loader.binarize_target(raw))
    loader.save_split(tr, te)
    print(f"Đã lưu train {tr.shape} -> {config.TRAIN_CSV.relative_to(config.ROOT)}")
    print(f"Đã lưu test  {te.shape} -> {config.TEST_CSV.relative_to(config.ROOT)}")
    print("Tỷ lệ Bỏ học: train %.4f · test %.4f" % (tr[config.TARGET_COL].mean(), te[config.TARGET_COL].mean()))
