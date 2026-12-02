"""
Tiền xử lý: biến các cột gốc thành vector đặc trưng cho mô hình.

Phụ trách : Mạnh
Việc      : M2 (Ngày 1)
Tiên quyết: M1
Mở khóa   : M3, L3
Phục vụ   : Lõi (bước "preprocessor" trong Pipeline của mọi mô hình)
Nguyên tắc: Mọi biến đổi nằm trong ColumnTransformer, đặt trong Pipeline
            -> chỉ fit trên tập train -> không rò rỉ dữ liệu sang tập test.

Danh sách cột khớp slide "3 nhóm đặc trưng" và bản UCI 37 cột (mã gốc, không phải bản Kaggle đánh số lại).
Cột KHÔNG có trong 4 danh sách bị bỏ (remainder="drop"): Marital status, Daytime/evening attendance,
Scholarship holder, Debtor. train/test.csv vẫn giữ đủ cột, chỉ mô hình không dùng.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# One-Hot Encoding: biến mục không có thứ tự
ONE_HOT_COLS = [
    "Course",                # Chuyên ngành đăng ký
    "Application mode",      # Phương thức nộp hồ sơ
    "Mother's occupation",
    "Father's occupation",
    "Nacionality",           # tên cột gốc viết sai chính tả như vậy
]

# Ordinal Encoding: trình độ học vấn
ORDINAL_COLS = [
    "Previous qualification",
    "Mother's qualification",
    "Father's qualification",
]

# Mã gốc (bản UCI) KHÔNG xếp theo cấp học, nên tự ánh xạ sang thang 0..4:
# 0 Tiểu học trở xuống · 1 Chưa xong THPT · 2 Xong THPT / khóa nghề sau THPT · 3 Đại học · 4 Sau đại học
# Hệ Bồ Đào Nha: lớp 1–9 là giáo dục cơ bản, lớp 10–12 là THPT.
QUALIFICATION_LEVEL: dict[int, int] = {
    # 0 · Tiểu học trở xuống
    35: 0,   # Không biết đọc, viết
    36: 0,   # Biết đọc nhưng chưa học hết lớp 4
    37: 0,   # Giáo dục cơ bản chu kỳ 1 (lớp 4/5)
    # 1 · Đã qua tiểu học nhưng chưa tốt nghiệp THPT
    11: 1,   # Lớp 7 (hệ cũ)
    26: 1,   # Lớp 7
    30: 1,   # Lớp 8
    29: 1,   # Lớp 9, chưa hoàn thành
    38: 1,   # Giáo dục cơ bản chu kỳ 2 (lớp 6/7/8)
    19: 1,   # Giáo dục cơ bản chu kỳ 3 (lớp 9/10/11) hoặc tương đương
    14: 1,   # Lớp 10
    15: 1,   # Lớp 10, chưa hoàn thành
    10: 1,   # Lớp 11, chưa hoàn thành
    12: 1,   # Khác, lớp 11
    9: 1,    # Lớp 12, chưa hoàn thành
    13: 1,   # Năm 2 khóa THPT bổ túc
    25: 1,   # Khóa THPT bổ túc, chưa hoàn thành
    # 2 · Tốt nghiệp THPT hoặc khóa nghề / kỹ thuật sau THPT
    1: 2,    # Tốt nghiệp THPT
    20: 2,   # Khóa THPT bổ túc
    27: 2,   # Chu kỳ 2 khóa THPT phổ thông
    18: 2,   # Khóa thương mại phổ thông
    22: 2,   # Khóa kỹ thuật – nghề
    31: 2,   # Khóa Quản trị và Thương mại phổ thông
    33: 2,   # Khóa bổ túc Kế toán và Quản trị
    39: 2,   # Khóa chuyên sâu công nghệ
    42: 2,   # Khóa kỹ thuật bậc cao
    6: 2,    # Có theo học đại học nhưng chưa tốt nghiệp
    # 3 · Đại học
    2: 3,    # Cử nhân (bachelor)
    3: 3,    # Bằng đại học (degree)
    40: 3,   # Đại học chu kỳ 1
    41: 3,   # Khóa học chuyên sâu bậc đại học
    # 4 · Sau đại học
    4: 4,    # Thạc sĩ
    43: 4,   # Thạc sĩ chu kỳ 2
    5: 4,    # Tiến sĩ
    44: 4,   # Tiến sĩ chu kỳ 3
    # 34 (Không rõ) cố ý không ánh xạ -> NaN -> điền giá trị phổ biến nhất ở bước sau
}

# Nhị phân: đã là 0/1, giữ nguyên (passthrough)
BINARY_COLS = [
    "Gender",
    "International",
    "Educational special needs",
    "Displaced",
    "Tuition fees up to date",
]

# Số liên tục: chuẩn hóa Z-score (StandardScaler)
NUMERIC_COLS = [
    "Previous qualification (grade)",   # chỉ có ở bản UCI 37 cột
    "Admission grade",                  # chỉ có ở bản UCI 37 cột
    "Application order",
    "Age at enrollment",
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
]

FEATURE_COLS = ONE_HOT_COLS + ORDINAL_COLS + BINARY_COLS + NUMERIC_COLS   # 32 cột mô hình dùng


def map_qualification(X: pd.DataFrame) -> pd.DataFrame:
    """Đổi mã trình độ học vấn sang cấp học 0..4. Mã không có trong bảng -> NaN.

    Phải là hàm cấp module (không dùng lambda) để joblib lưu / nạp được Pipeline.
    """
    return pd.DataFrame(X).apply(lambda col: col.map(QUALIFICATION_LEVEL)).astype(float)


def check_columns(df: pd.DataFrame) -> None:
    """Báo lỗi rõ ràng nếu thiếu cột (vd đang dùng nhầm bản Kaggle 35 cột)."""
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Thiếu {len(missing)} cột cho mô hình: {missing}. "
                         "Kiểm tra data/raw/dataset.csv có phải bản UCI 37 cột không.")


def build_preprocessor() -> ColumnTransformer:
    """ColumnTransformer gồm 4 nhánh, cột ngoài 4 danh sách bị bỏ:

    - OneHotEncoder(handle_unknown="ignore")        cho ONE_HOT_COLS (mã lạ lúc dự đoán -> toàn 0, không lỗi)
    - ánh xạ QUALIFICATION_LEVEL + điền mã "không rõ"  cho ORDINAL_COLS
    - "passthrough"                                  cho BINARY_COLS
    - StandardScaler()                               cho NUMERIC_COLS
    """
    ordinal = Pipeline([
        ("map", FunctionTransformer(map_qualification, feature_names_out="one-to-one")),
        ("impute", SimpleImputer(strategy="most_frequent")),
    ])
    return ColumnTransformer(
        transformers=[
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ONE_HOT_COLS),
            ("ordinal", ordinal, ORDINAL_COLS),
            ("binary", "passthrough", BINARY_COLS),
            ("numeric", StandardScaler(), NUMERIC_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
