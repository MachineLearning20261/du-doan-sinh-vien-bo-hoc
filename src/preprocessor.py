"""
Tiền xử lý: biến các cột gốc thành vector đặc trưng cho mô hình.

Phụ trách : Mạnh
Việc      : M2 (Ngày 1)
Tiên quyết: M1
Mở khóa   : M3, L3
Phục vụ   : Lõi (bước "preprocessor" trong Pipeline của mọi mô hình)
Nguyên tắc: Mọi biến đổi nằm trong ColumnTransformer, đặt trong Pipeline
            -> chỉ fit trên tập train -> không rò rỉ dữ liệu sang tập test.

TODO: đối chiếu tên cột dưới đây với header thật của data/raw/dataset.csv.
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer

# One-Hot Encoding: biến mục không có thứ tự
ONE_HOT_COLS = [
    "Course",                # Chuyên ngành đăng ký
    "Application mode",      # Phương thức nộp hồ sơ
    "Mother's occupation",
    "Father's occupation",
    "Nacionality",           # tên cột gốc viết sai chính tả như vậy
    "Marital status",        # không có trong slide, cân nhắc giữ hay bỏ
]

# Ordinal Encoding: trình độ học vấn
ORDINAL_COLS = [
    "Previous qualification",
    "Mother's qualification",
    "Father's qualification",
]

# Mã gốc trong dataset KHÔNG xếp theo cấp học, nên phải tự ánh xạ sang thang 0..4:
# 0 Tiểu học · 1 THCS · 2 THPT · 3 Đại học · 4 Sau đại học
QUALIFICATION_LEVEL: dict[int, int] = {
    # mã gốc: cấp học  (TODO Mạnh: điền đủ theo trang mô tả dataset)
}

# Nhị phân: đã là 0/1, giữ nguyên (passthrough)
BINARY_COLS = [
    "Gender",
    "International",
    "Educational special needs",
    "Displaced",
    "Debtor",
    "Tuition fees up to date",
    "Scholarship holder",
    "Daytime/evening attendance",
]

# Số liên tục: chuẩn hóa Z-score (StandardScaler)
NUMERIC_COLS = [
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
    # "Previous qualification (grade)",  # chỉ có ở bản UCI 37 cột
    # "Admission grade",                 # chỉ có ở bản UCI 37 cột
]


def build_preprocessor() -> ColumnTransformer:
    """Trả về ColumnTransformer gồm:

    - OneHotEncoder(handle_unknown="ignore")  cho ONE_HOT_COLS
    - FunctionTransformer ánh xạ QUALIFICATION_LEVEL  cho ORDINAL_COLS
    - "passthrough"  cho BINARY_COLS
    - StandardScaler()  cho NUMERIC_COLS

    Nhớ đặt verbose_feature_names_out=False để tên đặc trưng dễ đọc khi giải thích bằng SHAP.
    """
    raise NotImplementedError("TODO (Mạnh, M2)")
