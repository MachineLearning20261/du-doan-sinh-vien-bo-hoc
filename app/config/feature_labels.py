"""
Tên tiếng Việt, nhóm đặc trưng và bảng mã -> nghĩa cho các cột của dataset.

Phụ trách : Dũng
Việc      : D1 (Ngày 1)
Tiên quyết: T1
Mở khóa   : D2, D3, T2, V4
Phục vụ   : tính năng 1, 4 (form nhập), 6, 7. Chỉ dùng để HIỂN THỊ, code vẫn dùng tên cột gốc tiếng Anh.

TODO (Dũng):
- Đối chiếu tên cột với header thật của data/raw/dataset.csv (strip khoảng trắng).
- Điền CODE_MAPS cho các cột mã còn thiếu, lấy từ trang mô tả dataset.
"""

# Nhóm đặc trưng -> {tên cột gốc: tên tiếng Việt}. Thứ tự ở đây là thứ tự hiện trên form.
FEATURE_GROUPS: dict[str, dict[str, str]] = {
    "Học tập và quá trình đào tạo": {
        "Previous qualification": "Trình độ học vấn trước đó",
        "Application mode": "Phương thức nộp hồ sơ",
        "Application order": "Thứ tự nguyện vọng",
        "Course": "Chuyên ngành đăng ký",
        "Daytime/evening attendance": "Học ban ngày / buổi tối",
        "Curricular units 1st sem (credited)": "HK1 · số môn được công nhận",
        "Curricular units 1st sem (enrolled)": "HK1 · số môn đăng ký",
        "Curricular units 1st sem (evaluations)": "HK1 · số môn tham gia đánh giá",
        "Curricular units 1st sem (approved)": "HK1 · số môn qua",
        "Curricular units 1st sem (grade)": "HK1 · điểm trung bình (thang 20)",
        "Curricular units 1st sem (without evaluations)": "HK1 · số môn không có đánh giá",
        "Curricular units 2nd sem (credited)": "HK2 · số môn được công nhận",
        "Curricular units 2nd sem (enrolled)": "HK2 · số môn đăng ký",
        "Curricular units 2nd sem (evaluations)": "HK2 · số môn tham gia đánh giá",
        "Curricular units 2nd sem (approved)": "HK2 · số môn qua",
        "Curricular units 2nd sem (grade)": "HK2 · điểm trung bình (thang 20)",
        "Curricular units 2nd sem (without evaluations)": "HK2 · số môn không có đánh giá",
    },
    "Nhân khẩu học và cá nhân": {
        "Gender": "Giới tính",
        "Age at enrollment": "Tuổi lúc nhập học",
        "Marital status": "Tình trạng hôn nhân",
        "Nacionality": "Quốc tịch",
        "International": "Sinh viên quốc tế",
        "Educational special needs": "Nhu cầu giáo dục đặc biệt",
    },
    "Kinh tế – xã hội": {
        "Mother's qualification": "Trình độ học vấn của mẹ",
        "Father's qualification": "Trình độ học vấn của bố",
        "Mother's occupation": "Nghề nghiệp của mẹ",
        "Father's occupation": "Nghề nghiệp của bố",
        "Displaced": "Sống xa nhà",
        "Debtor": "Đang nợ",
        "Tuition fees up to date": "Đóng học phí đúng hạn",
        "Scholarship holder": "Có học bổng",
        "Unemployment rate": "Tỷ lệ thất nghiệp (%)",
        "Inflation rate": "Tỷ lệ lạm phát (%)",
        "GDP": "Tăng trưởng GDP",
    },
}

FEATURE_LABELS: dict[str, str] = {col: vi for group in FEATURE_GROUPS.values() for col, vi in group.items()}

_YES_NO = {1: "Có", 0: "Không"}

# Cột mã -> {mã: nghĩa}. Form dùng để hiện selectbox thay vì ô nhập số.
CODE_MAPS: dict[str, dict[int, str]] = {
    "Gender": {1: "Nam", 0: "Nữ"},
    "Daytime/evening attendance": {1: "Ban ngày", 0: "Buổi tối"},
    "International": _YES_NO,
    "Educational special needs": _YES_NO,
    "Displaced": _YES_NO,
    "Debtor": _YES_NO,
    "Tuition fees up to date": _YES_NO,
    "Scholarship holder": _YES_NO,
    # TODO (Dũng): "Course", "Application mode", "Previous qualification", "Mother's qualification",
    # "Father's qualification", "Mother's occupation", "Father's occupation", "Nacionality", "Marital status"
}

TARGET_LABELS = {"Dropout": "Bỏ học", "Enrolled": "Đang học", "Graduate": "Đã tốt nghiệp", 1: "Bỏ học", 0: "Không bỏ học"}


def label(col: str) -> str:
    """Tên tiếng Việt của một cột; chưa có thì trả lại tên gốc."""
    return FEATURE_LABELS.get(col, col)
