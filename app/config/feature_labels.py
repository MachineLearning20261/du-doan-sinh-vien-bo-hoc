"""
Tên tiếng Việt, nhóm đặc trưng và bảng mã -> nghĩa cho các cột của dataset.

Phụ trách : Dũng
Việc      : D1 (Ngày 1)
Tiên quyết: T1
Mở khóa   : D2, D3, T2, V4
Phục vụ   : tính năng 1, 4 (form nhập), 6, 7. Chỉ dùng để HIỂN THỊ, code vẫn dùng tên cột gốc tiếng Anh.
Nguồn     : Bảng mô tả biến của UCI (dataset id 697), mã gốc, khớp data/raw/dataset.csv (37 cột).
Lưu ý     : FEATURE_GROUPS = đúng 32 cột mô hình dùng (src.preprocessor.FEATURE_COLS), chia 3 nhóm và
            đặt tên theo slide đề xuất (trang 24–27); 2 cột "số môn được công nhận" không có trong slide
            nhưng mô hình có dùng. OTHER_LABELS = 4 cột còn lại của CSV, mô hình KHÔNG dùng: chỉ để hiển thị
            ở trang 1, không đưa lên form. CODE_MAPS phủ mọi mã xuất hiện trong CSV.
            Tên các mức trình độ học vấn khớp ghi chú QUALIFICATION_LEVEL trong src/preprocessor.py.
"""

# Nhóm đặc trưng -> {tên cột gốc: tên tiếng Việt}. Thứ tự ở đây là thứ tự hiện trên form (theo slide).
FEATURE_GROUPS: dict[str, dict[str, str]] = {
    "Học tập và quá trình đào tạo": {
        # Trước khi nhập học
        "Previous qualification": "Trình độ học vấn trước đó",
        "Previous qualification (grade)": "Điểm số học vấn trước đó (thang 200)",
        "Admission grade": "Điểm xét tuyển đầu vào (thang 200)",
        "Application mode": "Phương thức nộp hồ sơ",
        "Application order": "Thứ tự nguyện vọng",
        "Course": "Chuyên ngành đăng ký",
        # Kết quả học kỳ 1 và 2
        "Curricular units 1st sem (enrolled)": "HK1 · số môn đăng ký",
        "Curricular units 1st sem (evaluations)": "HK1 · số môn tham gia thi",
        "Curricular units 1st sem (approved)": "HK1 · số môn qua (tích lũy)",
        "Curricular units 1st sem (grade)": "HK1 · điểm trung bình (thang 20)",
        "Curricular units 1st sem (without evaluations)": "HK1 · số môn không qua đánh giá",
        "Curricular units 1st sem (credited)": "HK1 · số môn được công nhận",
        "Curricular units 2nd sem (enrolled)": "HK2 · số môn đăng ký",
        "Curricular units 2nd sem (evaluations)": "HK2 · số môn tham gia thi",
        "Curricular units 2nd sem (approved)": "HK2 · số môn qua (tích lũy)",
        "Curricular units 2nd sem (grade)": "HK2 · điểm trung bình (thang 20)",
        "Curricular units 2nd sem (without evaluations)": "HK2 · số môn không qua đánh giá",
        "Curricular units 2nd sem (credited)": "HK2 · số môn được công nhận",
    },
    "Nhân khẩu học và cá nhân": {
        "Gender": "Giới tính",
        "Age at enrollment": "Độ tuổi lúc nhập học",
        "Nacionality": "Quốc tịch",
        "International": "Sinh viên quốc tế",
        "Educational special needs": "Nhu cầu giáo dục đặc biệt",
    },
    "Tình trạng kinh tế – xã hội": {
        "Mother's qualification": "Trình độ học vấn của mẹ",
        "Father's qualification": "Trình độ học vấn của bố",
        "Mother's occupation": "Nghề nghiệp của mẹ",
        "Father's occupation": "Nghề nghiệp của bố",
        "Displaced": "Sống xa nhà",
        # Slide gọi là "Tình trạng nợ học phí"; giữ tên này để Có/Không không bị hiểu ngược (1 = đã đóng đủ)
        "Tuition fees up to date": "Đóng học phí đúng hạn",
        "Unemployment rate": "Tỷ lệ thất nghiệp (%)",
        "Inflation rate": "Tỷ lệ lạm phát (%)",
        "GDP": "Tăng trưởng GDP",
    },
}

# Có trong CSV nhưng không có trong slide và mô hình không dùng (preprocessor bỏ qua). Chỉ hiển thị ở trang 1.
OTHER_LABELS: dict[str, str] = {
    "Marital status": "Tình trạng hôn nhân",
    "Daytime/evening attendance": "Học ban ngày / buổi tối",
    "Scholarship holder": "Có học bổng",
    "Debtor": "Đang nợ",
}

FEATURE_LABELS: dict[str, str] = {
    **{col: vi for group in FEATURE_GROUPS.values() for col, vi in group.items()},
    **OTHER_LABELS,
}

_YES_NO = {1: "Có", 0: "Không"}

# Dùng chung cho Previous qualification, Mother's / Father's qualification (bảng của Father là bảng đầy đủ nhất).
# Hệ Bồ Đào Nha: lớp 1–9 là giáo dục cơ bản, lớp 10–12 là THPT.
_QUALIFICATION = {
    1: "Tốt nghiệp THPT (lớp 12)",
    2: "Đại học – cử nhân (bachelor)",
    3: "Đại học – bằng đại học (degree)",
    4: "Thạc sĩ",
    5: "Tiến sĩ",
    6: "Có theo học đại học nhưng chưa tốt nghiệp",
    9: "Lớp 12, chưa hoàn thành",
    10: "Lớp 11, chưa hoàn thành",
    11: "Lớp 7 (hệ cũ)",
    12: "Khác, lớp 11",
    13: "Năm 2 khóa THPT bổ túc",
    14: "Lớp 10",
    15: "Lớp 10, chưa hoàn thành",
    18: "Khóa thương mại phổ thông",
    19: "Giáo dục cơ bản chu kỳ 3 (lớp 9/10/11) hoặc tương đương",
    20: "Khóa THPT bổ túc",
    22: "Khóa kỹ thuật – nghề",
    25: "Khóa THPT bổ túc, chưa hoàn thành",
    26: "Lớp 7",
    27: "Chu kỳ 2 khóa THPT phổ thông",
    29: "Lớp 9, chưa hoàn thành",
    30: "Lớp 8",
    31: "Khóa Quản trị và Thương mại phổ thông",
    33: "Khóa bổ túc Kế toán và Quản trị",
    34: "Không rõ",
    35: "Không biết đọc, viết",
    36: "Biết đọc nhưng chưa học hết lớp 4",
    37: "Giáo dục cơ bản chu kỳ 1 (lớp 4/5)",
    38: "Giáo dục cơ bản chu kỳ 2 (lớp 6/7/8)",
    39: "Khóa chuyên sâu công nghệ",
    40: "Đại học chu kỳ 1",
    41: "Khóa học chuyên sâu bậc đại học",
    42: "Khóa kỹ thuật bậc cao",
    43: "Thạc sĩ chu kỳ 2",
    44: "Tiến sĩ chu kỳ 3",
}

# Dùng chung cho Mother's / Father's occupation (hợp của 2 bảng UCI). Mã 1 chữ số là nhóm lớn, mã 3 chữ số là nhóm con.
_OCCUPATION = {
    0: "Học sinh / sinh viên",
    1: "Nhà lập pháp, lãnh đạo, giám đốc và quản lý điều hành",
    2: "Chuyên gia hoạt động trí tuệ và khoa học",
    3: "Kỹ thuật viên và nghề bậc trung",
    4: "Nhân viên hành chính",
    5: "Dịch vụ cá nhân, an ninh – bảo vệ và bán hàng",
    6: "Nông dân, lao động lành nghề nông – lâm – ngư nghiệp",
    7: "Thợ lành nghề công nghiệp, xây dựng và thủ công",
    8: "Công nhân vận hành và lắp ráp máy móc",
    9: "Lao động phổ thông",
    10: "Lực lượng vũ trang",
    90: "Tình huống khác",
    99: "(Để trống)",
    101: "Sĩ quan quân đội",
    102: "Hạ sĩ quan quân đội",
    103: "Quân nhân khác",
    112: "Giám đốc dịch vụ hành chính và thương mại",
    114: "Giám đốc khách sạn, nhà hàng, thương mại và dịch vụ khác",
    121: "Chuyên gia khoa học vật lý, toán học, kỹ thuật",
    122: "Chuyên gia y tế",
    123: "Giáo viên",
    124: "Chuyên gia tài chính, kế toán, tổ chức hành chính, quan hệ công chúng",
    125: "Chuyên gia công nghệ thông tin và truyền thông",
    131: "Kỹ thuật viên khoa học và kỹ thuật bậc trung",
    132: "Kỹ thuật viên y tế bậc trung",
    134: "Kỹ thuật viên bậc trung ngành pháp lý, xã hội, thể thao, văn hóa",
    135: "Kỹ thuật viên công nghệ thông tin và truyền thông",
    141: "Nhân viên văn phòng, thư ký, nhập liệu",
    143: "Nhân viên dữ liệu, kế toán, thống kê, tài chính, lưu trữ hồ sơ",
    144: "Nhân viên hỗ trợ hành chính khác",
    151: "Nhân viên dịch vụ cá nhân",
    152: "Nhân viên bán hàng",
    153: "Nhân viên chăm sóc cá nhân",
    154: "Nhân viên bảo vệ, an ninh",
    161: "Nông dân sản xuất hàng hóa, lao động lành nghề nông nghiệp – chăn nuôi",
    163: "Nông dân, chăn nuôi, đánh cá, săn bắt, hái lượm tự cung tự cấp",
    171: "Thợ xây dựng lành nghề (trừ thợ điện)",
    172: "Thợ lành nghề luyện kim, gia công kim loại",
    173: "Thợ in, chế tạo dụng cụ chính xác, kim hoàn, thủ công",
    174: "Thợ điện và điện tử lành nghề",
    175: "Công nhân chế biến thực phẩm, gỗ, may mặc và thủ công khác",
    181: "Công nhân vận hành máy và thiết bị cố định",
    182: "Công nhân lắp ráp",
    183: "Lái xe và vận hành thiết bị di động",
    191: "Nhân viên vệ sinh",
    192: "Lao động phổ thông nông – lâm – ngư nghiệp",
    193: "Lao động phổ thông khai khoáng, xây dựng, sản xuất, vận tải",
    194: "Phụ bếp",
    195: "Bán hàng rong (trừ thực phẩm) và dịch vụ đường phố",
}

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
    "Marital status": {
        1: "Độc thân",
        2: "Đã kết hôn",
        3: "Góa",
        4: "Ly hôn",
        5: "Chung sống không đăng ký kết hôn",
        6: "Ly thân hợp pháp",
    },
    "Application mode": {
        1: "Đợt 1 – chỉ tiêu chung",
        2: "Nghị định số 612/93",
        5: "Đợt 1 – chỉ tiêu riêng (đảo Azores)",
        7: "Đã có bằng đại học khác",
        10: "Nghị định số 854-B/99",
        15: "Sinh viên quốc tế (cử nhân)",
        16: "Đợt 1 – chỉ tiêu riêng (đảo Madeira)",
        17: "Đợt 2 – chỉ tiêu chung",
        18: "Đợt 3 – chỉ tiêu chung",
        26: "Nghị định số 533-A/99, mục b2 (chương trình khác)",
        27: "Nghị định số 533-A/99, mục b3 (trường khác)",
        39: "Trên 23 tuổi",
        42: "Chuyển trường",
        43: "Đổi ngành",
        44: "Có bằng chuyên sâu công nghệ",
        51: "Đổi trường / ngành",
        53: "Có bằng cao đẳng ngắn hạn",
        57: "Đổi trường / ngành (quốc tế)",
    },
    "Course": {
        33: "Công nghệ sản xuất nhiên liệu sinh học",
        171: "Thiết kế hoạt hình và đa phương tiện",
        8014: "Công tác xã hội (buổi tối)",
        9003: "Nông học",
        9070: "Thiết kế truyền thông",
        9085: "Điều dưỡng thú y",
        9119: "Kỹ thuật tin học",
        9130: "Chăn nuôi ngựa",
        9147: "Quản trị",
        9238: "Công tác xã hội",
        9254: "Du lịch",
        9500: "Điều dưỡng",
        9556: "Vệ sinh răng miệng",
        9670: "Quản trị quảng cáo và marketing",
        9773: "Báo chí và truyền thông",
        9853: "Giáo dục cơ bản",
        9991: "Quản trị (buổi tối)",
    },
    "Nacionality": {
        1: "Bồ Đào Nha",
        2: "Đức",
        6: "Tây Ban Nha",
        11: "Ý",
        13: "Hà Lan",
        14: "Anh",
        17: "Litva",
        21: "Angola",
        22: "Cabo Verde",
        24: "Guinea",
        25: "Mozambique",
        26: "São Tomé và Príncipe",
        32: "Thổ Nhĩ Kỳ",
        41: "Brazil",
        62: "Romania",
        100: "Moldova",
        101: "Mexico",
        103: "Ukraina",
        105: "Nga",
        108: "Cuba",
        109: "Colombia",
    },
    "Previous qualification": _QUALIFICATION,
    "Mother's qualification": _QUALIFICATION,
    "Father's qualification": _QUALIFICATION,
    "Mother's occupation": _OCCUPATION,
    "Father's occupation": _OCCUPATION,
}

TARGET_LABELS = {"Dropout": "Bỏ học", "Enrolled": "Đang học", "Graduate": "Đã tốt nghiệp", 1: "Bỏ học", 0: "Không bỏ học"}


def label(col: str) -> str:
    """Tên tiếng Việt của một cột; chưa có thì trả lại tên gốc."""
    return FEATURE_LABELS.get(col, col)
