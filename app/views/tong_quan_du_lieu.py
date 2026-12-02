"""
TÍNH NĂNG 1 · Tổng quan dữ liệu

Phụ trách : Dũng
Việc      : D2 (Ngày 1)
Tiên quyết: D1 (feature_labels.py)
Dùng      : utils.load_raw_data(), app/config/feature_labels.py
            (tự tính bằng pandas, hoặc dùng DataLoader.label_distribution() / quick_check() khi M1 xong)
"""
from utils import page_header, under_construction

page_header("Tổng quan dữ liệu", "Tính năng 1", "Dũng", "D2")

under_construction(
    todos=[
        "Thẻ số liệu (st.metric): số sinh viên, số đặc trưng, tỷ lệ bỏ học",
        "Phân bố nhãn: 3 lớp gốc và 2 lớp sau khi gộp, ghi rõ tỷ lệ % (kết luận có mất cân bằng hay không)",
        "Xác nhận nhanh dữ liệu sạch: số ô thiếu, số dòng trùng",
        "Phân bố 1 đặc trưng theo nhãn: chọn đặc trưng bằng selectbox, hiện tên tiếng Việt",
        "Heatmap tương quan giữa các đặc trưng số",
    ],
    uses=["utils.load_raw_data()", "config/feature_labels.py"],
    prereqs="D1",
)
