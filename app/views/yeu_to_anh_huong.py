"""
TÍNH NĂNG 7 · Yếu tố ảnh hưởng chung (toàn bộ sinh viên)

Phụ trách : Vũ
Việc      : V4 (Ngày 2, dữ liệu giả) · V6 (Ngày 4, kết quả thật)
Tiên quyết: V1, L1, D1
Dùng      : utils.load_feature_importance(), config/feature_labels.py, components/charts.horizontal_bar
"""
from utils import page_header, under_construction

page_header("Yếu tố ảnh hưởng chung", "Tính năng 7", "Vũ", "V4, V6")

under_construction(
    todos=[
        "Top 10 theo từng cách đo: RF importance, SHAP trung bình |giá trị|, hệ số LR (charts.horizontal_bar)",
        "Hệ số LR tô 2 màu: dương = tăng nguy cơ, âm = giảm nguy cơ (signed=True)",
        "Bảng xếp hạng 3 cách đo đặt cạnh nhau, tên tiếng Việt",
        "Đoạn kết luận tự sinh: các yếu tố nằm trong top 5 của cả 3 cách đo",
    ],
    uses=["utils.load_feature_importance()", "config/feature_labels.py", "components/charts.py"],
    prereqs="V1, L1, D1",
)
