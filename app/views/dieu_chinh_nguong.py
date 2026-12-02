"""
TÍNH NĂNG 3 · Điều chỉnh ngưỡng cảnh báo

Phụ trách : Vũ
Việc      : V3 (Ngày 2) · V6 (Ngày 4, kết quả thật)
Tiên quyết: V1, L2 (Evaluator.metrics_by_threshold)
Dùng      : utils.load_test_predictions(), Evaluator.metrics_by_threshold(), components/charts.py
"""
from utils import page_header, under_construction

page_header("Điều chỉnh ngưỡng cảnh báo", "Tính năng 3", "Vũ", "V3, V6")

under_construction(
    todos=[
        "Chọn mô hình (st.selectbox)",
        "st.slider ngưỡng 0.05–0.95, bước 0.01, mặc định 0.50",
        "4 thẻ số: Recall, Precision, số sinh viên bị cảnh báo, số sinh viên bị bỏ lọt",
        "Ma trận nhầm lẫn cập nhật theo ngưỡng (charts.confusion_matrix_chart)",
        "Histogram xác suất 2 lớp + đường ngưỡng (charts.probability_histogram)",
        "1 câu diễn giải tự sinh, vd \"Ở ngưỡng 30%: gọi tư vấn 373 em, bỏ sót 31 em\"",
    ],
    uses=["utils.load_test_predictions()", "Evaluator.metrics_by_threshold()", "components/charts.py"],
    prereqs="V1, L2",
)
