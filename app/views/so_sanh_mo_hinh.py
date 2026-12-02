"""
TÍNH NĂNG 2 · So sánh mô hình

Phụ trách : Vũ
Việc      : V2 (Ngày 1, dữ liệu giả) · V5 (Ngày 3, mục mất cân bằng) · V6 (Ngày 4, kết quả thật)
Tiên quyết: V2 cần V1, L1 · V5 cần V2, M4 · V6 cần V3, V4, V5, L6
Dùng      : utils.load_metrics(), utils.load_test_predictions(), utils.load_imbalance_experiment(),
            components/charts.py, Evaluator.roc_points() / pr_points() (hoặc sklearn.metrics trực tiếp)
"""
from utils import page_header, under_construction

page_header("So sánh mô hình", "Tính năng 2", "Vũ", "V2, V5, V6")

under_construction(
    todos=[
        "V2 · Bảng Recall, Precision, F1, ROC-AUC, PR-AUC của LR / RF / XGBoost, tô nổi mô hình tốt nhất",
        "V2 · Ma trận nhầm lẫn, chọn mô hình bằng st.radio (charts.confusion_matrix_chart)",
        "V2 · Đường ROC và PR của 3 mô hình trên cùng biểu đồ (charts.roc_chart, charts.pr_chart)",
        "V5 · Mục \"Có / không xử lý mất cân bằng\": bảng và biểu đồ cột từ imbalance_experiment.csv",
        "V6 · Chạy lại với kết quả thật, kiểm tra số khớp với metrics.json",
    ],
    uses=["utils.load_metrics()", "utils.load_test_predictions()", "utils.load_imbalance_experiment()",
          "components/charts.py"],
    prereqs="V1, L1 (V5 cần thêm M4)",
)
