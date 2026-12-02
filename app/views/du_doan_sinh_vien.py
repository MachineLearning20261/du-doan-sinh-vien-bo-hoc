"""
TÍNH NĂNG 4 · Dự đoán cho 1 sinh viên  (+ TÍNH NĂNG 5 · Giải thích, hiện ngay dưới kết quả)

Phụ trách : Tiến
Việc      : T2 (Ngày 1) form nhập · T3 (Ngày 2) dự đoán · T4 (Ngày 3) giải thích · T5 (Ngày 4) mô hình chốt
Tiên quyết: T2 cần D1 · T3 cần T2, L1, M1, V1 · T4 cần T3, L4
Dùng      : utils.load_predictor(), utils.load_test_set(), config/feature_labels.py,
            components/charts.gauge_chart, components/explanation.render_explanation
"""
from utils import page_header, under_construction

page_header("Dự đoán cho 1 sinh viên", "Tính năng 4–5", "Tiến", "T2, T3, T4")

under_construction(
    todos=[
        "T2 · st.form chia 3 nhóm đặc trưng (st.tabs) theo FEATURE_GROUPS; cột mã dùng selectbox theo CODE_MAPS",
        "T2 · Giá trị mặc định = trung vị (cột số) / giá trị phổ biến nhất (cột mã), tính từ tập train",
        "T3 · Nút \"Lấy sinh viên ngẫu nhiên từ tập test\": điền sẵn form qua st.session_state, hiện nhãn thật",
        "T3 · Gọi predictor.predict_proba(), hiện xác suất, mức rủi ro (predictor.risk_level) và charts.gauge_chart",
        "T4 · Gọi predictor.explain() rồi render_explanation() ngay dưới kết quả",
    ],
    uses=["utils.load_predictor()", "utils.load_test_set()", "config/feature_labels.py",
          "components/charts.py", "components/explanation.py"],
    prereqs="D1 (T2) · L1, M1, V1 (T3) · L4 (T4)",
)
