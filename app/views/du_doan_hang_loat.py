"""
TÍNH NĂNG 6 · Dự đoán hàng loạt

Phụ trách : Dũng
Việc      : D3 (Ngày 2) upload và dự đoán · D4 (Ngày 3) hoàn thiện + file mẫu
Tiên quyết: D3 cần D1, L1 · D4 cần D3, L4 (DropoutPredictor.predict_batch)
Dùng      : utils.load_predictor(), config.ID_COL, config/feature_labels.py
Đầu ra    : data/demo/demo_batch.csv (D4: tập test bỏ cột Target, thêm cột MSSV giả)
"""
from utils import page_header, under_construction

page_header("Dự đoán hàng loạt", "Tính năng 6", "Dũng", "D3, D4")

under_construction(
    todos=[
        "D3 · st.file_uploader nhận CSV; kiểm tra thiếu cột / sai kiểu, báo lỗi rõ ràng (không để app crash)",
        "D3 · Tách cột MSSV, dự đoán bằng predictor.predict_proba(), bảng xếp giảm dần theo xác suất",
        "D4 · Chuyển sang predictor.predict_batch() để có cột \"Yếu tố chính\"",
        "D4 · Tóm tắt số sinh viên mức Cao / Trung bình / Thấp (st.metric), lọc theo mức rủi ro",
        "D4 · st.download_button tải kết quả CSV",
        "D4 · Tạo data/demo/demo_batch.csv và nút \"Dùng file mẫu\" để demo nhanh",
    ],
    uses=["utils.load_predictor()", "src/config.py (ID_COL)", "config/feature_labels.py"],
    prereqs="D1, L1 (D3) · L4 (D4)",
)
