HỆ THỐNG DỰ ĐOÁN SINH VIÊN CÓ NGUY CƠ BỎ HỌC
IT3190 Nhập môn Học máy và Khai phá dữ liệu · Nhóm 11 · Mã lớp 172876
GVHD: PGS. TS. Nguyễn Thị Kim Anh

[TODO D5 (Dũng, Ngày 4): kiểm tra lại từng lệnh dưới đây trên một máy chưa cài gì]

Mọi lệnh đều chạy ở THƯ MỤC GỐC dự án (thư mục chứa file readme.txt này).

1. YÊU CẦU
   - Python 3.10 trở lên
   - Các gói trong requirements.txt

2. CÀI ĐẶT
   python -m venv .venv
   Windows      : .venv\Scripts\activate
   macOS / Linux: source .venv/bin/activate
   pip install -r requirements.txt

3. DỮ LIỆU
   Bộ dữ liệu "Predict students' dropout and academic success" (Kaggle),
   đã đặt sẵn tại data/raw/dataset.csv

4. HUẤN LUYỆN MÔ HÌNH
   python train.py
   -> sinh data/processed/, models/*.joblib, results/*

   Khi chưa có mô hình thật (Ngày 1), tạo mô hình và kết quả giả để làm giao diện:
   python scripts/make_dummy_artifacts.py

5. CHẠY ỨNG DỤNG DEMO
   streamlit run app/Home.py
   Mở trình duyệt tại http://localhost:8501

6. CẤU TRÚC THƯ MỤC
   (Người phụ trách và mã việc khớp với bảng phân việc. TN = tính năng.)

   dropout-prediction/
   ├── readme.txt                      Hướng dẫn cài đặt, chạy              Dũng (D5)
   ├── requirements.txt                Danh sách gói Python                 Tiến (T1)
   ├── train.py                        Chạy toàn bộ quy trình huấn luyện    Mạnh (M6)
   ├── data/
   │   ├── raw/dataset.csv             Dữ liệu gốc từ Kaggle                Tiến (T1)
   │   ├── processed/                  train.csv, test.csv (80/20)          Mạnh (M1)
   │   └── demo/demo_batch.csv         File mẫu cho TN6                     Dũng (D4)
   ├── models/                         Pipeline đã huấn luyện (.joblib)     Mạnh (M2, M3, M6) · Linh (L1: dummy)
   ├── results/                        Kết quả cho app (json, csv)          Linh (L1 giả, L5) · Mạnh (M4)
   ├── scripts/
   │   └── make_dummy_artifacts.py     Tạo mô hình + kết quả giả            Linh (L1)
   ├── src/                            LÕI HỌC MÁY
   │   ├── config.py                   Đường dẫn, hằng số, ngưỡng           Mạnh giữ (ai sửa phải báo)
   │   ├── data_loader.py              Đọc, phân bố nhãn, chia train/test   Mạnh (M1)
   │   ├── preprocessor.py             One-Hot, Ordinal, nhị phân, Z-score  Mạnh (M2)
   │   ├── trainer.py                  LR, RF, XGB, mất cân bằng, tinh chỉnh Mạnh (M2–M6)
   │   ├── evaluator.py                Chỉ số, ngưỡng, ROC/PR, xuất file    Linh (L2, L5)    TN2, TN3
   │   ├── explainer.py                SHAP 1 sinh viên + toàn cục          Linh (L3, L5)    TN5, TN6, TN7
   │   └── predictor.py                Cầu nối mô hình <-> app              Linh (L4)        TN4, TN5, TN6
   └── app/                            ỨNG DỤNG STREAMLIT
       ├── Home.py                     Điểm vào, menu điều hướng            Tiến (T1)
       ├── utils.py                    Nạp dữ liệu, mô hình, kết quả        Tiến (T1, T5)
       ├── config/feature_labels.py    Tên tiếng Việt, nhóm, bảng mã        Dũng (D1)
       ├── components/
       │   ├── charts.py               Biểu đồ dùng chung (Plotly)          Vũ (V1)          TN2, TN3, TN4, TN7
       │   └── explanation.py          Waterfall SHAP                       Tiến (T4)        TN5
       └── views/
           ├── gioi_thieu.py           Trang chủ                            Tiến (T1)
           ├── tong_quan_du_lieu.py    Tổng quan dữ liệu                    Dũng (D2)        TN1
           ├── so_sanh_mo_hinh.py      So sánh mô hình                      Vũ (V2, V5, V6)  TN2
           ├── dieu_chinh_nguong.py    Điều chỉnh ngưỡng                    Vũ (V3, V6)      TN3
           ├── du_doan_sinh_vien.py    Dự đoán 1 sinh viên + giải thích     Tiến (T2–T4)     TN4, TN5
           ├── du_doan_hang_loat.py    Dự đoán hàng loạt                    Dũng (D3, D4)    TN6
           └── yeu_to_anh_huong.py     Yếu tố ảnh hưởng chung               Vũ (V4, V6)      TN7

7. QUY TẮC LÀM VIỆC
   - Mỗi file chỉ có MỘT người sửa (cột phụ trách ở trên) -> không đụng code của nhau, không xung đột Git.
   - Cần người khác đổi gì trong file của họ: ghi vào bảng phân việc, không tự sửa.
   - App chỉ đọc models/ và results/; không gọi trực tiếp sklearn hay SHAP, chỉ gọi src/predictor.py.
   - Mỗi người làm trên nhánh riêng, merge vào main khi phần của mình đã chạy được.
