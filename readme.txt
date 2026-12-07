HỆ THỐNG DỰ ĐOÁN SINH VIÊN CÓ NGUY CƠ BỎ HỌC
IT3190 Nhập môn Học máy và Khai phá dữ liệu · Nhóm 11 · Mã lớp 172876
GVHD: PGS. TS. Nguyễn Thị Kim Anh

Đã chạy thử từng lệnh dưới đây trên một bản sao mới của repo, môi trường ảo mới: Windows 11, Python 3.12.6.

Mọi lệnh đều chạy ở THƯ MỤC GỐC dự án (thư mục chứa file readme.txt này).

1. YÊU CẦU
   - Python 3.12 trở lên (xgboost 3.4.1 trong requirements.txt cần >= 3.12)
   - Các gói trong requirements.txt

2. CÀI ĐẶT
   python -m venv .venv
   Windows      : .venv\Scripts\activate
   macOS / Linux: source .venv/bin/activate
   Riêng Windows, bật UTF-8 trước khi cài (requirements.txt có comment tiếng Việt, thiếu bước này pip báo
   UnicodeDecodeError):
       PowerShell: $env:PYTHONUTF8 = "1"
       cmd       : set PYTHONUTF8=1
   pip install -r requirements.txt

   Lưu ý khác trên Windows:
   - pip báo "WinError 206" hoặc lỗi đường dẫn quá dài (thường gặp khi dự án nằm sâu trong OneDrive):
     chép dự án ra đường dẫn ngắn (vd C:\nhom11) hoặc tạo venv ở đường dẫn ngắn
       python -m venv C:\venvs\nhom11
       C:\venvs\nhom11\Scripts\activate
   - PowerShell chặn lệnh activate: dùng cmd thay cho PowerShell.

3. DỮ LIỆU
   Bộ dữ liệu "Predict Students' Dropout and Academic Success" của UCI Machine Learning Repository
   (https://archive.ics.uci.edu/dataset/697), bản gốc 37 cột, 4.424 sinh viên, phân cách bằng dấu ';'.
   Đã đặt sẵn tại data/raw/dataset.csv.
   Nhãn gốc 3 lớp (Dropout / Enrolled / Graduate) được gộp thành 2 lớp: 1 = Bỏ học, 0 = Không bỏ học.
   Mô hình dùng 32 đặc trưng (danh sách: FEATURE_COLS trong src/preprocessor.py).

4. HUẤN LUYỆN MÔ HÌNH (không bắt buộc)
   Repo đã có sẵn mô hình trong models/ và kết quả trong results/, nên có thể bỏ qua bước này
   và chạy ứng dụng ngay (mục 5). Mô hình chốt (models/best_model.joblib) là Logistic Regression,
   chọn theo điểm F2 khi kiểm định chéo 5-fold trên tập train. Muốn huấn luyện lại từ đầu:
   python train.py
   -> mất khoảng 4 phút; ghi đè data/processed/, models/*.joblib (gồm best_model.joblib), results/*

   Vẽ đồ thị loss / accuracy trong quá trình huấn luyện:
   python -m src.visualizer
   -> sinh results/figures/

   Chỉ dùng khi phát triển, lúc chưa có mô hình thật: tạo mô hình và kết quả giả để làm giao diện
   python scripts/make_dummy_artifacts.py

5. CHẠY ỨNG DỤNG DEMO
   streamlit run app/Home.py
   Mở trình duyệt tại http://localhost:8501
   Trang "Dự đoán hàng loạt" có nút "Dùng file mẫu" (data/demo/demo_batch.csv, 100 sinh viên).

6. CẤU TRÚC THƯ MỤC
   (Người phụ trách và mã việc khớp với bảng phân việc. TN = tính năng.)

   du-doan-sinh-vien-bo-hoc/
   ├── readme.txt                      Hướng dẫn cài đặt, chạy              Dũng (D5)
   ├── requirements.txt                Danh sách gói Python                 Tiến (T1)
   ├── train.py                        Chạy toàn bộ quy trình huấn luyện    Mạnh (M6)
   ├── data/
   │   ├── raw/dataset.csv             Dữ liệu gốc từ UCI (37 cột)          Tiến (T1)
   │   ├── processed/                  train.csv, test.csv (80/20)          Mạnh (M1)
   │   └── demo/demo_batch.csv         File mẫu cho TN6                     Dũng (D4)
   ├── models/                         Pipeline đã huấn luyện (.joblib)     Mạnh (M2, M3, M6) · Linh (L1: dummy)
   ├── results/                        Kết quả cho app (json, csv)          Linh (L1 giả, L5) · Mạnh (M4)
   │   └── figures/                    Đồ thị quá trình huấn luyện          Mạnh
   ├── scripts/
   │   └── make_dummy_artifacts.py     Tạo mô hình + kết quả giả            Linh (L1)
   ├── src/                            LÕI HỌC MÁY
   │   ├── config.py                   Đường dẫn, hằng số, ngưỡng           Mạnh giữ (ai sửa phải báo)
   │   ├── data_loader.py              Đọc, phân bố nhãn, chia train/test   Mạnh (M1)
   │   ├── preprocessor.py             One-Hot, Ordinal, nhị phân, Z-score  Mạnh (M2)
   │   ├── trainer.py                  LR, RF, XGB, mất cân bằng, tinh chỉnh Mạnh (M2–M6)
   │   ├── visualizer.py               Đồ thị loss / accuracy khi huấn luyện Mạnh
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
   - Chỉ đưa code vào main khi phần của mình đã chạy được; pull bản mới nhất trước khi push.
