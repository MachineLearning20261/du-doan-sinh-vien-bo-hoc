HỆ THỐNG DỰ ĐOÁN SINH VIÊN CÓ NGUY CƠ BỎ HỌC
IT3190 Nhập môn Học máy và Khai phá dữ liệu · Nhóm 11 · Mã lớp 172876
GVHD: PGS. TS. Nguyễn Thị Kim Anh


1. GIỚI THIỆU
   Ứng dụng web (Streamlit) ước lượng xác suất bỏ học của sinh viên từ thông tin tuyển sinh,
   kinh tế – xã hội và kết quả 2 học kỳ đầu. Mô hình: Logistic Regression, Random Forest, XGBoost;
   mô hình chốt là Logistic Regression.

   Các tính năng:
   1. Tổng quan dữ liệu          5. Giải thích dự đoán (SHAP)
   2. So sánh mô hình            6. Dự đoán hàng loạt từ file CSV
   3. Điều chỉnh ngưỡng          7. Yếu tố ảnh hưởng chung
   4. Dự đoán 1 sinh viên


2. YÊU CẦU
   - Python 3.12 trở lên
   - Các gói trong requirements.txt


3. CÀI ĐẶT
   Mọi lệnh chạy ở thư mục gốc dự án (thư mục chứa file này).

   python -m venv .venv
   Windows      : .venv\Scripts\activate
   macOS / Linux: source .venv/bin/activate
   pip install -r requirements.txt

   Lưu ý trên Windows:
   - Trước lệnh pip, bật UTF-8 để tránh lỗi UnicodeDecodeError:
       PowerShell: $env:PYTHONUTF8 = "1"
       cmd       : set PYTHONUTF8=1
   - Nếu gặp lỗi "WinError 206" (đường dẫn quá dài), đặt dự án ở đường dẫn ngắn, vd C:\nhom11.


4. CHẠY ỨNG DỤNG
   streamlit run app/Home.py
   Mở trình duyệt tại http://localhost:8501

   Repo đã có sẵn mô hình (models/) và kết quả (results/), không cần huấn luyện trước.
   Trang "Dự đoán hàng loạt" có nút "Dùng file mẫu" (data/demo/demo_batch.csv).


5. HUẤN LUYỆN LẠI (không bắt buộc)
   python train.py               Huấn luyện 3 mô hình, chọn mô hình tốt nhất (khoảng 4 phút)
                                 -> data/processed/, models/, results/
   python -m src.visualizer      Đồ thị loss / accuracy khi huấn luyện -> results/figures/


6. DỮ LIỆU
   "Predict Students' Dropout and Academic Success", UCI Machine Learning Repository
   https://archive.ics.uci.edu/dataset/697
   4.424 sinh viên, 36 đặc trưng (mô hình dùng 32). Nhãn gộp thành 2 lớp: 1 = Bỏ học, 0 = Không bỏ học.
   File: data/raw/dataset.csv


7. CẤU TRÚC THƯ MỤC
   du-doan-sinh-vien-bo-hoc/
   ├── readme.txt
   ├── requirements.txt
   ├── train.py                    Quy trình huấn luyện đầy đủ
   ├── data/
   │   ├── raw/dataset.csv         Dữ liệu gốc
   │   ├── processed/              train.csv, test.csv (chia phân tầng 80/20)
   │   └── demo/demo_batch.csv     File mẫu cho dự đoán hàng loạt
   ├── models/                     Mô hình đã huấn luyện (best_model.joblib là mô hình chốt)
   ├── results/                    Chỉ số, dự đoán tập test, độ quan trọng đặc trưng, đồ thị
   ├── scripts/
   │   └── make_dummy_artifacts.py Tạo mô hình và kết quả giả (dùng khi phát triển)
   ├── src/                        Lõi học máy
   │   ├── config.py               Đường dẫn, hằng số, ngưỡng rủi ro
   │   ├── data_loader.py          Đọc dữ liệu, gộp nhãn, chia train/test
   │   ├── preprocessor.py         Tiền xử lý (One-Hot, Ordinal, nhị phân, chuẩn hóa)
   │   ├── trainer.py              Huấn luyện, xử lý mất cân bằng, tinh chỉnh, chọn mô hình
   │   ├── evaluator.py            Đánh giá, phân tích ngưỡng, ROC / PR
   │   ├── explainer.py            Giải thích bằng SHAP
   │   ├── predictor.py            Giao tiếp giữa mô hình và ứng dụng
   │   └── visualizer.py           Đồ thị quá trình huấn luyện
   └── app/                        Ứng dụng Streamlit
       ├── Home.py                 Điểm vào, menu điều hướng
       ├── utils.py                Nạp dữ liệu, mô hình, kết quả
       ├── config/feature_labels.py  Tên tiếng Việt, nhóm đặc trưng, bảng mã
       ├── components/             Biểu đồ và giải thích dùng chung
       └── views/                  7 trang tính năng và trang chủ


8. THÀNH VIÊN
   Phạm Tiến Dũng      202416168
   Đinh Xuân Linh      202416264
   Hồ Viết Mạnh        202416278
   Nguyễn Ngọc Tiến    202416364
   Lại Lâm Vũ          202416406
