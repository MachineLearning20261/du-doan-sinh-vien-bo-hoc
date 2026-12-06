"""
Trang chủ: giới thiệu bài toán, dữ liệu, mô hình, 7 tính năng và thành viên.

Phụ trách : Tiến
Việc      : T1 (Ngày 1, đã có sẵn trong khung; chỉnh nội dung nếu cần)
"""
import streamlit as st

st.title("Dự đoán sinh viên có nguy cơ bỏ học")
st.caption("IT3190 Nhập môn Học máy và Khai phá dữ liệu · Nhóm 11 · Mã lớp 172876 · GVHD: PGS. TS. Nguyễn Thị Kim Anh")

c1, c2, c3 = st.columns(3)
c1.metric("Sinh viên", "4.424")
c2.metric("Đặc trưng", "36", help="Mô hình sử dụng 32 đặc trưng thuộc 3 nhóm")
c3.metric("Mô hình so sánh", "3")

st.markdown("""
#### Bài toán
Dựa trên thông tin tuyển sinh, kinh tế – xã hội và kết quả 2 học kỳ đầu, hệ thống ước lượng
xác suất bỏ học của từng sinh viên, giúp nhà trường phát hiện sớm và hỗ trợ kịp thời.

#### Dữ liệu
Bộ dữ liệu *Predict students' dropout and academic success* (Kaggle), thu thập từ hệ thống quản lý
sinh viên tại Bồ Đào Nha. Nhãn gốc có 3 lớp (Bỏ học, Đang học, Đã tốt nghiệp), được gộp thành
2 lớp: Bỏ học và Không bỏ học.

#### Mô hình
Logistic Regression (baseline), Random Forest, XGBoost. Đánh giá bằng Recall, F1, ROC-AUC và PR-AUC.

#### Các tính năng
| # | Tính năng | Câu hỏi trả lời |
|---|---|---|
| 1 | Tổng quan dữ liệu | Dữ liệu trông như thế nào, nhãn có cân bằng không? |
| 2 | So sánh mô hình | Mô hình nào tốt nhất? |
| 3 | Điều chỉnh ngưỡng | Cảnh báo từ bao nhiêu % thì hợp lý? |
| 4 | Dự đoán 1 sinh viên | Sinh viên này có nguy cơ bao nhiêu? |
| 5 | Giải thích dự đoán | Vì sao sinh viên này có nguy cơ? |
| 6 | Dự đoán hàng loạt | Trong cả khóa, ai cần được hỗ trợ trước? |
| 7 | Yếu tố ảnh hưởng chung | Yếu tố nào quan trọng nhất với toàn trường? |

#### Thành viên
| Họ tên | MSSV |
|---|---|
| Phạm Tiến Dũng | 202416168 |
| Đinh Xuân Linh | 202416264 |
| Hồ Viết Mạnh | 202416278 |
| Nguyễn Ngọc Tiến | 202416364 |
| Lại Lâm Vũ | 202416406 |
""")
