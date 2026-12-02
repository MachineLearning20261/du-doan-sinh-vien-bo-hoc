"""
Điểm vào của app:  streamlit run app/Home.py   (chạy ở thư mục gốc dự án)

Phụ trách : Tiến
Việc      : T1 (Ngày 1, đã có sẵn trong khung)
Khai báo menu điều hướng cho 7 tính năng. Thêm hoặc bớt trang chỉ sửa ở đây.
"""
import streamlit as st

import utils  # noqa: F401  (thêm thư mục gốc vào sys.path để import được src/)

st.set_page_config(page_title="Dự đoán sinh viên bỏ học", page_icon=":material/school:", layout="wide")

pages = {
    "Giới thiệu": [
        st.Page("views/gioi_thieu.py", title="Trang chủ", icon=":material/home:", default=True),
    ],
    "Dữ liệu và mô hình": [
        st.Page("views/tong_quan_du_lieu.py", title="1 · Tổng quan dữ liệu", icon=":material/table_chart:"),
        st.Page("views/so_sanh_mo_hinh.py", title="2 · So sánh mô hình", icon=":material/leaderboard:"),
        st.Page("views/dieu_chinh_nguong.py", title="3 · Điều chỉnh ngưỡng", icon=":material/tune:"),
    ],
    "Dự đoán": [
        st.Page("views/du_doan_sinh_vien.py", title="4–5 · Dự đoán 1 sinh viên", icon=":material/person_search:"),
        st.Page("views/du_doan_hang_loat.py", title="6 · Dự đoán hàng loạt", icon=":material/groups:"),
    ],
    "Phân tích": [
        st.Page("views/yeu_to_anh_huong.py", title="7 · Yếu tố ảnh hưởng chung", icon=":material/insights:"),
    ],
}

st.navigation(pages).run()
