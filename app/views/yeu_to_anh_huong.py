"""
TÍNH NĂNG 7 · Yếu tố ảnh hưởng chung (toàn bộ sinh viên)

Phụ trách : Vũ
Việc      : V4 (Ngày 2, dữ liệu giả) · V6 (Ngày 4, kết quả thật)
Tiên quyết: V1, L1, D1
Dùng      : utils.load_feature_importance(), config/feature_labels.py, components/charts.horizontal_bar

Đọc results/feature_importance.csv (L5 · train.py): mỗi dòng 1 trong 32 đặc trưng gốc, 3 cách đo:
- rf_importance : Random Forest, mức giảm độ "lẫn lộn" (Gini) nhờ đặc trưng đó, cộng 1 -> 0..1
- shap_mean_abs : SHAP trên mô hình chốt, trung bình |tác động| lên log-odds bỏ học trên tập test
- lr_coef       : hệ số Logistic Regression (đặc trưng đã chuẩn hóa), có dấu: + tăng nguy cơ, - giảm nguy cơ
"""
import pandas as pd
import streamlit as st

from components.charts import HIGHLIGHT_ATTENTION, horizontal_bar
from config.feature_labels import FEATURE_GROUPS, label
from src.preprocessor import BINARY_COLS, ONE_HOT_COLS
from utils import load_feature_importance, page_header

page_header("Yếu tố ảnh hưởng chung", "Tính năng 7", "Vũ", "V4, V6")

fi = load_feature_importance()
if fi is None:
    st.stop()
fi = fi.copy()
fi["lr_abs"] = fi["lr_coef"].abs()

MEASURES = {   # cột -> (tên ngắn, mô tả, cột dùng để xếp hạng)
    "shap_mean_abs": ("SHAP", "Mức tác động trung bình lên dự đoán của mô hình chốt (càng lớn càng quan trọng)", "shap_mean_abs"),
    "rf_importance": ("Random Forest", "Đặc trưng giúp các cây tách nhóm bỏ học / không bỏ học tốt đến đâu (tổng = 1)", "rf_importance"),
    "lr_coef": ("Hệ số LR", "Dương (cam) = giá trị càng cao càng dễ bỏ học, âm (xanh) = càng ít bỏ học", "lr_abs"),
}
st.markdown("Ba cách đo độc lập, trên cả tập sinh viên: yếu tố nào **đứng đầu ở cả ba** thì có thể tin là "
            "ảnh hưởng thật, không phải do riêng một mô hình.")

# ---------------- 1. Top k theo từng cách đo ----------------
st.subheader("Top yếu tố theo từng cách đo")
k = st.slider("Số yếu tố hiển thị", 5, 20, 10)
tabs = st.tabs([name for name, _, _ in MEASURES.values()])
for tab, (col, (name, desc, _)) in zip(tabs, MEASURES.items()):
    with tab:
        st.caption(desc)
        st.plotly_chart(horizontal_bar(fi, col, "feature", f"Top {k} · {name}", signed=(col == "lr_coef"), top_k=k))
        if col == "lr_coef":
            st.caption("Với cột phân loại (ngành học, nghề nghiệp bố mẹ, phương thức nộp hồ sơ, quốc tịch), hệ số là "
                       "của nhóm giá trị tác động mạnh nhất, nên chỉ đọc độ lớn, không đọc chiều.")

# ---------------- 2. Bảng xếp hạng cạnh nhau ----------------
st.subheader("Bảng xếp hạng 3 cách đo")
TOP_N = 5
rank_lists = {name: fi.sort_values(rank_col, ascending=False)["feature"].tolist()
              for name, _, rank_col in MEASURES.values()}
common = set.intersection(*(set(v[:TOP_N]) for v in rank_lists.values()))
ranking = pd.DataFrame({name: [label(f) for f in v[:k]] for name, v in rank_lists.items()},
                       index=pd.RangeIndex(1, k + 1, name="Hạng"))
common_labels = {label(f) for f in common}


def mark_common(value: str) -> str:
    return HIGHLIGHT_ATTENTION if value in common_labels else ""


st.dataframe(ranking.style.map(mark_common), width="stretch", height=35 * (k + 1) + 3)
st.caption(f"Ô tô cam = nằm trong top {TOP_N} của **cả 3** cách đo.")

# ---------------- 3. Theo 3 nhóm đặc trưng (slide đề xuất) ----------------
st.subheader("Theo 3 nhóm đặc trưng")
by_feature = fi.set_index("feature")
groups = pd.DataFrame([
    {"nhom": g, "shap": float(by_feature.loc[[c for c in cols if c in by_feature.index], "shap_mean_abs"].sum()),
     "so_dac_trung": sum(c in by_feature.index for c in cols)}
    for g, cols in FEATURE_GROUPS.items()
])
groups["ty_le"] = groups["shap"] / groups["shap"].sum()
groups["ten"] = [f"{g} ({n} đặc trưng)" for g, n in zip(groups["nhom"], groups["so_dac_trung"])]
left, right = st.columns([3, 2], vertical_alignment="center")
left.plotly_chart(horizontal_bar(groups, "ty_le", "ten", "Tỷ trọng tổng SHAP theo nhóm", translate=False))
top_group = groups.loc[groups["ty_le"].idxmax()]
right.markdown(
    "\n".join(f"- **{r.nhom}**: {r.ty_le:.0%} tổng tác động" for r in groups.sort_values("ty_le", ascending=False).itertuples())
)
right.caption("Cộng SHAP của các đặc trưng trong nhóm. Nhóm nhiều đặc trưng hơn có lợi thế, nên đọc cùng bảng trên.")

# ---------------- 4. Kết luận tự sinh ----------------
st.subheader("Kết luận")


def direction(feature: str) -> str:
    if feature in ONE_HOT_COLS:
        return "tùy giá trị"
    if feature in BINARY_COLS:
        return "**Có** thì ít bỏ học hơn" if by_feature.loc[feature, "lr_coef"] < 0 else "**Có** thì dễ bỏ học hơn"
    return "càng cao càng **ít** bỏ học" if by_feature.loc[feature, "lr_coef"] < 0 else "càng cao càng **dễ** bỏ học"


ordered_common = [f for f in rank_lists["SHAP"] if f in common]
if ordered_common:
    lines = "\n".join(f"{i}. **{label(f)}**: {direction(f)}." for i, f in enumerate(ordered_common, start=1))
    st.success(
        f"**{len(ordered_common)} yếu tố nằm trong top {TOP_N} của cả 3 cách đo:**\n\n{lines}\n\n"
        f"Nhóm **{top_group['nhom']}** chiếm {top_group['ty_le']:.0%} tổng tác động. "
        "Gợi ý cho nhà trường: theo dõi sớm kết quả học tập học kỳ 1 (số môn qua) và tình trạng đóng học phí "
        "để phát hiện sinh viên có nguy cơ, trước khi kết thúc năm nhất.",
        icon=":material/lightbulb:",
    )
else:
    st.info(f"Không có yếu tố nào nằm trong top {TOP_N} của cả 3 cách đo; xem bảng xếp hạng ở trên.")

with st.expander("Lưu ý khi đọc"):
    st.markdown(
        "- **Quan trọng không có nghĩa là nguyên nhân.** Ví dụ ít môn qua đi kèm với bỏ học, nhưng có thể cả hai "
        "cùng do một lý do khác (khó khăn tài chính, sai ngành...).\n"
        "- **Đặc trưng tương quan nhau** (số môn đăng ký, số môn qua, điểm của HK1 và HK2) chia nhau tầm quan trọng; "
        "hệ số LR của một cột có thể đổi dấu khi cột khác đã mang gần hết thông tin.\n"
        "- SHAP tính trên mô hình chốt; RF importance tính trên Random Forest; hệ số LR trên Logistic Regression. "
        "Ba mô hình khác nhau mà cùng chỉ ra một yếu tố thì kết luận đáng tin hơn.\n"
        "- Muốn xem vì sao **một** sinh viên cụ thể bị dự đoán bỏ học: trang 4–5 (giải thích SHAP từng người)."
    )
