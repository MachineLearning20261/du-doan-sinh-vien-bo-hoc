"""
TÍNH NĂNG 1 · Tổng quan dữ liệu

Phụ trách : Dũng
Việc      : D2 (Ngày 1)
Tiên quyết: D1 (feature_labels.py)
Dùng      : utils.load_raw_data(), DataLoader.label_distribution() / quick_check(), app/config/feature_labels.py,
            src.preprocessor (FEATURE_COLS, NUMERIC_COLS), components.charts (màu, fmt_num, fmt_pct)
Lưu ý     : Dữ liệu gốc 3 lớp; 2 lớp gộp theo sheet Quy ước (1 = Bỏ học, 0 = Đang học / Đã tốt nghiệp).
            Màu và cách viết số lấy từ charts.py: bỏ học = đỏ cam, không bỏ học = xanh ngọc, dấu phẩy thập phân.
"""
import pandas as pd
import plotly.express as px
import streamlit as st

from components.charts import CLASS_COLORS, COLOR_STAY, fmt_num, fmt_pct
from config.feature_labels import CODE_MAPS, FEATURE_LABELS, OTHER_LABELS, TARGET_LABELS, label
from src import config
from src.data_loader import DataLoader
from src.preprocessor import FEATURE_COLS, NUMERIC_COLS
from utils import load_raw_data, page_header

page_header("Tổng quan dữ liệu", "Tính năng 1", "Dũng", "D2")

DROPOUT, STAY = TARGET_LABELS[1], TARGET_LABELS[0]
# 3 lớp gốc: Đang học / Đã tốt nghiệp đều thuộc "không bỏ học" nên cùng tông xanh, Đang học nhạt hơn
COLORS = {**CLASS_COLORS, TARGET_LABELS["Graduate"]: COLOR_STAY, TARGET_LABELS["Enrolled"]: "#7FC8BF"}
LABEL_COL = "Nhãn"
SEP = ",."  # số trong biểu đồ: dấu phẩy thập phân, dấu chấm nghìn (như charts.py)


raw = load_raw_data()
if raw is None:
    st.stop()
df = raw.copy()
df[config.TARGET_COL] = df[config.TARGET_COL].astype(str).str.strip()

loader = DataLoader()
check = loader.quick_check(df)
dist = loader.label_distribution(df)
df[LABEL_COL] = (df[config.TARGET_COL] == config.TARGET_POSITIVE).map({True: DROPOUT, False: STAY})
dropout_rate = float((df[LABEL_COL] == DROPOUT).mean())

# ---------------- Thẻ số liệu ----------------
n_features = check["n_cols"] - 1
c1, c2, c3 = st.columns(3)
c1.metric("Sinh viên", f"{check['n_rows']:,}".replace(",", "."))
c2.metric("Đặc trưng", n_features, help=f"Mô hình dùng {len(FEATURE_COLS)} đặc trưng theo đề xuất; "
          f"{len(OTHER_LABELS)} cột còn lại ({', '.join(OTHER_LABELS.values())}) không đưa vào mô hình.")
c3.metric("Tỷ lệ bỏ học", fmt_pct(dropout_rate))

# ---------------- Phân bố nhãn ----------------
st.subheader("Phân bố nhãn")


def label_bar(part: pd.DataFrame, title: str):
    part = part.assign(text=[f"{n} ({fmt_pct(r)})" for n, r in zip(part["so_luong"], part["ty_le"])])
    fig = px.bar(part, x="ten", y="so_luong", color="ten", color_discrete_map=COLORS, text="text", title=title,
                 labels={"ten": "", "so_luong": "Số sinh viên"})
    fig.update_layout(showlegend=False, height=360, separators=SEP)
    return fig


three = dist[dist["nhom"] == "3 lớp"].assign(ten=lambda d: d["nhan"].map(TARGET_LABELS))
two = dist[dist["nhom"] == "2 lớp"].assign(
    ten=lambda d: d["nhan"].map(lambda s: DROPOUT if str(s).startswith(DROPOUT) else STAY))
left, right = st.columns(2)
left.plotly_chart(label_bar(three, "Nhãn gốc: 3 lớp"))
right.plotly_chart(label_bar(two, "Sau khi gộp: 2 lớp"))
st.info(
    f"**Kết luận:** sau khi gộp, lớp Bỏ học chiếm {fmt_pct(dropout_rate)}; cứ 1 sinh viên bỏ học có khoảng "
    f"{fmt_num((1 - dropout_rate) / dropout_rate, 1)} sinh viên không bỏ học → dữ liệu **mất cân bằng**. "
    "Vì vậy nhóm không dùng accuracy làm chỉ số chính mà dùng Recall, F1, ROC-AUC, PR-AUC; chia train/test phân tầng (80/20) và cho mô hình xử lý mất cân bằng "
    "(class_weight, scale_pos_weight), so sánh ở trang 2.",
    icon=":material/balance:",
)

# ---------------- Chất lượng dữ liệu ----------------
st.subheader("Chất lượng dữ liệu")
non_numeric = [c for c in df.columns if c not in (config.TARGET_COL, LABEL_COL)
               and not pd.api.types.is_numeric_dtype(df[c])]
q1, q2, q3 = st.columns(3)
q1.metric("Ô bị thiếu", check["n_missing"])
q2.metric("Dòng trùng lặp", check["n_duplicates"])
q3.metric("Cột không phải dạng số", len(non_numeric))
if check["n_missing"] == 0 and check["n_duplicates"] == 0 and not non_numeric:
    st.success("Dữ liệu sạch: không có ô thiếu, không có dòng trùng, mọi đặc trưng đều ở dạng số "
               "(cột mã được mã hóa lại ở bước tiền xử lý), không cần điền thiếu hay xóa dòng.",
               icon=":material/check_circle:")
else:
    st.warning("Cần xử lý trước khi huấn luyện: " + ", ".join(
        s for s, bad in [(f"{check['n_missing']} ô thiếu", check["n_missing"]),
                         (f"{check['n_duplicates']} dòng trùng", check["n_duplicates"]),
                         ("cột không phải số: " + ", ".join(non_numeric), non_numeric)] if bad))

# ---------------- Phân bố 1 đặc trưng theo nhãn ----------------
st.subheader("Phân bố đặc trưng theo nhãn")
feature = st.selectbox(
    "Chọn đặc trưng", list(FEATURE_LABELS),
    format_func=lambda c: label(c) + (" (mô hình không dùng)" if c in OTHER_LABELS else ""),
)
if feature in CODE_MAPS:
    names = df[feature].map(CODE_MAPS[feature]).fillna(df[feature].astype(str))
    counts = names.value_counts()
    # shortcut: chỉ hiện 10 nhóm đông nhất, phần còn lại gộp "Khác" cho dễ đọc (Nghề nghiệp có tới 46 mã)
    top = counts.index[:10]
    names = names.where(names.isin(top), "Khác")
    counts = names.value_counts()
    plot_df = pd.DataFrame({"nhom": names.map(lambda s: f"{s} ({counts[s]})"), LABEL_COL: df[LABEL_COL]})
    fig = px.histogram(plot_df, y="nhom", color=LABEL_COL, barnorm="percent", orientation="h",
                       color_discrete_map=COLORS, category_orders={"nhom": [f"{s} ({counts[s]})" for s in counts.index],
                                                                   LABEL_COL: [DROPOUT, STAY]},
                       labels={"nhom": "", "count": "% sinh viên trong nhóm"})
    fig.update_layout(height=max(300, 40 * len(counts) + 120), xaxis_title="% sinh viên trong nhóm", legend_title="",
                      separators=SEP)
    st.plotly_chart(fig)
    st.caption("Mỗi thanh là 100% sinh viên của một nhóm (số trong ngoặc là số sinh viên); phần đỏ cam là tỷ lệ bỏ học.")
else:
    fig = px.histogram(df, x=feature, color=LABEL_COL, barmode="overlay", histnorm="percent", opacity=0.6, nbins=40,
                       color_discrete_map=COLORS, category_orders={LABEL_COL: [DROPOUT, STAY]},
                       labels={feature: label(feature)})
    fig.update_layout(height=380, yaxis_title="% sinh viên trong lớp", legend_title="", separators=SEP)
    st.plotly_chart(fig)
    means = df.groupby(LABEL_COL)[feature].mean()
    st.caption(f"Trung bình: {DROPOUT} {fmt_num(means[DROPOUT], 2)} · {STAY} {fmt_num(means[STAY], 2)}. "
               "Mỗi lớp chuẩn hóa về 100% để so sánh hình dạng phân bố dù số lượng 2 lớp khác nhau.")

# ---------------- Heatmap tương quan ----------------
st.subheader("Tương quan giữa các đặc trưng số")
target_name = f"Nhãn: {DROPOUT}"
corr = df[NUMERIC_COLS].assign(**{target_name: (df[LABEL_COL] == DROPOUT).astype(int)}).corr()
corr.index = corr.columns = [label(c) for c in NUMERIC_COLS] + [target_name]
fig = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
fig.update_layout(height=760, coloraxis_colorbar_title="Hệ số", separators=SEP)
st.plotly_chart(fig)
top_corr = corr[target_name].drop(target_name).sort_values(key=abs, ascending=False).head(5)
st.caption(f"Hệ số tương quan Pearson giữa {len(NUMERIC_COLS)} đặc trưng số và nhãn {DROPOUT} (1/0). "
           "Tương quan mạnh nhất với bỏ học: "
           + "; ".join(f"{name} ({fmt_num(v, 2, signed=True)})" for name, v in top_corr.items()) + ".")
