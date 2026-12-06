"""
TÍNH NĂNG 3 · Điều chỉnh ngưỡng cảnh báo

Phụ trách : Vũ
Việc      : V3 (Ngày 2) · V6 (Ngày 4, kết quả thật)
Tiên quyết: V1, L2 (Evaluator.metrics_by_threshold)
Dùng      : utils.load_test_predictions(), Evaluator.metrics_by_threshold(), components/charts.py

Ý tưởng: mô hình cho xác suất, còn "cảnh báo hay không" do ngưỡng quyết định. Hạ ngưỡng -> bắt được nhiều
sinh viên bỏ học hơn (Recall tăng) nhưng báo nhầm nhiều hơn (Precision giảm). Trang này cho kéo ngưỡng
và thấy ngay đánh đổi đó trên 885 sinh viên tập test.
"""
import numpy as np
import pandas as pd
import streamlit as st

from components.charts import (best_model_key, confusion_matrix_chart, fmt_num, fmt_pct, model_name,
                               probability_histogram, threshold_chart)
from src import config
from src.evaluator import Evaluator
from src.trainer import MODEL_NAMES
from utils import load_predictor, load_test_predictions, page_header

page_header("Điều chỉnh ngưỡng cảnh báo", "Tính năng 3", "Vũ", "V3, V6")

preds = load_test_predictions()
if preds is None:
    st.stop()
models = [m for m in MODEL_NAMES if f"proba_{m}" in preds]
y_true = preds["y_true"].to_numpy()
n_total, n_pos = len(y_true), int(y_true.sum())
DEFAULT = config.DEFAULT_DECISION_THRESHOLD   # 0.5

# Mô hình app đang dùng (best_model.joblib) làm lựa chọn mặc định
best = best_model_key(load_predictor())


@st.cache_data(show_spinner=False)
def threshold_table(y: np.ndarray, proba: np.ndarray) -> pd.DataFrame:
    """Bảng chỉ số tại mọi ngưỡng 0.05–0.95 (bước 0.01) + cột F2 và số cảnh báo."""
    table = Evaluator().metrics_by_threshold(y, proba)
    b2 = config.F_BETA ** 2
    p, r = table["precision"], table["recall"]
    table["f2"] = np.where(p + r > 0, (1 + b2) * p * r / (b2 * p + r).replace(0, 1), 0.0)
    table["alerts"] = table["tp"] + table["fp"]
    table["threshold"] = table["threshold"].round(2)
    return table


pct = fmt_pct


# ---------------- Chọn mô hình và ngưỡng ----------------
col_model, col_slider = st.columns([1, 2], vertical_alignment="bottom")
chosen = col_model.selectbox("Mô hình", models, index=models.index(best) if best in models else 0,
                             format_func=lambda m: model_name(m) + (" ★" if m == best else ""))
table = threshold_table(y_true, preds[f"proba_{chosen}"].to_numpy())
best_f2 = float(table.loc[table["f2"].idxmax(), "threshold"])
reach_90 = table[table["recall"] >= 0.90]
t_recall90 = float(reach_90["threshold"].max()) if not reach_90.empty else None

if "threshold" not in st.session_state:
    st.session_state.threshold = DEFAULT


def set_threshold(value: float) -> None:
    st.session_state.threshold = value


with col_slider:
    threshold = st.slider("Ngưỡng cảnh báo: xác suất bỏ học từ mức này trở lên thì cảnh báo",
                          0.05, 0.95, step=0.01, format="%.2f", key="threshold")

b1, b2_, b3, _ = st.columns([1, 1, 1, 1])
b1.button(f"Mặc định ({fmt_num(DEFAULT, 2)})", on_click=set_threshold, args=(DEFAULT,), width="stretch")
b2_.button(f"F2 cao nhất ({fmt_num(best_f2, 2)})", on_click=set_threshold, args=(best_f2,), width="stretch",
           help="Ngưỡng cân bằng tốt nhất theo chỉ số nhóm chọn (Recall nặng gấp đôi Precision)")
if t_recall90 is not None:
    b3.button(f"Bắt ≥ 90% ({fmt_num(t_recall90, 2)})", on_click=set_threshold, args=(t_recall90,), width="stretch",
              help="Ngưỡng cao nhất mà vẫn bắt được ít nhất 90% sinh viên bỏ học")

row = table.loc[(table["threshold"] - threshold).abs().idxmin()]
ref = table.loc[(table["threshold"] - DEFAULT).abs().idxmin()]
tp, fp, fn, tn = (int(row[c]) for c in ("tp", "fp", "fn", "tn"))

# ---------------- 4 thẻ số (so với ngưỡng mặc định) ----------------
c1, c2, c3, c4 = st.columns(4)
same = abs(threshold - DEFAULT) < 1e-9
c1.metric("Recall", pct(row["recall"]), None if same else f"{fmt_num((row['recall'] - ref['recall']) * 100, 1, True)} điểm %",
          help="Tỷ lệ sinh viên bỏ học thực sự được cảnh báo")
c2.metric("Precision", pct(row["precision"]),
          None if same else f"{fmt_num((row['precision'] - ref['precision']) * 100, 1, True)} điểm %",
          help="Trong số sinh viên bị cảnh báo, bao nhiêu % bỏ học thật")
c3.metric("Sinh viên bị cảnh báo", f"{tp + fp} / {n_total}", None if same else f"{int(row['alerts'] - ref['alerts']):+d}",
          delta_color="off", help="Số sinh viên nhà trường cần gọi tư vấn")
c4.metric("Bỏ lọt", f"{fn} / {n_pos}", None if same else f"{int(row['fn'] - ref['fn']):+d}", delta_color="inverse",
          help="Sinh viên bỏ học thật nhưng không được cảnh báo")
if not same:
    st.caption(f"Mũi tên: thay đổi so với ngưỡng mặc định {fmt_num(DEFAULT, 2)}.")

st.info(
    f"**Ở ngưỡng {threshold:.0%}** ({model_name(chosen)}): nhà trường cần tư vấn **{tp + fp} sinh viên** "
    f"({pct((tp + fp) / n_total)} tập test), trong đó **{tp} em bỏ học thật** "
    f"(bắt được {pct(tp / n_pos)} số sinh viên bỏ học) và {fp} em được tư vấn dù không cần. "
    f"**Bỏ sót {fn} em** bỏ học mà không được cảnh báo.",
    icon=":material/campaign:",
)

# ---------------- Ma trận nhầm lẫn + histogram ----------------
left, right = st.columns(2)
left.plotly_chart(confusion_matrix_chart([[tn, fp], [fn, tp]], f"Ma trận nhầm lẫn · ngưỡng {fmt_num(threshold, 2)}"))
right.plotly_chart(probability_histogram(y_true, preds[f"proba_{chosen}"], threshold))
st.caption("Histogram: bên phải đường ngưỡng là sinh viên bị cảnh báo. Cột xanh bên phải = báo nhầm, "
           "cột cam bên trái = bỏ lọt. Kéo ngưỡng sang trái để bớt bỏ lọt, đổi lại báo nhầm tăng.")

# ---------------- Chỉ số theo ngưỡng ----------------
st.plotly_chart(threshold_chart(table, threshold, best_f2))
st.caption(f"F2 cao nhất ({fmt_num(table['f2'].max())}) tại ngưỡng {fmt_num(best_f2, 2)}. "
           "Đường Recall và Precision cắt nhau ở ngưỡng mà mô hình bắt đúng bao nhiêu thì báo nhầm bấy nhiêu. "
           f"Lưu ý: ngưỡng này tìm trên chính tập test nên chỉ để minh họa đánh đổi; trang 4 và 6 vẫn dùng "
           f"mức rủi ro cố định ({config.RISK_LOW_MAX:.0%} / {config.RISK_MEDIUM_MAX:.0%}).")

with st.expander("Bảng chỉ số tại một số ngưỡng"):
    marks = sorted({0.2, 0.3, 0.4, DEFAULT, 0.6, 0.7, round(best_f2, 2), round(threshold, 2)})
    view = table[table["threshold"].isin(marks)][["threshold", "recall", "precision", "f1", "f2", "alerts", "fn", "fp"]]
    view = view.rename(columns={"threshold": "Ngưỡng", "recall": "Recall", "precision": "Precision", "f1": "F1",
                                "f2": "F2", "alerts": "Cảnh báo", "fn": "Bỏ lọt", "fp": "Báo nhầm"})
    st.dataframe(view.style.format({"Ngưỡng": lambda v: fmt_num(v, 2), "Recall": fmt_num, "Precision": fmt_num,
                                    "F1": fmt_num, "F2": fmt_num}), hide_index=True, width="stretch")
    st.caption("Ngưỡng chỉ đổi cách ra quyết định, không huấn luyện lại mô hình, nên ROC-AUC và PR-AUC không đổi.")
