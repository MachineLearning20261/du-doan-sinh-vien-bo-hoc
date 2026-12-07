"""
TÍNH NĂNG 2 · So sánh mô hình

Phụ trách : Vũ
Việc      : V2 (Ngày 1, dữ liệu giả) · V5 (Ngày 3, mục mất cân bằng) · V6 (Ngày 4, kết quả thật)
Tiên quyết: V2 cần V1, L1 · V5 cần V2, M4 · V6 cần V3, V4, V5, L6
Dùng      : utils.load_metrics(), utils.load_test_predictions(), utils.load_imbalance_experiment(),
            components/charts.py, Evaluator.roc_points() / pr_points() (hoặc sklearn.metrics trực tiếp)

Mọi số trên trang đọc từ results/ do train.py ghi ra, trang không tự huấn luyện hay tính lại mô hình.
"""
import pandas as pd
import streamlit as st

from components.charts import (HIGHLIGHT_GOOD, best_model_key, confusion_matrix_chart, fmt_num, fmt_pct,
                               imbalance_chart, model_name, pr_chart, roc_chart)
from src import config
from src.evaluator import Evaluator
from src.trainer import MODEL_NAMES
from utils import load_imbalance_experiment, load_metrics, load_predictor, load_test_predictions, page_header

page_header("So sánh mô hình", "Tính năng 2", "Vũ", "V2, V5, V6")

metrics = load_metrics()
preds = load_test_predictions()
if metrics is None or preds is None:
    st.stop()
models = [m for m in MODEL_NAMES if m in metrics]

# Mô hình đang được app dùng (best_model.joblib, chọn ở M6 theo CV F2 trên tập train)
best = best_model_key(load_predictor())
if best not in models:
    best = None


def f_beta(precision: float, recall: float, beta: float = config.F_BETA) -> float:
    b2 = beta ** 2
    return 0.0 if precision + recall == 0 else (1 + b2) * precision * recall / (b2 * precision + recall)


pct = fmt_pct


# ---------------- 1. Bảng chỉ số ----------------
st.subheader("Chỉ số trên tập test")
rows = []
for m in models:
    s = metrics[m]
    (tn, fp), (fn, tp) = s["confusion_matrix"]
    rows.append({
        "Mô hình": model_name(m) + (" ★" if m == best else ""),
        "Recall": s["recall"], "Precision": s["precision"], "F1": s["f1"],
        "F2": f_beta(s["precision"], s["recall"]), "ROC-AUC": s["roc_auc"], "PR-AUC": s["pr_auc"],
        "Bỏ lọt (FN)": int(fn), "Báo nhầm (FP)": int(fp),
    })
table = pd.DataFrame(rows).set_index("Mô hình")
score_cols = ["Recall", "Precision", "F1", "F2", "ROC-AUC", "PR-AUC"]
count_cols = ["Bỏ lọt (FN)", "Báo nhầm (FP)"]
styled = (table.style
          .format(fmt_num, subset=score_cols)
          .highlight_max(subset=score_cols, props=HIGHLIGHT_GOOD)
          .highlight_min(subset=count_cols, props=HIGHLIGHT_GOOD))
st.dataframe(styled, width="stretch")
st.caption(f"{len(preds)} sinh viên tập test (20%, mô hình chưa từng thấy) · ngưỡng 0,5 · ô tô xanh = tốt nhất cột · "
           "★ = mô hình app đang dùng. F2 coi Recall nặng gấp đôi Precision.")

if best is not None:
    b = table.iloc[models.index(best)]
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    c1.metric("Mô hình được chọn", model_name(best))
    c2.metric("Recall", pct(b["Recall"]), help="Tỷ lệ sinh viên bỏ học thực sự được mô hình phát hiện")
    c3.metric("F2", fmt_num(b["F2"]), help="Chỉ số chọn mô hình của nhóm (sheet Quy ước)")
    c4.metric("Bỏ lọt", f"{int(b['Bỏ lọt (FN)'])} / {int(b['Bỏ lọt (FN)'] + metrics[best]['confusion_matrix'][1][1])}",
              help="Số sinh viên bỏ học mà mô hình không cảnh báo")
    st.info(
        f"**{model_name(best)}** được chọn vì có **F2 cao nhất khi kiểm định chéo 5-fold trên tập train** "
        "(bước M6). Tập test chỉ dùng để báo cáo kết quả cuối, không dùng để chọn mô hình, tránh \"học tủ\" theo tập test. "
        "Nhóm ưu tiên F2 vì bỏ lọt một sinh viên sắp bỏ học (FN) tốn kém hơn cảnh báo nhầm một sinh viên (FP).",
        icon=":material/emoji_events:",
    )

# ---------------- 2. Ma trận nhầm lẫn ----------------
st.subheader("Ma trận nhầm lẫn")
left, right = st.columns([3, 2], vertical_alignment="center")
with right:
    chosen = st.radio("Chọn mô hình", models, index=models.index(best) if best else 0,
                      format_func=lambda m: model_name(m) + (" ★" if m == best else ""))
    (tn, fp), (fn, tp) = metrics[chosen]["confusion_matrix"]
    st.markdown(
        f"- **Bắt đúng {tp}** trên {tp + fn} sinh viên bỏ học ({pct(tp / (tp + fn))}).\n"
        f"- **Bỏ lọt {fn}** sinh viên bỏ học: không được cảnh báo, đây là lỗi nhóm muốn giảm nhất.\n"
        f"- **Báo nhầm {fp}** trên {tn + fp} sinh viên không bỏ học: được tư vấn thêm dù không cần.\n"
        f"- Trong {tp + fp} cảnh báo, {pct(tp / (tp + fp))} là đúng (Precision)."
    )
    st.caption("Muốn bớt bỏ lọt thì hạ ngưỡng ở trang 3 · Điều chỉnh ngưỡng.")
left.plotly_chart(confusion_matrix_chart(metrics[chosen]["confusion_matrix"], f"{model_name(chosen)} · ngưỡng 0,5"))

# ---------------- 3. Đường ROC và PR ----------------
st.subheader("Đường ROC và Precision–Recall")
ev = Evaluator()
y_true = preds["y_true"]
roc = {m: ev.roc_points(y_true, preds[f"proba_{m}"]) for m in models if f"proba_{m}" in preds}
pr = {m: ev.pr_points(y_true, preds[f"proba_{m}"]) for m in models if f"proba_{m}" in preds}
left, right = st.columns(2)
left.plotly_chart(roc_chart(roc))
right.plotly_chart(pr_chart(pr, positive_rate=float(y_true.mean())))
st.caption("ROC và PR xét **mọi ngưỡng**, không chỉ 0,5. Đường càng sát góc trên (ROC: trên trái, PR: trên phải) càng tốt. "
           "Khi dữ liệu mất cân bằng, đường PR phân biệt các mô hình rõ hơn ROC.")

# ---------------- 4. Có / không xử lý mất cân bằng (V5) ----------------
st.subheader("Có / không xử lý mất cân bằng")
imb = load_imbalance_experiment()
if imb is not None:
    metric_labels = {"recall": "Recall", "precision": "Precision", "f1": "F1", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}
    metric = st.segmented_control("Chỉ số", list(metric_labels), default="recall",
                                  format_func=metric_labels.get) or "recall"
    left, right = st.columns([1, 1], vertical_alignment="center")
    left.plotly_chart(imbalance_chart(imb, metric))

    wide = imb.pivot(index="model", columns="balancing", values=["recall", "precision", "f1"])
    gain = pd.DataFrame({
        "Mô hình": [model_name(m) for m in wide.index],
        "Recall": [f"{fmt_num(wide.loc[m, ('recall', 'none')])} → {fmt_num(wide.loc[m, ('recall', 'auto')])}" for m in wide.index],
        "Precision": [f"{fmt_num(wide.loc[m, ('precision', 'none')])} → {fmt_num(wide.loc[m, ('precision', 'auto')])}"
                      for m in wide.index],
        "F1": [f"{fmt_num(wide.loc[m, ('f1', 'none')])} → {fmt_num(wide.loc[m, ('f1', 'auto')])}" for m in wide.index],
    }).set_index("Mô hình")
    right.dataframe(gain, width="stretch")
    d_recall = (wide["recall"]["auto"] - wide["recall"]["none"]) * 100
    right.caption("Không xử lý → có xử lý · trung bình 5 fold trên tập train.")
    st.info(
        f"**Kết luận:** xử lý mất cân bằng (LR, RF: class_weight=\"balanced\"; XGBoost: scale_pos_weight ≈ "
        f"{fmt_num((1 - y_true.mean()) / y_true.mean(), 1)}) làm Recall tăng {d_recall.min():.0f}–{d_recall.max():.0f} điểm phần trăm, "
        "đổi lại Precision giảm khoảng 3,7–7,8 điểm phần trăm, trong khi F1 tăng nhẹ khoảng 0,3–1,1 điểm phần trăm. "
        "ROC-AUC giảm rất ít, khoảng 0,0003–0,0020. Chỉ số này không phụ thuộc ngưỡng phân loại, "
        "nhưng vẫn có thể thay đổi khi mô hình được huấn luyện theo các phương pháp xử lý mất cân bằng khác. "
        "Vì bài toán ưu tiên không bỏ lọt sinh viên bỏ học, nhóm chọn **có xử lý** cho cả 3 mô hình.",
        icon=":material/balance:",
    )

with st.expander("Cách đọc các chỉ số"):
    st.markdown(
        "- **Recall**: trong số sinh viên thực sự bỏ học, mô hình phát hiện được bao nhiêu phần trăm.\n"
        "- **Precision**: trong số sinh viên bị cảnh báo, bao nhiêu phần trăm thực sự bỏ học.\n"
        "- **F1**: trung bình điều hòa của Precision và Recall (coi hai bên như nhau).\n"
        "- **F2**: giống F1 nhưng Recall nặng gấp đôi; là chỉ số nhóm dùng để tinh chỉnh và chọn mô hình.\n"
        "- **ROC-AUC**: xác suất mô hình xếp một sinh viên bỏ học cao hơn một sinh viên không bỏ học (0,5 = đoán bừa).\n"
        "- **PR-AUC**: diện tích dưới đường Precision–Recall; mốc đoán bừa bằng tỷ lệ bỏ học (≈ 32%)."
    )
