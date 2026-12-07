"""
TÍNH NĂNG 6 · Dự đoán hàng loạt

Phụ trách : Dũng
Việc      : D3 (Ngày 2) upload và dự đoán · D4 (Ngày 3) hoàn thiện + file mẫu
Tiên quyết: D3 cần D1, L1 · D4 cần D3, L4 (DropoutPredictor.predict_batch)
Mở khóa   : T5, V7
Dùng      : utils.load_predictor(), config.ID_COL, config.DEMO_BATCH_CSV, config/feature_labels.py,
            src.preprocessor.FEATURE_COLS (danh sách cột bắt buộc), components.charts (RISK_COLORS, feature_text)
Đầu ra    : data/demo/demo_batch.csv (D4: 100 dòng lấy phân tầng từ tập test, bỏ cột Target, thêm cột MSSV giả)
Lưu ý     : File mẫu chỉ 100 dòng vì SHAP của Random Forest mất ~96 giây cho cả tập test (885 dòng).
"""
import csv

import pandas as pd
import streamlit as st

from components.charts import RISK_COLORS, RISK_LEVELS, feature_text
from config.feature_labels import CODE_MAPS, label
from src import config
from src.preprocessor import FEATURE_COLS
from utils import load_predictor, page_header

page_header("Dự đoán hàng loạt", "Tính năng 6", "Dũng", "D3, D4")

RISK_ORDER = list(reversed(RISK_LEVELS))   # Cao -> Thấp
DISPLAY_COLS = {
    config.ID_COL: "MSSV",
    "xac_suat": "Xác suất bỏ học",
    "muc_rui_ro": "Mức rủi ro",
    "yeu_to_chinh": "Yếu tố làm tăng nguy cơ",
}


def read_csv(source) -> pd.DataFrame:
    """Nhận cả ';' (bản UCI) lẫn ','; bỏ BOM và khoảng trắng ở tên cột."""
    df = pd.read_csv(source, sep=None, engine="python", encoding="utf-8-sig")
    df.columns = df.columns.astype(str).str.strip()
    return df


def validate(df: pd.DataFrame) -> list[str]:
    """Trả danh sách lỗi (rỗng nếu hợp lệ). Ép kiểu số tại chỗ cho các cột mô hình dùng."""
    if df.empty:
        return ["File không có dòng dữ liệu nào."]
    errors = []
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        errors.append(f"Thiếu {len(missing)} cột bắt buộc: " + ", ".join(f"`{c}` ({label(c)})" for c in missing))
    bad = {}
    for c in FEATURE_COLS:
        if c in df.columns:
            values = pd.to_numeric(df[c], errors="coerce")
            if n_bad := int(values.isna().sum()):
                bad[c] = n_bad
            df[c] = values
    if bad:
        errors.append("Có ô trống hoặc không phải số: " + ", ".join(f"`{c}` ({n} dòng)" for c, n in bad.items()))
    if config.ID_COL in df.columns and df[config.ID_COL].isna().any():
        errors.append(f"Cột `{config.ID_COL}` có ô trống.")
    return errors


def unknown_codes(df: pd.DataFrame) -> dict[str, list[int]]:
    """Mã không có trong bảng mã của dataset (mô hình vẫn chạy nhưng không hiểu mã đó)."""
    out = {}
    for col, codes in CODE_MAPS.items():
        if col in df.columns:
            values = pd.to_numeric(df[col], errors="coerce").dropna().astype(int)
            if extra := sorted(set(values) - set(codes)):
                out[col] = extra
    return out


def factor_vi(text: str) -> str:
    """'Course=171; Tuition fees up to date=0' -> 'Chuyên ngành ... = Thiết kế hoạt hình; Đóng học phí đúng hạn = Không'."""
    parts = []
    for item in text.split("; "):
        col, sep, value = item.rpartition("=")
        if not sep:
            return text  # câu "Không có yếu tố ..." của explainer, giữ nguyên
        try:
            value = float(value)
        except ValueError:
            pass
        parts.append(feature_text(col, value))  # cùng cách viết với trang 5
    return "; ".join(parts)


@st.cache_data(show_spinner="Đang dự đoán và tính yếu tố chính (SHAP)...")
def run_batch(_predictor, predictor_key: int, df: pd.DataFrame) -> pd.DataFrame:
    # predictor_key = id(predictor): mô hình đổi (best_model thay dummy) thì cache tự làm mới
    result = _predictor.predict_batch(df)
    result["yeu_to_chinh"] = result["yeu_to_chinh"].map(factor_vi)
    return result


# ---------------- Chọn file ----------------
st.markdown(
    f"Tải lên file CSV danh sách sinh viên: mỗi dòng một sinh viên, có cột `{config.ID_COL}` và đủ "
    f"{len(FEATURE_COLS)} cột đặc trưng như dữ liệu gốc (tên cột tiếng Anh). Chưa có file thì bấm **Dùng file mẫu**."
)
left, right = st.columns([2, 1], vertical_alignment="center")
uploaded = left.file_uploader("File CSV", type="csv", label_visibility="collapsed")
if config.DEMO_BATCH_CSV.exists():
    if right.button("Dùng file mẫu", icon=":material/description:", width="stretch"):
        st.session_state["batch_use_demo"] = True
    right.download_button("Tải file mẫu", config.DEMO_BATCH_CSV.read_bytes(), file_name="demo_batch.csv",
                          mime="text/csv", icon=":material/download:", width="stretch")

if uploaded is not None:
    source, source_name = uploaded, uploaded.name
elif st.session_state.get("batch_use_demo"):
    source, source_name = config.DEMO_BATCH_CSV, "demo_batch.csv (file mẫu)"
else:
    st.info("Chưa có file. Tải file CSV lên hoặc bấm **Dùng file mẫu**.", icon=":material/upload_file:")
    st.stop()

# ---------------- Đọc và kiểm tra ----------------
try:
    data = read_csv(source)
except (csv.Error, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, ValueError) as exc:
    st.error(f"Không đọc được `{source_name}` thành bảng CSV: {exc}")
    st.stop()

if errors := validate(data):
    st.error(f"File `{source_name}` chưa hợp lệ, chưa dự đoán được:\n\n" + "\n".join(f"- {e}" for e in errors))
    st.stop()

if config.ID_COL not in data.columns:
    data.insert(0, config.ID_COL, [f"Dòng {i}" for i in range(1, len(data) + 1)])
    st.info(f"File không có cột `{config.ID_COL}`, tạm dùng số thứ tự dòng làm mã sinh viên.")
elif data[config.ID_COL].duplicated().any():
    st.warning(f"Cột `{config.ID_COL}` có {int(data[config.ID_COL].duplicated().sum())} mã bị trùng.")
if unknown := unknown_codes(data):
    st.warning("Có mã không nằm trong bảng mã của dataset; mô hình vẫn dự đoán nhưng coi như không biết mã đó: "
               + "; ".join(f"{label(c)} = {', '.join(map(str, v))}" for c, v in unknown.items()))

predictor = load_predictor()
if predictor is None:
    st.stop()
try:
    result = run_batch(predictor, id(predictor), data)
except Exception as exc:  # lỗi từ mô hình / SHAP: báo rõ, không để app crash
    st.error(f"Không dự đoán được: {exc}")
    st.stop()

# ---------------- Tóm tắt theo mức rủi ro ----------------
st.caption(f"`{source_name}` · {len(result)} sinh viên · Mức rủi ro: Thấp < {config.RISK_LOW_MAX:.0%} · "
           f"Trung bình {config.RISK_LOW_MAX:.0%} – dưới {config.RISK_MEDIUM_MAX:.0%} · Cao từ {config.RISK_MEDIUM_MAX:.0%}")
counts = result["muc_rui_ro"].value_counts()
metric_cols = st.columns(4)
metric_cols[0].metric("Tổng số sinh viên", len(result))
for col, level in zip(metric_cols[1:], RISK_ORDER):
    n = int(counts.get(level, 0))
    col.metric(f"Nguy cơ {level.lower()} · {n / len(result):.0%}", n)

# ---------------- Bảng kết quả ----------------
levels = st.pills("Lọc theo mức rủi ro", RISK_ORDER, selection_mode="multi", default=RISK_ORDER)
shown = result[result["muc_rui_ro"].isin(levels)].rename(columns=DISPLAY_COLS)
st.dataframe(
    shown.style.map(lambda v: f"color: {RISK_COLORS.get(v, 'inherit')}; font-weight: 600", subset=["Mức rủi ro"]),
    hide_index=True,
    column_config={
        "Xác suất bỏ học": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="percent"),
        "Yếu tố làm tăng nguy cơ": st.column_config.TextColumn(width="large"),
    },
)
st.caption("Bảng xếp giảm dần theo xác suất bỏ học. \"Yếu tố làm tăng nguy cơ\": tối đa 2 đặc trưng đẩy xác suất "
           "bỏ học của sinh viên đó lên nhiều nhất (theo SHAP).")
st.download_button(
    f"Tải kết quả ({len(shown)} sinh viên)",
    shown.to_csv(index=False).encode("utf-8-sig"),  # utf-8-sig để Excel hiện đúng tiếng Việt
    file_name="ket_qua_du_doan_hang_loat.csv",
    mime="text/csv",
    icon=":material/download:",
    disabled=shown.empty,
)
