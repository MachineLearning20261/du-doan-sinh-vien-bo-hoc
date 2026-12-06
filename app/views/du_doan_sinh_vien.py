"""
TÍNH NĂNG 4 · Dự đoán cho 1 sinh viên  (+ TÍNH NĂNG 5 · Giải thích, hiện ngay dưới kết quả)

Phụ trách : Tiến
Việc      : T2 (Ngày 1) form nhập · T3 (Ngày 2) dự đoán · T4 (Ngày 3) giải thích · T5 (Ngày 4) mô hình chốt
Tiên quyết: T2 cần D1 · T3 cần T2, L1, M1, V1 · T4 cần T3, L4
Dùng      : utils.load_predictor(), utils.load_train_set(), utils.load_test_set(),
            config/feature_labels.py, components/charts.py, components/explanation.py
"""
from __future__ import annotations

import random

import pandas as pd
import streamlit as st

from components.charts import RISK_COLORS, gauge_chart
from components.explanation import render_explanation
from config.feature_labels import CODE_MAPS, FEATURE_GROUPS, TARGET_LABELS
from src import config
from utils import load_predictor, load_raw_data, load_test_set, load_train_set, page_header

page_header("Dự đoán cho 1 sinh viên", "Tính năng 4–5", "Tiến", "T2, T3, T4")

FORM_COLS: list[str] = [col for group in FEATURE_GROUPS.values() for col in group]

# Đặc tả kiểu nhập cho 19 cột số: (is_float, min_val, max_val, step, format)
_FLOAT_SPECS: dict[str, tuple[float, float, float, str]] = {
    "Previous qualification (grade)": (0.0, 200.0, 0.5, "%.1f"),
    "Admission grade": (0.0, 200.0, 0.5, "%.1f"),
    "Curricular units 1st sem (grade)": (0.0, 20.0, 0.1, "%.2f"),
    "Curricular units 2nd sem (grade)": (0.0, 20.0, 0.1, "%.2f"),
    "Unemployment rate": (0.0, 100.0, 0.1, "%.1f"),
    "Inflation rate": (-20.0, 100.0, 0.1, "%.1f"),
    "GDP": (-50.0, 50.0, 0.01, "%.2f"),
}
_INT_BOUNDS: dict[str, tuple[int, int]] = {
    "Application order": (0, 15),
    "Age at enrollment": (15, 100),
}

_SAMPLE_KEY = "sv_sample_info"
_RESULT_KEY = "sv_prediction_result"


def _widget_key(col: str) -> str:
    return f"sv_form_{col}"


def _numeric_spec(col: str) -> tuple[bool, int | float, int | float, int | float, str]:
    if col in _FLOAT_SPECS:
        lo, hi, step, fmt = _FLOAT_SPECS[col]
        return True, lo, hi, step, fmt
    lo, hi = _INT_BOUNDS.get(col, (0, 60))
    return False, lo, hi, 1, "%d"


def _coerce_value(col: str, raw_val, fallback: int | float) -> int | float:
    if raw_val is None or pd.isna(raw_val):
        return fallback
    if col in CODE_MAPS:
        try:
            code = int(round(float(raw_val)))
        except (TypeError, ValueError):
            return fallback
        return code if code in CODE_MAPS[col] else fallback

    is_float, lo, hi, _, _ = _numeric_spec(col)
    try:
        num = float(raw_val)
    except (TypeError, ValueError):
        return fallback
    clamped = min(max(num, float(lo)), float(hi))
    if is_float:
        return round(clamped, 2)
    return int(round(clamped))


@st.cache_data(show_spinner=False)
def _compute_defaults(df: pd.DataFrame | None) -> dict[str, int | float]:
    """Trung vị cho cột số, giá trị phổ biến nhất (mode) cho cột mã."""
    defaults: dict[str, int | float] = {}
    for col in FORM_COLS:
        if col in CODE_MAPS:
            fallback = next(iter(CODE_MAPS[col]))
            if df is not None and col in df.columns:
                modes = df[col].dropna().mode()
                defaults[col] = _coerce_value(col, modes.iloc[0] if not modes.empty else None, fallback)
            else:
                defaults[col] = fallback
        else:
            is_float, lo, _, _, _ = _numeric_spec(col)
            fallback = float(lo) if is_float else int(lo)
            if df is not None and col in df.columns:
                med = pd.to_numeric(df[col], errors="coerce").dropna().median()
                defaults[col] = _coerce_value(col, med, fallback)
            else:
                defaults[col] = fallback
    return defaults


def _init_form_state(defaults: dict[str, int | float]) -> None:
    for col in FORM_COLS:
        key = _widget_key(col)
        if key not in st.session_state:
            st.session_state[key] = defaults[col]


def _apply_values_to_state(values: pd.Series | dict, defaults: dict[str, int | float]) -> dict[str, int | float]:
    applied: dict[str, int | float] = {}
    for col in FORM_COLS:
        raw_val = values[col] if col in values else None
        val = _coerce_value(col, raw_val, defaults[col])
        st.session_state[_widget_key(col)] = val
        applied[col] = val
    return applied


def _current_form_values() -> dict[str, int | float]:
    return {col: st.session_state[_widget_key(col)] for col in FORM_COLS}


def _risk_guidance(level: str) -> str:
    if level == "Thấp":
        return f"Nguy cơ thấp (< {config.RISK_LOW_MAX:.0%}). Sinh viên có xu hướng học tập ổn định."
    if level == "Trung bình":
        return (
            f"Nguy cơ trung bình ({config.RISK_LOW_MAX:.0%} – dưới {config.RISK_MEDIUM_MAX:.0%}). "
            "Nên theo dõi tiến độ học tập và nhắc nhở kịp thời."
        )
    return f"Nguy cơ cao (từ {config.RISK_MEDIUM_MAX:.0%} trở lên). Cần ưu tiên liên hệ và hỗ trợ sớm."


# ---------------- Chuẩn bị giá trị mặc định & trạng thái ----------------
train_df = load_train_set()
reference_df = train_df if train_df is not None else load_raw_data()
defaults = _compute_defaults(reference_df)
_init_form_state(defaults)

test_df = load_test_set()

# ---------------- Thanh thao tác nhanh (T3) ----------------
st.markdown(
    "Nhập thông tin sinh viên theo 3 nhóm đặc trưng bên dưới hoặc bấm **Lấy sinh viên ngẫu nhiên từ tập test** "
    "để nạp nhanh hồ sơ thực tế (mặc định là trung vị / giá trị phổ biến nhất từ tập train)."
)

btn_col1, btn_col2, _ = st.columns([1.4, 1, 2])
sample_clicked = btn_col1.button(
    "Lấy sinh viên ngẫu nhiên từ tập test",
    icon=":material/shuffle:",
    disabled=test_df is None or test_df.empty,
    width="stretch",
)
reset_clicked = btn_col2.button(
    "Đặt lại mặc định",
    icon=":material/restart_alt:",
    width="stretch",
)

if reset_clicked:
    _apply_values_to_state(defaults, defaults)
    st.session_state.pop(_SAMPLE_KEY, None)
    st.session_state.pop(_RESULT_KEY, None)
    st.rerun()

if sample_clicked and test_df is not None and not test_df.empty:
    prev_idx = (st.session_state.get(_SAMPLE_KEY) or {}).get("index")
    candidates = list(range(len(test_df)))
    if prev_idx in candidates and len(candidates) > 1:
        candidates.remove(prev_idx)
    idx = random.choice(candidates)
    row = test_df.iloc[idx]
    applied = _apply_values_to_state(row, defaults)
    target_val = int(row[config.TARGET_COL]) if config.TARGET_COL in row and pd.notna(row[config.TARGET_COL]) else None
    st.session_state[_SAMPLE_KEY] = {
        "index": idx,
        "target": target_val,
        "values": applied,
    }

active_sample = st.session_state.get(_SAMPLE_KEY)
if active_sample is not None and active_sample.get("target") is not None:
    true_label = TARGET_LABELS.get(active_sample["target"], str(active_sample["target"]))
    st.info(
        f"Đang nạp hồ sơ **sinh viên mẫu #{active_sample['index'] + 1}** từ tập test · "
        f"Nhãn thật: :{ 'red' if active_sample['target'] == 1 else 'green' }[**{true_label}**]",
        icon=":material/person:",
    )

# ---------------- Form nhập 3 nhóm đặc trưng (T2) ----------------
with st.form("student_prediction_form"):
    tabs = st.tabs(list(FEATURE_GROUPS.keys()))
    for tab, (_, group_cols) in zip(tabs, FEATURE_GROUPS.items()):
        with tab:
            cols_ui = st.columns(2)
            for i, (col, vi_label) in enumerate(group_cols.items()):
                target_col = cols_ui[i % 2]
                if col in CODE_MAPS:
                    code_map = CODE_MAPS[col]
                    target_col.selectbox(
                        vi_label,
                        options=list(code_map.keys()),
                        format_func=lambda code, cmap=code_map: cmap.get(code, str(code)),
                        key=_widget_key(col),
                    )
                else:
                    is_float, lo, hi, step, fmt = _numeric_spec(col)
                    target_col.number_input(
                        vi_label,
                        min_value=lo,
                        max_value=hi,
                        step=step,
                        format=fmt,
                        key=_widget_key(col),
                    )

    submitted = st.form_submit_button(
        "Dự đoán nguy cơ bỏ học",
        type="primary",
        icon=":material/analytics:",
    )

# ---------------- Chạy dự đoán & giải thích (T3, T4) ----------------
if submitted or sample_clicked:
    current_values = _current_form_values()
    sample_for_result = None
    if active_sample is not None and active_sample.get("values") == current_values:
        sample_for_result = active_sample
    elif submitted:
        # Người dùng đã chỉnh sửa tay -> xóa thông tin sinh viên mẫu cũ để tránh nhầm nhãn thật
        st.session_state.pop(_SAMPLE_KEY, None)

    predictor = load_predictor()
    if predictor is None:
        st.stop()

    row_df = pd.DataFrame([current_values])
    try:
        with st.spinner("Đang dự đoán và tính giải thích SHAP..."):
            proba = float(predictor.predict_proba(row_df)[0])
            level = predictor.risk_level(proba)
            explain_df = predictor.explain(row_df, top_k=10)
            base_value = getattr(getattr(predictor, "_explainer", None), "base_value", None)
    except Exception as exc:
        st.error(f"Không dự đoán hoặc giải thích được: {exc}")
        st.stop()

    st.session_state[_RESULT_KEY] = {
        "proba": proba,
        "level": level,
        "explain_df": explain_df,
        "base_value": base_value,
        "sample": sample_for_result,
    }

# ---------------- Hiển thị kết quả ----------------
result = st.session_state.get(_RESULT_KEY)
if result is not None:
    st.divider()
    st.subheader("Kết quả dự đoán")

    proba = result["proba"]
    level = result["level"]
    risk_color = RISK_COLORS.get(level, "#3D5A80")
    sample_info = result.get("sample")

    left, right = st.columns([1, 1.3], vertical_alignment="center")
    with left:
        m1, m2 = st.columns(2)
        m1.metric("Xác suất bỏ học", f"{proba:.1%}".replace(".", ","))
        m2.markdown(
            f"<div style='padding-top:0.25rem'>"
            f"<div style='font-size:0.875rem;color:gray'>Mức rủi ro</div>"
            f"<div style='font-size:1.75rem;font-weight:700;color:{risk_color}'>{level}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
        if sample_info is not None and sample_info.get("target") is not None:
            true_label = TARGET_LABELS.get(sample_info["target"], str(sample_info["target"]))
            pred_label = TARGET_LABELS[1] if proba >= config.DEFAULT_DECISION_THRESHOLD else TARGET_LABELS[0]
            matched = true_label == pred_label
            st.markdown(
                f"**Sinh viên mẫu #{sample_info['index'] + 1} (tập test):** Nhãn thật là **{true_label}** "
                f"({'khớp' if matched else 'lệch'} với dự đoán tại ngưỡng {config.DEFAULT_DECISION_THRESHOLD:.0%})."
            )
        st.info(_risk_guidance(level), icon=":material/info:")

    with right:
        st.plotly_chart(gauge_chart(proba), width="stretch")

    st.divider()
    render_explanation(result["explain_df"], proba, base_value=result.get("base_value"))
