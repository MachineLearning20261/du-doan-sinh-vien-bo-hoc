"""
Hàm dùng chung cho mọi trang: nạp dữ liệu, mô hình, kết quả (có cache) và khung "đang xây dựng".

Phụ trách : Tiến
Việc      : T1 (Ngày 1, đã có sẵn trong khung) · T5 (Ngày 4) kiểm tra lại khi chuyển sang best_model
Mở khóa   : mọi trang của app
Quy tắc   : Trang nào cũng lấy dữ liệu qua các hàm ở đây, không tự đọc file.
            Cache tự làm mới khi file thay đổi (khóa cache gồm thời điểm sửa file).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import config  # noqa: E402


# ---------------- Nạp file (có cache) ----------------
# File nào do việc nào tạo ra (khớp bảng phân việc)
_PRODUCED_BY = {
    config.DATA_RAW: "T1 (Tiến) đưa dataset.csv lên repo",
    config.TRAIN_CSV: "M1 (Mạnh) chạy DataLoader",
    config.TEST_CSV: "M1 (Mạnh) chạy DataLoader",
    config.METRICS_JSON: "L1 (Linh) chạy scripts/make_dummy_artifacts.py, sau đó train.py",
    config.TEST_PREDICTIONS_CSV: "L1 (Linh) chạy scripts/make_dummy_artifacts.py, sau đó train.py",
    config.FEATURE_IMPORTANCE_CSV: "L1 (Linh) chạy scripts/make_dummy_artifacts.py, sau đó train.py",
    config.IMBALANCE_EXPERIMENT_CSV: "M4 (Mạnh) thí nghiệm mất cân bằng",
    config.MODEL_FILES["dummy"]: "L1 (Linh) chạy scripts/make_dummy_artifacts.py",
    config.MODEL_FILES["best"]: "M6 (Mạnh) chạy train.py để chốt mô hình",
}


def _warn_missing(path: Path) -> None:
    st.warning(f"Chưa có file `{path.relative_to(ROOT)}`. Cần việc: {_PRODUCED_BY.get(path, 'python train.py')}.")


@st.cache_data(show_spinner=False)
def _read_csv(path: str, mtime: float, raw: bool = False) -> pd.DataFrame:
    if raw:
        df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    else:
        df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = df.columns.astype(str).str.replace("\ufeff", "", regex=False).str.strip()
    return df


@st.cache_data(show_spinner=False)
def _read_json(path: str, mtime: float) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_csv(path: Path, raw: bool = False) -> pd.DataFrame | None:
    if not path.exists():
        _warn_missing(path)
        return None
    return _read_csv(str(path), path.stat().st_mtime, raw)


def load_raw_data() -> pd.DataFrame | None:
    """Dữ liệu gốc, nhãn 3 lớp. Dùng ở tính năng 1."""
    return _load_csv(config.DATA_RAW, raw=True)


def load_train_set() -> pd.DataFrame | None:
    """Tập train (nhãn 0/1). Dùng ở tính năng 4 để tính giá trị mặc định cho form nhập."""
    return _load_csv(config.TRAIN_CSV)


def load_test_set() -> pd.DataFrame | None:
    """Tập test (nhãn 0/1). Dùng ở tính năng 4 để lấy sinh viên ngẫu nhiên."""
    return _load_csv(config.TEST_CSV)


def load_test_predictions() -> pd.DataFrame | None:
    """y_true, proba_lr, proba_rf, proba_xgb. Dùng ở tính năng 2, 3."""
    return _load_csv(config.TEST_PREDICTIONS_CSV)


def load_feature_importance() -> pd.DataFrame | None:
    """feature, rf_importance, shap_mean_abs, lr_coef. Dùng ở tính năng 7."""
    return _load_csv(config.FEATURE_IMPORTANCE_CSV)


def load_imbalance_experiment() -> pd.DataFrame | None:
    """model, balancing, recall, precision, f1, roc_auc, pr_auc. Dùng ở tính năng 2 (mục mất cân bằng)."""
    return _load_csv(config.IMBALANCE_EXPERIMENT_CSV)


def load_metrics() -> dict | None:
    """{"lr": {...}, "rf": {...}, "xgb": {...}}. Dùng ở tính năng 2."""
    path = config.METRICS_JSON
    if not path.exists():
        _warn_missing(path)
        return None
    return _read_json(str(path), path.stat().st_mtime)


@st.cache_resource(show_spinner="Đang nạp mô hình...")
def _load_predictor(path: str, mtime: float):
    from src.predictor import DropoutPredictor
    return DropoutPredictor(path)


def load_predictor():
    """Ưu tiên best_model.joblib, chưa có thì dùng dummy.joblib. Dùng ở tính năng 4, 5, 6."""
    for key in ("best", "dummy"):
        path = config.MODEL_FILES[key]
        if path.exists():
            if key == "dummy":
                st.caption("Đang dùng mô hình giả (dummy.joblib).")
            return _load_predictor(str(path), path.stat().st_mtime)
    _warn_missing(config.MODEL_FILES["dummy"])
    return None


# ---------------- Khung trang ----------------
def page_header(title: str, feature: str, owner: str, tasks: str) -> None:
    st.title(title)
    st.caption(f"{feature} · Phụ trách: {owner} · Việc: {tasks}")


def under_construction(todos: list[str], uses: list[str], prereqs: str) -> None:
    """Hiện danh sách việc còn lại. Xóa lời gọi hàm này khi trang đã làm xong."""
    st.info("Trang đang xây dựng.", icon=":material/construction:")
    st.markdown("**Cần làm**\n" + "\n".join(f"- {t}" for t in todos))
    st.markdown("**Dùng**: " + " · ".join(f"`{u}`" for u in uses))
    st.markdown(f"**Tiên quyết**: {prereqs}")
