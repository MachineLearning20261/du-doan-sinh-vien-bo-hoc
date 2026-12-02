"""
Cấu hình dùng chung cho toàn dự án (khớp với sheet "Quy ước").

Có sẵn trong khung (T1). Mọi đường dẫn, hằng số và ngưỡng đặt ở đây, không viết cứng ở file khác.
Muốn sửa file này: ghi vào sheet "Quy ước" trước để cả nhóm biết.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---------- Dữ liệu ----------
DATA_RAW = ROOT / "data" / "raw" / "dataset.csv"            # T1 đưa lên repo (file Kaggle, đổi tên)
TRAIN_CSV = ROOT / "data" / "processed" / "train.csv"       # M1
TEST_CSV = ROOT / "data" / "processed" / "test.csv"         # M1
DEMO_BATCH_CSV = ROOT / "data" / "demo" / "demo_batch.csv"  # D4, file mẫu cho tính năng 6

TARGET_COL = "Target"         # sau khi gộp: 1 = Bỏ học, 0 = Đang học / Đã tốt nghiệp
TARGET_POSITIVE = "Dropout"   # giá trị gốc được gộp thành 1
ID_COL = "MSSV"               # chỉ có trong file upload ở tính năng 6, KHÔNG đưa vào mô hình

RANDOM_STATE = 42
TEST_SIZE = 0.2

# ---------- Mô hình ----------
# Mỗi file .joblib là MỘT Pipeline sklearn gồm 2 bước tên "preprocessor" và "model".
MODELS_DIR = ROOT / "models"
MODEL_FILES = {
    "dummy": MODELS_DIR / "dummy.joblib",      # L1: mô hình giả để nhóm app làm trước
    "lr": MODELS_DIR / "lr.joblib",            # M2
    "rf": MODELS_DIR / "rf.joblib",            # M3
    "xgb": MODELS_DIR / "xgb.joblib",          # M3
    "best": MODELS_DIR / "best_model.joblib",  # M6 (bản chốt)
}
MODEL_DISPLAY_NAMES = {"lr": "Logistic Regression", "rf": "Random Forest", "xgb": "XGBoost"}

# ---------- Kết quả (lõi xuất ra, app chỉ đọc) ----------
RESULTS_DIR = ROOT / "results"
METRICS_JSON = RESULTS_DIR / "metrics.json"                           # L1 giả · L5/M6 thật · tính năng 2
TEST_PREDICTIONS_CSV = RESULTS_DIR / "test_predictions.csv"           # L1 giả · L5/M6 thật · tính năng 2, 3
FEATURE_IMPORTANCE_CSV = RESULTS_DIR / "feature_importance.csv"       # L1 giả · L5/M6 thật · tính năng 7
IMBALANCE_EXPERIMENT_CSV = RESULTS_DIR / "imbalance_experiment.csv"   # M4 · tính năng 2 (mục mất cân bằng)
FIGURES_DIR = RESULTS_DIR / "figures"

# ---------- Ngưỡng ----------
DEFAULT_DECISION_THRESHOLD = 0.5   # ngưỡng mặc định để tính metrics.json
RISK_LOW_MAX = 0.30                # p < 0.30          -> Thấp
RISK_MEDIUM_MAX = 0.60             # 0.30 <= p < 0.60  -> Trung bình, p >= 0.60 -> Cao

# ---------- Chọn mô hình ----------
# M5 (tinh chỉnh) và M6 (chọn mô hình) tối ưu chỉ số này. "f2" = F-beta với beta = 2: recall nặng gấp đôi precision
# -> ưu tiên không bỏ sót SV có nguy cơ, nhưng vẫn phạt mô hình cảnh báo tràn lan. Khớp sheet Quy ước.
# Ngưỡng quyết định vẫn chỉnh thêm được ở trang 3 (tính năng 3).
SELECTION_METRIC = "f2"
F_BETA = 2
