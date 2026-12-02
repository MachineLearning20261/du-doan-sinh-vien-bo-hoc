"""
Tạo mô hình giả và các file kết quả giả theo đúng quy ước của dự án.

Phụ trách : Linh
Việc      : L1 (Ngày 1)
Đầu vào   : data/raw/dataset.csv (hoặc raw_dataset.csv)
Đặc trưng : Chỉ sử dụng 32 cột trong src.preprocessor.FEATURE_COLS.
Đầu ra    : models/dummy.joblib và 3 file giả trong results/.

Lưu ý: Các số liệu trong results/ chỉ phục vụ dựng giao diện, không phải kết quả thực nghiệm.
train.py sẽ ghi đè bằng kết quả thật khi quy trình huấn luyện hoàn tất.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src import config  # noqa: E402
from src.preprocessor import FEATURE_COLS, check_columns  # noqa: E402

# 885 dòng tương ứng kích thước test 20% của 4.424 sinh viên.
# 284 mẫu Dropout xấp xỉ tỷ lệ lớp Dropout trong dataset, chỉ dùng tạo dữ liệu giao diện.
N_TEST, N_POSITIVE = 885, 284


def load_raw_or_none() -> pd.DataFrame | None:
    """Đọc dataset, hỗ trợ tên dataset.csv và raw_dataset.csv.

    sep=None giúp nhận diện cả dấu phẩy và dấu chấm phẩy; utf-8-sig loại BOM.
    strip() loại khoảng trắng/tab thừa trong header.
    """
    source = config.DATA_RAW
    if not source.exists():
        alternative = source.with_name("raw_dataset.csv")
        if alternative.exists():
            source = alternative
        else:
            return None

    df = pd.read_csv(source, sep=None, engine="python", encoding="utf-8-sig")
    df.columns = df.columns.astype(str).str.replace("\ufeff", "", regex=False).str.strip()
    return df


def make_dummy_model(df: pd.DataFrame) -> None:
    """Huấn luyện dummy Pipeline trên đúng 32 FEATURE_COLS, không dùng 4 cột bị loại."""
    if config.TARGET_COL not in df.columns:
        raise ValueError(f"Không tìm thấy cột nhãn '{config.TARGET_COL}' trong dataset.")

    check_columns(df)
    # Chỉ chọn 32 đặc trưng đã thống nhất trong src/preprocessor.py.
    X = df[FEATURE_COLS].copy()
    y = (df[config.TARGET_COL].astype(str).str.strip() == config.TARGET_POSITIVE).astype(int)

    if y.nunique() != 2:
        raise ValueError("Target cần có cả hai lớp sau khi quy đổi: Dropout và không Dropout.")
    if X.isna().any().any():
        raise ValueError("FEATURE_COLS có giá trị thiếu; cần kiểm tra dữ liệu trước khi tạo dummy model.")

    pipeline = Pipeline([
        ("preprocessor", StandardScaler()),
        ("model", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=config.RANDOM_STATE)),
    ])
    pipeline.fit(X, y)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, config.MODEL_FILES["dummy"])


def fake_probas(rng: np.random.Generator, y: np.ndarray, strength: float) -> np.ndarray:
    logits = np.where(y == 1, strength, -strength) + rng.normal(0, 1.3, len(y))
    return 1.0 / (1.0 + np.exp(-logits))


def make_fake_results(rng: np.random.Generator, feature_names: list[str]) -> None:
    """Tạo kết quả giả đúng schema; feature_importance chỉ gồm FEATURE_COLS."""
    y_true = np.zeros(N_TEST, dtype=int)
    y_true[:N_POSITIVE] = 1
    rng.shuffle(y_true)

    probas = {
        "lr": fake_probas(rng, y_true, 1.4),
        "rf": fake_probas(rng, y_true, 1.6),
        "xgb": fake_probas(rng, y_true, 1.8),
    }

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    predictions = pd.DataFrame({
        "y_true": y_true,
        **{f"proba_{name}": values.round(4) for name, values in probas.items()},
    })
    predictions.to_csv(config.TEST_PREDICTIONS_CSV, index=False)

    metrics: dict[str, dict] = {}
    for name, probability in probas.items():
        y_pred = (probability >= config.DEFAULT_DECISION_THRESHOLD).astype(int)
        metrics[name] = {
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_true, probability)), 4),
            "pr_auc": round(float(average_precision_score(y_true, probability)), 4),
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        }
    config.METRICS_JSON.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    n_features = len(feature_names)
    rf_importance = rng.dirichlet(np.full(n_features, 0.5))
    shap_importance = rf_importance * rng.uniform(0.6, 1.4, n_features)
    importance = pd.DataFrame({
        "feature": feature_names,
        "rf_importance": rf_importance,
        "shap_mean_abs": shap_importance / shap_importance.sum(),
        "lr_coef": rng.normal(0, 0.8, n_features),
    }).sort_values("rf_importance", ascending=False)

    # Làm tròn sau khi sắp xếp; 32 dòng tương ứng chính xác 32 FEATURE_COLS.
    importance[["rf_importance", "shap_mean_abs", "lr_coef"]] = importance[
        ["rf_importance", "shap_mean_abs", "lr_coef"]
    ].round(4)
    importance.to_csv(config.FEATURE_IMPORTANCE_CSV, index=False)


def main() -> None:
    rng = np.random.default_rng(config.RANDOM_STATE)
    df = load_raw_or_none()
    feature_names = FEATURE_COLS

    if df is None:
        print("Không tìm thấy data/raw/dataset.csv hoặc raw_dataset.csv.")
        print("Chỉ tạo 3 file kết quả giả; dummy.joblib chưa được tạo.")
    else:
        make_dummy_model(df)
        print(f"Đã tạo models/dummy.joblib với {len(FEATURE_COLS)} đặc trưng.")

    make_fake_results(rng, feature_names)
    print("Đã tạo results/metrics.json, results/test_predictions.csv và results/feature_importance.csv.")
    print(f"feature_importance.csv chứa đúng {len(feature_names)} đặc trưng từ FEATURE_COLS.")


if __name__ == "__main__":
    main()
