"""
Tạo mô hình giả và file kết quả giả đúng định dạng quy ước,
để nhóm app (Tiến, Dũng, Vũ) làm giao diện ngay từ Ngày 1 mà không phải chờ mô hình thật.

Phụ trách : Linh
Việc      : L1 (Ngày 1) chạy script, kiểm tra 4 file sinh ra, đẩy lên repo
Tiên quyết: T1 (repo có data/raw/dataset.csv)
Mở khóa   : L2, T3, D3, V2, V4
Chạy      : python scripts/make_dummy_artifacts.py   (ở thư mục gốc dự án)
Sinh ra   : models/dummy.joblib   (StandardScaler + LogisticRegression thô, nhận DataFrame cột gốc)
            results/metrics.json, results/test_predictions.csv, results/feature_importance.csv

Số liệu trong results/ là NGẪU NHIÊN, chỉ để dựng giao diện. train.py (M6) sẽ ghi đè bằng số thật.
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
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,  # noqa: E402
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src import config  # noqa: E402
from src.preprocessor import BINARY_COLS, NUMERIC_COLS, ONE_HOT_COLS, ORDINAL_COLS  # noqa: E402

N_TEST, N_POS = 885, 284   # cỡ tập test giả định, chỉ để dựng giao diện


def load_raw_or_none() -> pd.DataFrame | None:
    # T1 hiện đưa file lên với tên raw_dataset.csv; config quy ước tên dataset.csv.
    # Hỗ trợ cả hai tên trong phạm vi script của Linh, không sửa src/config.py của Mạnh.
    source = config.DATA_RAW
    if not source.exists():
        alternative = source.with_name("raw_dataset.csv")
        if alternative.exists():
            source = alternative
        else:
            return None

    df = pd.read_csv(source, sep=None, engine="python")
    df.columns = df.columns.str.replace("^\\ufeff", "", regex=True).str.strip()
    return df


def make_dummy_model(df: pd.DataFrame) -> None:
    """Mọi cột trong dataset đều là số (kể cả cột mã), nên chuẩn hóa thẳng rồi chạy LR."""
    X = df.drop(columns=config.TARGET_COL)
    y = (df[config.TARGET_COL] == config.TARGET_POSITIVE).astype(int)
    pipe = Pipeline([
        ("preprocessor", StandardScaler()),
        ("model", LogisticRegression(class_weight="balanced", max_iter=2000)),
    ])
    pipe.fit(X, y)
    joblib.dump(pipe, config.MODEL_FILES["dummy"])


def fake_probas(rng: np.random.Generator, y: np.ndarray, strength: float) -> np.ndarray:
    logits = np.where(y == 1, strength, -strength) + rng.normal(0, 1.3, len(y))
    return 1 / (1 + np.exp(-logits))


def make_fake_results(rng: np.random.Generator, feature_names: list[str]) -> None:
    y = np.zeros(N_TEST, dtype=int)
    y[:N_POS] = 1
    rng.shuffle(y)
    probas = {"lr": fake_probas(rng, y, 1.4), "rf": fake_probas(rng, y, 1.6), "xgb": fake_probas(rng, y, 1.8)}

    preds = pd.DataFrame({"y_true": y, **{f"proba_{k}": v.round(4) for k, v in probas.items()}})
    preds.to_csv(config.TEST_PREDICTIONS_CSV, index=False)

    metrics = {}
    for name, p in probas.items():
        pred = (p >= config.DEFAULT_DECISION_THRESHOLD).astype(int)
        metrics[name] = {
            "recall": round(float(recall_score(y, pred)), 4),
            "precision": round(float(precision_score(y, pred)), 4),
            "f1": round(float(f1_score(y, pred)), 4),
            "roc_auc": round(float(roc_auc_score(y, p)), 4),
            "pr_auc": round(float(average_precision_score(y, p)), 4),
            "confusion_matrix": confusion_matrix(y, pred).tolist(),   # [[TN, FP], [FN, TP]]
        }
    config.METRICS_JSON.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    n = len(feature_names)
    rf_imp = rng.dirichlet(np.full(n, 0.5))
    shap_imp = rf_imp * rng.uniform(0.6, 1.4, n)
    table = pd.DataFrame({
        "feature": feature_names,
        "rf_importance": rf_imp.round(4),
        "shap_mean_abs": (shap_imp / shap_imp.sum()).round(4),
        "lr_coef": rng.normal(0, 0.8, n).round(4),
    }).sort_values("rf_importance", ascending=False)
    table.to_csv(config.FEATURE_IMPORTANCE_CSV, index=False)


def main() -> None:
    rng = np.random.default_rng(config.RANDOM_STATE)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_raw_or_none()
    if df is None:
        print("Chưa có data/raw/dataset.csv -> bỏ qua dummy.joblib, chỉ tạo file kết quả giả.")
        feature_names = ONE_HOT_COLS + ORDINAL_COLS + BINARY_COLS + NUMERIC_COLS
    else:
        make_dummy_model(df)
        feature_names = [c for c in df.columns if c != config.TARGET_COL]
        print("Đã tạo models/dummy.joblib")

    make_fake_results(rng, feature_names)
    print("Đã tạo results/metrics.json, results/test_predictions.csv, results/feature_importance.csv (số liệu giả)")


if __name__ == "__main__":
    main()
