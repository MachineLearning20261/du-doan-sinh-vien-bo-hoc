"""
Huấn luyện, thí nghiệm mất cân bằng, tinh chỉnh và chọn mô hình.
3 mô hình: Logistic Regression (baseline), Random Forest, XGBoost.

Phụ trách : Mạnh
Việc      : M2 LR baseline (Ngày 1) · M3 RF, XGB (Ngày 2) · M4 thí nghiệm mất cân bằng (Ngày 2)
            M5 tinh chỉnh (Ngày 3) · M6 chọn mô hình (Ngày 3)
Tiên quyết: M2 cần M1; M3 cần M2; M4 cần M3; M5 cần M4; M6 cần M5 và L5
Phục vụ   : Lõi · tính năng 2 (mục mất cân bằng đọc imbalance_experiment.csv)
Đầu ra    : models/lr.joblib, rf.joblib, xgb.joblib, best_model.joblib, results/imbalance_experiment.csv
            Mỗi file .joblib là MỘT Pipeline: [("preprocessor", ...), ("model", ...)]
"""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score, make_scorer
from sklearn.model_selection import ParameterGrid, RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src import config
from src.preprocessor import build_preprocessor, check_columns
from xgboost import XGBClassifier

MODEL_NAMES = ("lr", "rf", "xgb")


def selection_scorer(metric: str = config.SELECTION_METRIC):
    """Scorer cho M5, M6. sklearn không có sẵn "f2" nên tự tạo F-beta; các chỉ số khác dùng tên có sẵn."""
    if metric == "f2":
        return make_scorer(fbeta_score, beta=config.F_BETA)
    return metric   # vd "f1", "recall"

# Không gian tìm kiếm cho RandomizedSearchCV (M5). Tiền tố "model__" = bước "model" trong Pipeline.
PARAM_SPACES = {
    "lr": {"model__C": [0.01, 0.1, 1, 10]},
    "rf": {
        "model__n_estimators": [200, 400],
        "model__max_depth": [None, 10, 20],
        "model__min_samples_leaf": [1, 3, 5],
    },
    "xgb": {
        "model__n_estimators": [200, 400],
        "model__max_depth": [3, 5, 7],
        "model__learning_rate": [0.03, 0.1],
        "model__subsample": [0.8, 1.0],
    },
}


class ModelTrainer:
    """Dựng, huấn luyện, tinh chỉnh và lưu các Pipeline."""

    def __init__(self, random_state: int = config.RANDOM_STATE):
        self.random_state = random_state
        self.cv_scores: dict[str, float] = {}   # điểm CV tốt nhất của từng mô hình, dùng ở select_best()
        self.best_params: dict[str, dict] = {}  # bộ tham số tốt nhất của từng mô hình (M5)

    def build_pipeline(self, name: str, y_train: pd.Series | None = None, balancing: str = "auto") -> Pipeline:
        """Pipeline([("preprocessor", build_preprocessor()), ("model", <mô hình>)]).

        balancing:
        - "none" : không xử lý mất cân bằng
        - "auto" : lr, rf dùng class_weight="balanced"; xgb dùng scale_pos_weight = (số mẫu 0) / (số mẫu 1)
        (M2: viết cho "lr" trước · M3: thêm "rf", "xgb")
        """
        if balancing not in ("none", "auto"):
            raise ValueError(f"balancing phải là 'none' hoặc 'auto', nhận được '{balancing}'")
        if name == "lr":
            model = LogisticRegression(
                class_weight="balanced" if balancing == "auto" else None,
                max_iter=2000,
                random_state=self.random_state,
            )
        elif name == "rf":
            model = RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced" if balancing == "auto" else None,
                n_jobs=-1,
                random_state=self.random_state,
            )
        elif name == "xgb":
            spw = 1.0
            if balancing == "auto":
                if y_train is None:
                    raise ValueError("XGBoost với balancing='auto' cần y_train để tính scale_pos_weight")
                spw = float((y_train == 0).sum() / (y_train == 1).sum())   # ≈ 2.1 trên dữ liệu này
            model = XGBClassifier(
                n_estimators=300,
                learning_rate=0.1,
                max_depth=5,
                scale_pos_weight=spw,
                eval_metric="logloss",
                n_jobs=-1,
                random_state=self.random_state,
            )
        else:
            raise ValueError(f"Không biết mô hình '{name}'. Chọn một trong {MODEL_NAMES}")
        return Pipeline([("preprocessor", build_preprocessor()), ("model", model)])

    def train(self, name: str, X: pd.DataFrame, y: pd.Series) -> Pipeline:
        """Huấn luyện với tham số mặc định (bản đầu ở M2, M3)."""
        check_columns(X)
        return self.build_pipeline(name, y_train=y).fit(X, y)

    def imbalance_experiment(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """M4: so sánh có / không xử lý mất cân bằng bằng cross_validate (StratifiedKFold 5) trên tập train.

        Trả về DataFrame cột: model, balancing ("none" / "auto"), recall, precision, f1, roc_auc, pr_auc
        train.py lưu ra config.IMBALANCE_EXPERIMENT_CSV. Vũ hiển thị ở trang 2 (V5).

        - Cùng một cách chia 5 fold cho mọi cấu hình -> so sánh công bằng.
        - Mỗi fold: Pipeline (cả tiền xử lý) fit lại trên 4/5, chấm điểm trên 1/5 còn lại -> không rò rỉ.
        - Chỉ số = trung bình 5 fold, ngưỡng 0.5 cho recall / precision / f1. Lớp dương = Bỏ học (1).
        """
        check_columns(X)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        scoring = {
            "recall": "recall",
            "precision": "precision",
            "f1": "f1",
            "roc_auc": "roc_auc",
            "pr_auc": "average_precision",   # diện tích dưới đường Precision–Recall
        }
        rows = []
        for name in MODEL_NAMES:
            for balancing in ("none", "auto"):
                pipe = self.build_pipeline(name, y_train=y, balancing=balancing)
                scores = cross_validate(pipe, X, y, cv=cv, scoring=scoring, n_jobs=1)
                rows.append({
                    "model": name,
                    "balancing": balancing,
                    **{metric: round(float(scores[f"test_{metric}"].mean()), 4) for metric in scoring},
                })
        return pd.DataFrame(rows, columns=["model", "balancing", *scoring])

    def tune(self, name: str, X: pd.DataFrame, y: pd.Series, n_iter: int = 20) -> Pipeline:
        """M5: RandomizedSearchCV với PARAM_SPACES[name].

        - cv = StratifiedKFold(5, shuffle=True, random_state=self.random_state)
        - scoring = config.SELECTION_METRIC (nhóm chọn "f2": recall nặng gấp đôi precision, ghi ở sheet Quy ước)
        - Lưu best_score_ vào self.cv_scores[name], trả về best_estimator_.

        Dùng cách cân bằng đã chọn ở M4 ("auto"). Nếu không gian tham số có ít tổ hợp hơn n_iter
        (vd lr chỉ có 4 giá trị C) thì thử hết các tổ hợp. best_estimator_ đã được fit lại trên TOÀN BỘ X.
        """
        check_columns(X)
        space = PARAM_SPACES[name]
        n_candidates = min(n_iter, len(ParameterGrid(space)))
        search = RandomizedSearchCV(
            estimator=self.build_pipeline(name, y_train=y, balancing="auto"),
            param_distributions=space,
            n_iter=n_candidates,
            scoring=selection_scorer(),
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state),
            refit=True,
            random_state=self.random_state,
            n_jobs=1,
        )
        search.fit(X, y)
        self.cv_scores[name] = float(search.best_score_)
        self.best_params[name] = search.best_params_
        return search.best_estimator_

    def select_best(self) -> str:
        """M6: chọn mô hình theo self.cv_scores (điểm CV trên train, KHÔNG chọn theo tập test).

        - Điểm = best_score_ của tune() (CV F2 trung bình 5 fold), nên phải gọi tune() trước.
        - Bằng điểm thì giữ mô hình đứng trước trong MODEL_NAMES (lr -> rf -> xgb: đơn giản hơn trước).
        - In bảng xếp hạng để đối chiếu với log và báo cáo.
        """
        if not self.cv_scores:
            raise RuntimeError("Chưa có điểm CV. Gọi tune() cho các mô hình trước khi select_best().")
        ranking = sorted(self.cv_scores.items(), key=lambda kv: (-kv[1], MODEL_NAMES.index(kv[0])))
        print(f"Xếp hạng theo CV {config.SELECTION_METRIC.upper()} (trên train):")
        for rank, (name, score) in enumerate(ranking, start=1):
            print(f"  {rank}. {name:<4} {score:.4f}  {self.best_params.get(name, {})}")
        return ranking[0][0]

    @staticmethod
    def save(pipeline: Pipeline, path) -> None:
        """joblib.dump(pipeline, path). Tạo thư mục nếu chưa có."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, path)
