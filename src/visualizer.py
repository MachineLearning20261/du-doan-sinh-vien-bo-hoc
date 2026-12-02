"""
Đồ thị loss và accuracy trong quá trình huấn luyện (train so với validation) cho LR, RF, XGBoost.

Phụ trách : Mạnh
Chạy      : python -m src.visualizer            (cả 3 mô hình, ở thư mục gốc dự án, cần đã chạy M1)
            python -m src.visualizer lr xgb     (chỉ vẽ những mô hình ghi ra)
Sinh ra   : results/figures/training_<model>.png
            results/figures/training_history_<model>.csv (số liệu để vẽ lại / đưa vào báo cáo)

3 mô hình không huấn luyện theo epoch như mạng nơ-ron, nên mỗi mô hình có "trục huấn luyện" riêng:
- lr  : số vòng lặp bộ tối ưu lbfgs (huấn luyện lại với max_iter tăng dần, dừng khi đã hội tụ)
- rf  : số cây (warm_start: mỗi lần trồng thêm cây, không trồng lại từ đầu)
- xgb : số vòng boosting (XGBoost tự ghi loss sau mỗi vòng, gần với epoch nhất)

Validation = 20% tách ra TỪ TẬP TRAIN (phân tầng, random_state = 42). Tập test KHÔNG được dùng ở đây.
Loss = log loss (binary cross-entropy). Accuracy tính tại ngưỡng 0.5.
Lưu ý: dữ liệu mất cân bằng (32% Bỏ học), accuracy dễ đẹp hơn thực tế -> báo cáo kèm recall / F1 ở L2.
Đồ thị dùng cấu hình trong trainer.build_pipeline (hiện là tham số mặc định, chưa tinh chỉnh ở M5).
"""
from __future__ import annotations

import sys
import warnings

import matplotlib

matplotlib.use("Agg")   # vẽ ra file, không cần màn hình
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.metrics import accuracy_score, log_loss  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.utils.class_weight import compute_class_weight  # noqa: E402

from src import config  # noqa: E402
from src.trainer import MODEL_NAMES, ModelTrainer  # noqa: E402

# Màu: bảng categorical đã kiểm tra mù màu (slot 1 xanh, slot 2 cam). Validation thêm nét đứt + nhãn trực tiếp.
COLOR_TRAIN = "#257de0"
COLOR_VAL = "#f47230"
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e6"

LR_MAX_ITERS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150, 200]
RF_N_TREES = [5, 10, 15, 20, 30, 50, 75, 100, 150, 200, 250, 300]   # 1–2 cây cho xác suất 0/1, loss vọt cao, bỏ qua

X_LABELS = {"lr": "Số vòng lặp tối ưu (lbfgs)", "rf": "Số cây", "xgb": "Số vòng boosting"}
LOG_X = {"lr": True, "rf": True, "xgb": False}   # lr, rf: thay đổi lớn nằm ở vài bước đầu -> trục log


def _split_validation(X: pd.DataFrame, y: pd.Series):
    """Tách 20% tập train làm validation, phân tầng theo nhãn."""
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=config.RANDOM_STATE)


def _metrics(model, Xt_fit, y_fit, Xt_val, y_val) -> dict:
    p_fit = model.predict_proba(Xt_fit)[:, 1]
    p_val = model.predict_proba(Xt_val)[:, 1]
    return {
        "train_loss": log_loss(y_fit, p_fit),
        "val_loss": log_loss(y_val, p_val),
        "train_acc": accuracy_score(y_fit, p_fit >= 0.5),
        "val_acc": accuracy_score(y_val, p_val >= 0.5),
    }


def _prepare(name: str, X: pd.DataFrame, y: pd.Series, trainer: ModelTrainer | None):
    """Tách validation, lấy đúng Pipeline của trainer.py, fit bộ tiền xử lý CHỈ trên phần fit (80% train)."""
    trainer = trainer or ModelTrainer()
    X_fit, X_val, y_fit, y_val = _split_validation(X, y)
    pipe = trainer.build_pipeline(name, y_train=y_fit)
    pre = pipe.named_steps["preprocessor"].fit(X_fit, y_fit)
    return pipe.named_steps["model"], pre.transform(X_fit), y_fit, pre.transform(X_val), y_val


def lr_training_history(X: pd.DataFrame, y: pd.Series, trainer: ModelTrainer | None = None) -> pd.DataFrame:
    """LR: huấn luyện lại với max_iter tăng dần (lbfgs tất định nên đây là trạng thái sau đúng k vòng)."""
    base, Xt_fit, y_fit, Xt_val, y_val = _prepare("lr", X, y, trainer)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)   # max_iter nhỏ chắc chắn chưa hội tụ, cố ý
        for it in LR_MAX_ITERS:
            model = clone(base).set_params(max_iter=it).fit(Xt_fit, y_fit)
            rows.append({"step": it, **_metrics(model, Xt_fit, y_fit, Xt_val, y_val)})
            if model.n_iter_[0] < it:   # đã hội tụ, thêm vòng không đổi gì
                break
    return pd.DataFrame(rows)


def rf_training_history(X: pd.DataFrame, y: pd.Series, trainer: ModelTrainer | None = None) -> pd.DataFrame:
    """RF: warm_start, mỗi mốc chỉ trồng thêm cây cho tới đủ số cây của mốc đó."""
    base, Xt_fit, y_fit, Xt_val, y_val = _prepare("rf", X, y, trainer)
    model = clone(base).set_params(warm_start=True)
    if model.class_weight == "balanced":
        # sklearn khuyên tính sẵn trọng số khi dùng warm_start (kết quả như "balanced" vì dữ liệu không đổi)
        w = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_fit)
        model.set_params(class_weight={0: w[0], 1: w[1]})
    rows = []
    for n in RF_N_TREES:
        model.set_params(n_estimators=n).fit(Xt_fit, y_fit)
        rows.append({"step": n, **_metrics(model, Xt_fit, y_fit, Xt_val, y_val)})
    return pd.DataFrame(rows)


def xgb_training_history(X: pd.DataFrame, y: pd.Series, trainer: ModelTrainer | None = None) -> pd.DataFrame:
    """XGBoost: huấn luyện 1 lần, tự ghi log loss và error sau mỗi vòng cho từng tập trong eval_set."""
    base, Xt_fit, y_fit, Xt_val, y_val = _prepare("xgb", X, y, trainer)
    model = clone(base).set_params(eval_metric=["logloss", "error"])
    model.fit(Xt_fit, y_fit, eval_set=[(Xt_fit, y_fit), (Xt_val, y_val)], verbose=False)
    res = model.evals_result()
    tr, va = res["validation_0"], res["validation_1"]   # 0 = phần fit, 1 = validation
    return pd.DataFrame({
        "step": np.arange(1, len(tr["logloss"]) + 1),
        "train_loss": tr["logloss"], "val_loss": va["logloss"],
        "train_acc": 1 - np.array(tr["error"]), "val_acc": 1 - np.array(va["error"]),
    })


HISTORY_FUNCS = {"lr": lr_training_history, "rf": rf_training_history, "xgb": xgb_training_history}


def training_history(name: str, X: pd.DataFrame, y: pd.Series, trainer: ModelTrainer | None = None) -> pd.DataFrame:
    """Trả về DataFrame cột: step, train_loss, val_loss, train_acc, val_acc cho mô hình `name`."""
    if name not in HISTORY_FUNCS:
        raise ValueError(f"Không biết mô hình '{name}'. Chọn một trong {MODEL_NAMES}")
    return HISTORY_FUNCS[name](X, y, trainer)


# ---------------------------------------------------------------- Vẽ (chỉ là trình bày)

def _panel(ax, df: pd.DataFrame, col_train: str, col_val: str, title: str, xlabel: str, log_x: bool, fmt: str) -> None:
    ax.plot(df["step"], df[col_train], color=COLOR_TRAIN, lw=2, label="Train")
    ax.plot(df["step"], df[col_val], color=COLOR_VAL, lw=2, ls="--", label="Validation")
    # Nhãn trực tiếp ở điểm cuối (chữ màu chữ, không dùng màu đường); đẩy 2 nhãn ra xa nếu quá gần
    last = df.iloc[-1]
    lo, hi = ax.get_ylim()
    gap = (last[col_val] - last[col_train]) / (hi - lo)
    nudge = 0 if abs(gap) >= 0.07 else (0.07 - abs(gap)) / 2 * 300
    sign = 1 if gap >= 0 else -1
    for col, name, dy in [(col_train, "Train", -sign * nudge), (col_val, "Validation", sign * nudge)]:
        ax.annotate(f"{name} {last[col]:{fmt}}", xy=(last["step"], last[col]), xytext=(6, dy),
                    textcoords="offset points", va="center", fontsize=9, color=TEXT)
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, fontweight="bold")
    ax.set_xlabel(xlabel, color=TEXT_MUTED)
    if log_x:
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_MUTED)
    ax.margins(x=0.02)


def plot_history(df: pd.DataFrame, name: str, path) -> None:
    """Vẽ 2 ô cạnh nhau (Loss | Accuracy), mỗi ô có đường Train và Validation."""
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.5))
    _panel(ax_loss, df, "train_loss", "val_loss", "Loss (log loss)", X_LABELS[name], LOG_X[name], ".3f")
    _panel(ax_acc, df, "train_acc", "val_acc", "Accuracy", X_LABELS[name], LOG_X[name], ".1%")
    ax_acc.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=None))
    handles, labels = ax_loss.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, ncol=2, labelcolor=TEXT)
    fig.suptitle(f"Quá trình huấn luyện · {config.MODEL_DISPLAY_NAMES[name]}",
                 x=0.01, ha="left", fontsize=14, color=TEXT, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 0.94, 0.93))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main(names=MODEL_NAMES) -> None:
    from src.data_loader import DataLoader

    train_df, _ = DataLoader().load_split()   # chỉ dùng tập train
    X, y = train_df.drop(columns=config.TARGET_COL), train_df[config.TARGET_COL]
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    trainer = ModelTrainer()

    for name in names:
        df = training_history(name, X, y, trainer)
        df.to_csv(config.FIGURES_DIR / f"training_history_{name}.csv", index=False)
        out = config.FIGURES_DIR / f"training_{name}.png"
        plot_history(df, name, out)
        best = df.loc[df["val_loss"].idxmin()]
        print(f"{config.MODEL_DISPLAY_NAMES[name]:<20} val_loss thấp nhất {best['val_loss']:.4f} tại bước "
              f"{int(best['step']):>3} · val_loss cuối {df['val_loss'].iloc[-1]:.4f} · "
              f"val_acc cuối {df['val_acc'].iloc[-1]:.2%} -> {out.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or MODEL_NAMES)
