"""
Đồ thị loss và accuracy trong quá trình huấn luyện Logistic Regression (train so với validation).

Phụ trách : Mạnh
Chạy      : python -m src.visualizer   (ở thư mục gốc dự án, cần đã chạy M1)
Sinh ra   : results/figures/training_lr.png
            results/figures/training_history_lr.csv (số liệu để vẽ lại / đưa vào báo cáo)

LR không huấn luyện theo epoch như mạng nơ-ron. Trục x ở đây là số vòng lặp của bộ tối ưu lbfgs:
huấn luyện lại với max_iter = 1, 2, 3, ... và đo loss / accuracy sau mỗi lần, dừng khi đã hội tụ.

Validation = 20% tách ra TỪ TẬP TRAIN (phân tầng, random_state = 42). Tập test KHÔNG được dùng ở đây.
Loss = log loss (binary cross-entropy). Accuracy tính tại ngưỡng 0.5.
Lưu ý: dữ liệu mất cân bằng (32% Bỏ học), accuracy dễ đẹp hơn thực tế -> báo cáo kèm recall / F1 ở L2.
"""
from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")   # vẽ ra file, không cần màn hình
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.metrics import accuracy_score, log_loss  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from src import config  # noqa: E402
from src.trainer import ModelTrainer  # noqa: E402

# Màu: bảng categorical đã kiểm tra mù màu (slot 1 xanh, slot 2 cam). Validation thêm nét đứt + nhãn trực tiếp.
COLOR_TRAIN = "#257de0"
COLOR_VAL = "#f47230"
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e6"

LR_MAX_ITERS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150, 200]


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


def lr_training_history(X: pd.DataFrame, y: pd.Series, trainer: ModelTrainer | None = None) -> pd.DataFrame:
    """Trả về DataFrame cột: step (số vòng lặp), train_loss, val_loss, train_acc, val_acc.

    Dùng đúng Pipeline LR của trainer.py. Bộ tiền xử lý chỉ fit trên phần fit (80% train)
    rồi áp dụng cho validation, giống hệt trong Pipeline.
    """
    trainer = trainer or ModelTrainer()
    X_fit, X_val, y_fit, y_val = _split_validation(X, y)
    pipe = trainer.build_pipeline("lr", y_train=y_fit)
    pre = pipe.named_steps["preprocessor"].fit(X_fit, y_fit)
    Xt_fit, Xt_val = pre.transform(X_fit), pre.transform(X_val)
    base = pipe.named_steps["model"]

    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)   # max_iter nhỏ chắc chắn chưa hội tụ, cố ý
        for it in LR_MAX_ITERS:
            model = clone(base).set_params(max_iter=it).fit(Xt_fit, y_fit)
            rows.append({"step": it, **_metrics(model, Xt_fit, y_fit, Xt_val, y_val)})
            if model.n_iter_[0] < it:   # đã hội tụ, thêm vòng không đổi gì
                break
    return pd.DataFrame(rows)


def _panel(ax, df: pd.DataFrame, col_train: str, col_val: str, title: str, fmt: str) -> None:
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
    ax.set_xlabel("Số vòng lặp tối ưu (lbfgs)", color=TEXT_MUTED)
    ax.set_xscale("log")   # thay đổi lớn nằm ở vài vòng đầu
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_MUTED)
    ax.margins(x=0.02)


def plot_history(df: pd.DataFrame, path) -> None:
    """Vẽ 2 ô cạnh nhau (Loss | Accuracy), mỗi ô có đường Train và Validation."""
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.5))
    _panel(ax_loss, df, "train_loss", "val_loss", "Loss (log loss)", ".3f")
    _panel(ax_acc, df, "train_acc", "val_acc", "Accuracy", ".1%")
    ax_acc.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=None))
    handles, labels = ax_loss.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, ncol=2, labelcolor=TEXT)
    fig.suptitle(f"Quá trình huấn luyện · {config.MODEL_DISPLAY_NAMES['lr']}",
                 x=0.01, ha="left", fontsize=14, color=TEXT, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 0.94, 0.93))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main() -> None:
    from src.data_loader import DataLoader

    train_df, _ = DataLoader().load_split()   # chỉ dùng tập train
    X, y = train_df.drop(columns=config.TARGET_COL), train_df[config.TARGET_COL]
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = lr_training_history(X, y)
    df.to_csv(config.FIGURES_DIR / "training_history_lr.csv", index=False)
    out = config.FIGURES_DIR / "training_lr.png"
    plot_history(df, out)

    best = df.loc[df["val_loss"].idxmin()]
    print(f"Logistic Regression: đã hội tụ trước mốc {int(df['step'].iloc[-1])} vòng · val_loss thấp nhất "
          f"{best['val_loss']:.4f} tại vòng {int(best['step'])} · val_acc cuối {df['val_acc'].iloc[-1]:.2%}")
    print(f"Đã lưu {out.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
