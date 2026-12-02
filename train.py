"""
Chạy toàn bộ quy trình huấn luyện:  python train.py   (chạy ở thư mục gốc dự án)

Phụ trách : Mạnh
Việc      : M6 (Ngày 3) chạy trọn vẹn từ đầu và chốt mô hình
Tiên quyết: M5 (tinh chỉnh xong), L5 (các hàm xuất kết quả chạy được)
Mở khóa   : L6, D5, V6, T5
Sinh ra   : data/processed/, models/*.joblib, results/*   -> app chỉ đọc các file này

Thứ tự gọi hàm đã nối sẵn. Chỉ sửa file này khi đổi chữ ký hàm, và báo người viết hàm đó.
"""
from src import config
from src.data_loader import DataLoader
from src.evaluator import Evaluator
from src.explainer import Explainer, build_feature_importance_table
from src.trainer import MODEL_NAMES, ModelTrainer


def main() -> None:
    # 1. Dữ liệu (M1)
    loader = DataLoader()
    df = loader.load_raw()
    print(loader.quick_check(df))
    print(loader.label_distribution(df))
    df = loader.binarize_target(df)
    train_df, test_df = loader.split(df)
    loader.save_split(train_df, test_df)
    X_train, y_train = train_df.drop(columns=config.TARGET_COL), train_df[config.TARGET_COL]
    X_test, y_test = test_df.drop(columns=config.TARGET_COL), test_df[config.TARGET_COL]

    # 2. Thí nghiệm có / không xử lý mất cân bằng (M4)
    trainer = ModelTrainer()
    trainer.imbalance_experiment(X_train, y_train).to_csv(config.IMBALANCE_EXPERIMENT_CSV, index=False)

    # 3. Tinh chỉnh và lưu 3 mô hình (M5)
    pipelines = {}
    for name in MODEL_NAMES:
        pipelines[name] = trainer.tune(name, X_train, y_train)
        trainer.save(pipelines[name], config.MODEL_FILES[name])

    # 4. Chọn mô hình tốt nhất theo điểm CV (M6)
    best_name = trainer.select_best()
    trainer.save(pipelines[best_name], config.MODEL_FILES["best"])
    print(f"Mô hình tốt nhất: {config.MODEL_DISPLAY_NAMES[best_name]}")

    # 5. Đánh giá trên tập test, xuất kết quả (L2, L5)
    evaluator = Evaluator()
    probas = {name: pipe.predict_proba(X_test)[:, 1] for name, pipe in pipelines.items()}
    metrics = {name: evaluator.compute_metrics(y_test, proba) for name, proba in probas.items()}
    evaluator.export_metrics(metrics)
    evaluator.export_test_predictions(y_test, probas)

    # 6. Giải thích toàn cục, xuất feature_importance.csv (L3, L5)
    background = X_train.sample(100, random_state=config.RANDOM_STATE)
    explainer = Explainer(pipelines[best_name], background)
    table = build_feature_importance_table(pipelines["rf"], pipelines["lr"], explainer.global_importance(X_test))
    table.to_csv(config.FEATURE_IMPORTANCE_CSV, index=False)
    print("Xong. Chạy app: streamlit run app/Home.py")


if __name__ == "__main__":
    main()
