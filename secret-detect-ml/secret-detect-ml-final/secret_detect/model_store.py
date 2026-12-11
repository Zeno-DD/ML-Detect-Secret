"""Huấn luyện, lưu và nạp mô hình cuối dùng cho lệnh scan."""

import os

from .config import cfg
from .data_loader import load_labeled_data


def train_final_model(seed=42):
    """Huấn luyện Random Forest trên TOÀN BỘ labeled.csv với đúng siêu tham số đã dùng ở
    các lệnh đánh giá (200 cây, độ sâu 6, tối thiểu 3 mẫu mỗi lá, trọng số lớp cân bằng).
    LƯU Ý: mô hình này chỉ để TRIỂN KHAI; mọi con số đánh giá lấy từ dự đoán out-of-fold,
    không bao giờ từ mô hình này."""
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.utils.class_weight import compute_class_weight

    df, X, y, groups, feature_cols = load_labeled_data()
    classes = np.unique(y)
    w = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    rf = RandomForestClassifier(n_estimators=cfg.FINAL_N_ESTIMATORS, max_depth=cfg.RF_MAX_DEPTH, min_samples_leaf=cfg.RF_MIN_SAMPLES_LEAF,
                                class_weight=dict(zip(classes, w)), random_state=seed)
    rf.fit(X, y)
    meta = {"feature_cols": feature_cols, "n_samples": int(len(y)), "n_positive": int(y.sum()),
            "n_repos": int(len(set(groups))), "seed": seed}
    return rf, meta


def save_model(model, meta):
    import joblib
    os.makedirs(os.path.dirname(cfg.MODEL_PATH), exist_ok=True)
    joblib.dump({"model": model, "meta": meta}, cfg.MODEL_PATH)


def load_or_train(retrain=False):
    import joblib
    if not retrain and os.path.exists(cfg.MODEL_PATH):
        blob = joblib.load(cfg.MODEL_PATH)
        return blob["model"], blob["meta"], False
    if not os.path.exists(cfg.LABELED_CSV):
        raise FileNotFoundError(f"Thiếu {cfg.LABELED_CSV}: chạy generate-labels trước để có dữ liệu huấn luyện.")
    model, meta = train_final_model()
    save_model(model, meta)
    return model, meta, True
