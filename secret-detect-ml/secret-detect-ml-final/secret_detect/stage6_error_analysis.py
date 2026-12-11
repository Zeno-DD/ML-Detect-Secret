"""Giai đoạn 6 (lệnh error-analysis): phân tích lỗi định tính."""

import os

from .config import cfg
from .data_loader import load_labeled_data


# ================================================================================
# GIAI ĐOẠN 6: Phân tích lỗi — case ML đúng/entropy sai và ngược lại
# ================================================================================
def stage6_error_analysis(n_examples=10, seed=42):
    """
    Lấy case cụ thể ML đúng mà entropy-only sai, và ngược lại, kèm đặc
    trưng để giải thích TẠI SAO -- phần biến con số AUC/F1 thành hiểu
    biết cụ thể cho báo cáo.

    QUAN TRỌNG: dùng dự đoán OUT-OF-FOLD (StratifiedGroupKFold) cho ML,
    KHÔNG dùng dự đoán trên chính dữ liệu đã huấn luyện nó -- nếu không,
    "case ML đúng" chỉ là mô hình nhớ lại dữ liệu đã thấy, không phải
    bằng chứng về khả năng khái quát hóa thật (đúng tinh thần toàn bộ dự
    án: luôn đánh giá trên dữ liệu mô hình CHƯA từng thấy).
    """
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.utils.class_weight import compute_class_weight

    if not os.path.exists(cfg.LABELED_CSV):
        print(f"[LỖI] Thiếu {cfg.LABELED_CSV}. Chạy generate-labels trước.")
        return

    df, X, y, groups, feature_cols = load_labeled_data()
    n_splits = min(5, len(set(groups)))
    if n_splits < 2:
        print(f"[LỖI] Chỉ có {len(set(groups))} repo -- cần ít nhất 2 để chia fold.")
        return

    entropy_col_idx = feature_cols.index("entropy")
    ml_proba_oof = np.zeros(len(y))

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train_idx, val_idx in sgkf.split(X, y, groups):
        classes = np.unique(y[train_idx])
        weights = compute_class_weight(class_weight="balanced", classes=classes, y=y[train_idx])
        cwd = dict(zip(classes, weights))
        rf = RandomForestClassifier(n_estimators=200, max_depth=cfg.RF_MAX_DEPTH, min_samples_leaf=cfg.RF_MIN_SAMPLES_LEAF,
                                     class_weight=cwd, random_state=seed)
        rf.fit(X[train_idx], y[train_idx])
        ml_proba_oof[val_idx] = rf.predict_proba(X[val_idx])[:, 1]

    df = df.copy()
    df["ml_proba"] = ml_proba_oof
    df["ml_pred"] = (ml_proba_oof >= 0.5).astype(int)
    df["entropy_pred"] = (X[:, entropy_col_idx] >= cfg.ENTROPY_THRESHOLD_BASE64).astype(int)
    df["y_true"] = y

    ml_right_entropy_wrong = df[(df["ml_pred"] == df["y_true"]) & (df["entropy_pred"] != df["y_true"])]
    entropy_right_ml_wrong = df[(df["entropy_pred"] == df["y_true"]) & (df["ml_pred"] != df["y_true"])]
    both_wrong = df[(df["ml_pred"] != df["y_true"]) & (df["entropy_pred"] != df["y_true"])]

    def _print_cases(title, subset, n):
        print(f"\n=== {title} (tổng {len(subset)}, hiện {min(n, len(subset))}) ===")
        if len(subset) == 0:
            print("  (không có case nào)")
            return
        sample = subset.sample(n=min(n, len(subset)), random_state=seed)
        for _, row in sample.iterrows():
            label_str = "SECRET THẬT" if row["y_true"] == 1 else "không phải secret"
            print(f"  [{row['repo']}] {row['varname']} = {row['value_redacted']}")
            print(f"    nhãn thật: {label_str} | entropy={row['entropy']:.2f} | "
                  f"length={row['length']:.0f} | varname_hint={row['varname_hint']} | "
                  f"is_test_file={row['is_test_file']} | "
                  f"is_known_placeholder_hash={row['is_known_placeholder_hash']}")
            ml_correct = "ĐÚNG" if int(row["ml_proba"] >= 0.5) == row["y_true"] else "SAI"
            entropy_correct = "ĐÚNG" if row["entropy_pred"] == row["y_true"] else "SAI"
            print(f"    ML: xác suất secret={row['ml_proba']:.2f} ({ml_correct})  |  "
                  f"Entropy-only: dự đoán={'secret' if row['entropy_pred'] == 1 else 'không phải'} "
                  f"({entropy_correct})")

    print("=== Giai đoạn 6: Phân tích lỗi (dự đoán OUT-OF-FOLD, không tự huấn luyện rồi tự đoán) ===")
    print(f"Tổng {len(df)} mẫu  |  ML đúng {(df['ml_pred'] == df['y_true']).mean():.1%}  |  "
          f"Entropy-only đúng {(df['entropy_pred'] == df['y_true']).mean():.1%}")

    _print_cases("CASE ML ĐÚNG, ENTROPY-ONLY SAI", ml_right_entropy_wrong, n_examples)
    _print_cases("CASE ENTROPY-ONLY ĐÚNG, ML SAI", entropy_right_ml_wrong, n_examples)
    _print_cases("CẢ HAI ĐỀU SAI (giới hạn chung của cả hai phương pháp)", both_wrong, min(5, n_examples))

    n_both_right = len(df) - len(ml_right_entropy_wrong) - len(entropy_right_ml_wrong) - len(both_wrong)
    print("\n=== Tóm tắt số lượng (dùng cho bảng trong báo cáo) ===")
    print(f"  Cả hai đều đúng:            {n_both_right}")
    print(f"  ML đúng, Entropy-only sai:  {len(ml_right_entropy_wrong)}")
    print(f"  Entropy-only đúng, ML sai:  {len(entropy_right_ml_wrong)}")
    print(f"  Cả hai đều sai:             {len(both_wrong)}")
