"""Giai đoạn 5 (lệnh train): chọn số cây bằng OOB, đánh giá GroupKFold, so với entropy thuần."""

import os

from .config import cfg
from .data_loader import load_labeled_data


def stage5_train():
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    from sklearn.utils.class_weight import compute_class_weight

    from sklearn.metrics import average_precision_score

    if not os.path.exists(cfg.LABELED_CSV):
        print(f"[LỖI] Thiếu {cfg.LABELED_CSV}. Chạy generate-labels trước.")
        return

    df, X, y, groups, feature_cols = load_labeled_data()
    base_rate = y.mean()  # PR-AUC của một mô hình "đoán ngẫu nhiên" bằng đúng tỉ lệ này

    print(f"=== Dữ liệu huấn luyện: {len(y)} mẫu, {base_rate:.1%} nhãn dương, "
          f"{len(set(groups))} repo ===")

    print("\n=== Bước 1: Tìm số cây bằng đường cong OOB error ===")
    candidate_n_trees = [n for n in [25, 50, 100, 150, 200, 300, 500] if n <= len(y) * 3]
    classes = np.unique(y)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    class_weight_dict = dict(zip(classes, weights))

    rf = RandomForestClassifier(warm_start=True, oob_score=True, n_estimators=0,
                                 class_weight=class_weight_dict, max_depth=cfg.RF_MAX_DEPTH,
                                 min_samples_leaf=cfg.RF_MIN_SAMPLES_LEAF, random_state=42)
    oob_results = []
    for n in candidate_n_trees:
        rf.n_estimators = n
        rf.fit(X, y)
        oob_results.append((n, 1 - rf.oob_score_))
        print(f"  n_estimators={n:4d}  OOB error={oob_results[-1][1]:.4f}")

    best_err = min(err for _, err in oob_results)
    suggested_n = next(n for n, err in oob_results if err <= best_err * 1.005)
    # SỬA (data snooping + không ổn định): đường cong OOB dao động nhiều giữa các lần chạy dữ liệu
    # (đã gặp đề xuất 500, 150 và 25 trên ba bộ dữ liệu khác nhau), và chọn số cây trên TOÀN BỘ
    # dữ liệu rồi đánh giá chéo trên chính dữ liệu đó là dạng snooping. Nên cố định số cây cho mọi
    # lệnh (cfg.FINAL_N_ESTIMATORS = 200); đường cong OOB chỉ in ra để tham khảo.
    plateau_n = cfg.FINAL_N_ESTIMATORS
    print(f"  -> Gợi ý theo OOB = {suggested_n} (chỉ để tham khảo); dùng cố định n_estimators = {plateau_n}")

    print(f"\n=== Bước 2: GroupKFold theo repo (n_estimators={plateau_n}) ===")
    n_splits = min(5, len(set(groups)))
    gkf = GroupKFold(n_splits=n_splits)
    train_scores, val_scores = [], []
    train_pr_scores, val_pr_scores = [], []
    for train_idx, val_idx in gkf.split(X, y, groups):
        # SỬA LỖI nhỏ đã bắt được qua review: tính class_weight RIÊNG cho
        # từng fold, chỉ từ y[train_idx] -- bản trước dùng chung
        # class_weight_dict tính trên TOÀN BỘ dữ liệu (gồm cả fold
        # validation), một dạng rò rỉ nhẹ (tỉ lệ lớp của tập validation
        # góp phần vào trọng số áp dụng lên chính nó).
        fold_classes = np.unique(y[train_idx])
        fold_weights = compute_class_weight(class_weight="balanced", classes=fold_classes, y=y[train_idx])
        fold_class_weight_dict = dict(zip(fold_classes, fold_weights))
        rf_fold = RandomForestClassifier(n_estimators=plateau_n, max_depth=cfg.RF_MAX_DEPTH, min_samples_leaf=cfg.RF_MIN_SAMPLES_LEAF,
                                          class_weight=fold_class_weight_dict, random_state=42)
        rf_fold.fit(X[train_idx], y[train_idx])
        train_proba = rf_fold.predict_proba(X[train_idx])[:, 1]
        val_proba = rf_fold.predict_proba(X[val_idx])[:, 1]
        train_scores.append(roc_auc_score(y[train_idx], train_proba))
        val_scores.append(roc_auc_score(y[val_idx], val_proba))
        train_pr_scores.append(average_precision_score(y[train_idx], train_proba))
        val_pr_scores.append(average_precision_score(y[val_idx], val_proba))

    print(f"  Train ROC-AUC: {np.mean(train_scores):.3f}  |  Val ROC-AUC: {np.mean(val_scores):.3f}")
    print(f"  Train PR-AUC:  {np.mean(train_pr_scores):.3f}  |  Val PR-AUC:  {np.mean(val_pr_scores):.3f}  "
          f"(PR-AUC của mô hình đoán ngẫu nhiên ở tỉ lệ nhãn dương {base_rate:.1%} là ~{base_rate:.3f} -- "
          f"dùng làm mốc so sánh, vì PR-AUC thô không có ý nghĩa tuyệt đối như ROC-AUC)")
    gap = np.mean(train_scores) - np.mean(val_scores)
    print(f"  Khoảng cách train-val (ROC-AUC): {gap:.3f}",
          "-> CẢNH BÁO overfitting" if gap > 0.15 else "-> hợp lý")

    print("\n=== Baseline: entropy thuần (so sánh công bằng nhất) ===")
    # SỬA LỖI đã bắt được qua review tổng quan: bản trước tính AUC trên
    # entropy ĐÃ QUA NGƯỠNG (0/1), làm mất thông tin và đánh giá entropy
    # không công bằng so với ML (dùng xác suất liên tục). Sửa: dùng chính
    # giá trị entropy liên tục làm "điểm số" để tính AUC, đúng cách so
    # sánh ROC-AUC/PR-AUC (không phụ thuộc một ngưỡng cụ thể).
    entropy_continuous = df["entropy"].values
    entropy_roc_auc = roc_auc_score(y, entropy_continuous)
    entropy_pr_auc = average_precision_score(y, entropy_continuous)
    print(f"  Entropy-only ROC-AUC: {entropy_roc_auc:.3f}  (so với ML Val ROC-AUC: {np.mean(val_scores):.3f})")
    print(f"  Entropy-only PR-AUC:  {entropy_pr_auc:.3f}  (so với ML Val PR-AUC:  {np.mean(val_pr_scores):.3f})")

    rf_final = RandomForestClassifier(n_estimators=plateau_n, max_depth=cfg.RF_MAX_DEPTH, min_samples_leaf=cfg.RF_MIN_SAMPLES_LEAF,
                                       class_weight=class_weight_dict, random_state=42)
    rf_final.fit(X, y)
    print("\n=== Feature importances (Gini) ===")
    for name, imp in sorted(zip(feature_cols, rf_final.feature_importances_), key=lambda x: -x[1]):
        print(f"  {name:16s} {imp:.3f}")
