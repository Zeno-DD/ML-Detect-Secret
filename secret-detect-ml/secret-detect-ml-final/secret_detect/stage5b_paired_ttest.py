"""Giai đoạn 5 (lệnh paired-ttest): kiểm định t ghép cặp giữa ML và entropy thuần."""

import os

from .config import cfg
from .data_loader import load_labeled_data


# ================================================================================
# GIAI ĐOẠN 5 (tiếp): Kiểm định ý nghĩa thống kê (paired t-test)
# ================================================================================
def stage5b_paired_ttest():
    """
    So sánh ML với entropy thuần qua nhiều seed (cfg.RANDOM_SEEDS), mỗi
    seed cho ra MỘT CẶP (F1 của ML, F1 của entropy-only) đo trên ĐÚNG
    CÙNG một tập validation (StratifiedGroupKFold: vừa giữ tỉ lệ nhãn,
    vừa không để 1 repo lọt cả train lẫn validation trong cùng 1 fold).
    Dùng paired t-test (scipy.stats.ttest_rel) để trả lời: chênh lệch đó
    có ý nghĩa thống kê hay chỉ là ngẫu nhiên do cách chia dữ liệu.

    QUAN TRỌNG: nếu p-value > 0.05, kết luận TRUNG THỰC là "chưa đủ bằng
    chứng để khẳng định khác biệt" -- KHÔNG ép diễn giải có lợi, đây
    chính là điều cfg module docstring và bộ nhớ đã nhắc từ đầu dự án.
    """
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import f1_score
    from sklearn.utils.class_weight import compute_class_weight
    from scipy import stats

    if not os.path.exists(cfg.LABELED_CSV):
        print(f"[LỖI] Thiếu {cfg.LABELED_CSV}. Chạy generate-labels trước.")
        return

    df, X, y, groups, feature_cols = load_labeled_data()
    n_repos = len(set(groups))
    n_splits = min(5, n_repos)
    if n_splits < 2:
        print(f"[LỖI] Chỉ có {n_repos} repo -- cần ít nhất 2 để chia fold. "
              f"Chạy trên bộ dữ liệu đầy đủ hơn (30-40 repo).")
        return

    entropy_col_idx = feature_cols.index("entropy")

    print(f"=== Paired t-test: ML vs Entropy-only qua {len(cfg.RANDOM_SEEDS)} seed ===")
    print(f"(StratifiedGroupKFold {n_splits} fold/seed -- giữ tỉ lệ nhãn VÀ không để "
          f"1 repo vừa ở train vừa ở validation trong cùng 1 fold)\n")

    ml_f1_per_seed, entropy_f1_per_seed = [], []

    for seed in cfg.RANDOM_SEEDS:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        # Gom dự đoán out-of-fold của CẢ seed lại rồi tính F1 một lần --
        # tránh F1 dao động mạnh khi tính riêng trên từng fold nhỏ, ít
        # mẫu dương (vấn đề đã gặp với dữ liệu demo nhỏ trước đây).
        y_true_oof, y_pred_ml_oof, y_pred_entropy_oof = [], [], []

        for train_idx, val_idx in sgkf.split(X, y, groups):
            classes = np.unique(y[train_idx])
            weights = compute_class_weight(class_weight="balanced", classes=classes, y=y[train_idx])
            cwd = dict(zip(classes, weights))

            rf = RandomForestClassifier(n_estimators=200, max_depth=cfg.RF_MAX_DEPTH, min_samples_leaf=cfg.RF_MIN_SAMPLES_LEAF,
                                         class_weight=cwd, random_state=seed)
            rf.fit(X[train_idx], y[train_idx])
            ml_pred = (rf.predict_proba(X[val_idx])[:, 1] >= 0.5).astype(int)
            entropy_pred = (X[val_idx, entropy_col_idx] >= cfg.ENTROPY_THRESHOLD_BASE64).astype(int)

            y_true_oof.extend(y[val_idx])
            y_pred_ml_oof.extend(ml_pred)
            y_pred_entropy_oof.extend(entropy_pred)

        ml_f1 = f1_score(y_true_oof, y_pred_ml_oof, zero_division=0)
        entropy_f1 = f1_score(y_true_oof, y_pred_entropy_oof, zero_division=0)
        ml_f1_per_seed.append(ml_f1)
        entropy_f1_per_seed.append(entropy_f1)
        print(f"  seed={seed:5d}  ML F1={ml_f1:.3f}  Entropy-only F1={entropy_f1:.3f}  "
              f"chênh lệch={ml_f1 - entropy_f1:+.3f}")

    ml_f1_per_seed = np.array(ml_f1_per_seed)
    entropy_f1_per_seed = np.array(entropy_f1_per_seed)
    diff = ml_f1_per_seed - entropy_f1_per_seed

    print(f"\n  ML F1 trung bình:           {ml_f1_per_seed.mean():.3f} (+/- {ml_f1_per_seed.std():.3f})")
    print(f"  Entropy-only F1 trung bình: {entropy_f1_per_seed.mean():.3f} (+/- {entropy_f1_per_seed.std():.3f})")
    print(f"  Chênh lệch trung bình:      {diff.mean():+.3f}")

    t_stat, p_value = stats.ttest_rel(ml_f1_per_seed, entropy_f1_per_seed)
    print(f"\n=== Paired t-test (scipy.stats.ttest_rel) ===")
    print(f"  t-statistic = {t_stat:.3f}")
    print(f"  p-value     = {p_value:.4f}")
    if p_value < 0.05:
        print(f"  -> p < 0.05: khác biệt khó do ngẫu nhiên (với {len(cfg.RANDOM_SEEDS)} "
              f"seed, bậc tự do thấp -- vẫn nên diễn giải thận trọng, không tuyệt đối hóa).")
    else:
        print(f"  -> p >= 0.05: CHƯA ĐỦ BẰNG CHỨNG để khẳng định ML khác entropy-only "
              f"một cách có ý nghĩa thống kê. Đây là kết luận TRUNG THỰC cần ghi đúng "
              f"vào báo cáo, không ép diễn giải có lợi.")
    print(f"\n  LƯU Ý: n={len(cfg.RANDOM_SEEDS)} seed là mẫu khá nhỏ cho kiểm định thống "
          f"kê -- p-value ở đây mang tính tham khảo, nên nêu rõ giới hạn này khi trích "
          f"dẫn trong báo cáo.")
