"""Đọc labeled.csv và dựng ma trận đặc trưng, dùng chung cho train / paired-ttest / error-analysis."""

from .config import cfg


# ================================================================================
# GIAI ĐOẠN 5: Huấn luyện (chọn số cây bằng OOB, đánh giá bằng GroupKFold)
# ================================================================================
def load_labeled_data():
    """
    Đọc labeled.csv, trả về (df, X, y, groups, feature_cols) -- dùng
    CHUNG cho stage5_train() và stage5b_paired_ttest(), để hai nơi không
    vô tình tính đặc trưng khác nhau (một nguồn lỗi tinh vi nếu viết
    trùng lặp ở hai chỗ, dễ lệch pha khi sau này sửa một chỗ quên chỗ kia).
    """
    import pandas as pd
    df = pd.read_csv(cfg.LABELED_CSV)
    feature_cols = ["entropy", "varname_hint", "is_test_file", "is_comment", "is_known_placeholder_hash"]
    df["length"] = df["value_redacted"].str.extract(r"len=(\d+)").astype(float)
    df["length"] = df["length"].fillna(df["value_redacted"].str.len())
    feature_cols.append("length")
    if cfg.FEATURE_SET == "v2":
        from .entropy import STRUCTURE_FEATURES
        missing = [c for c in STRUCTURE_FEATURES if c not in df.columns]
        if missing:
            raise SystemExit(f"[LỖI] Bộ đặc trưng v2 cần các cột {missing}; labeled.csv này sinh bằng bản cũ. "
                             "Chạy lại extract-candidates và generate-labels với mã mới, hoặc dùng SECRET_FEATURES=v1.")
        feature_cols += STRUCTURE_FEATURES

    X = df[feature_cols].astype(float).values
    y = df["label"].astype(int).values
    groups = df["repo"].values
    return df, X, y, groups, feature_cols
