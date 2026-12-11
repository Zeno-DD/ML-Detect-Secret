"""Giai đoạn 3 (lệnh generate-labels): tạo labeled.csv."""

import csv
import hashlib
import os
import random

from .config import cfg
from .entropy import STRUCTURE_FEATURES
from .repo_planting import get_fresh_planting_copy, plant_samples_in_repo, sample_balanced_real_negatives


def stage3_generate_labels(seed=42):
    import pandas as pd
    rng = random.Random(seed)

    if not (os.path.exists(cfg.REPOS_CSV) and os.path.exists(cfg.CANDIDATES_CSV)):
        print("[LỖI] Thiếu repos.csv hoặc candidates.csv. Chạy fetch-repos và extract-candidates trước.")
        return

    repos_df = pd.read_csv(cfg.REPOS_CSV)
    available = []
    for _, row in repos_df.iterrows():
        safe_name = hashlib.sha1(row["full_name"].encode()).hexdigest()[:12]
        repo_dir = os.path.join(cfg.REPO_CACHE_DIR, safe_name)
        if os.path.exists(repo_dir):
            available.append((row["full_name"], repo_dir, row["split"], safe_name))

    if not available:
        print("[LỖI] Thiếu data/_repos_cache/ (repo đã clone trên đĩa) -- bước này cần CHÈN trực")
        print("  tiếp vào file thật, nên không dùng được chỉ bằng candidates.csv có sẵn (kể cả")
        print("  file demo đi kèm bản giao). Chạy 'extract-candidates' trước để clone + tạo lại")
        print("  cache này (sẽ ghi đè data/candidates.csv bằng bản khớp với cache vừa tạo).")
        return

    print(f"[stage3] Có {len(available)} repo khả dụng để chèn mẫu.")
    pos_per_repo = max(1, cfg.N_POSITIVE_TOTAL // len(available))
    hn_per_repo = max(1, cfg.N_HARD_NEGATIVE_TOTAL // len(available))

    all_records = []
    for full_name, repo_dir, split, safe_name in available:
        print(f"  [{full_name}] chèn {pos_per_repo} dương + {hn_per_repo} âm khó...")
        # Dùng BẢN SAO SẠCH, không chèn thẳng vào repo_dir gốc trong
        # REPO_CACHE_DIR -- xem docstring get_fresh_planting_copy().
        planting_dir = get_fresh_planting_copy(repo_dir, safe_name)
        records = plant_samples_in_repo(planting_dir, pos_per_repo, hn_per_repo, cfg.TARGET_TEST_FILE_RATIO, rng)
        for r in records:
            r["repo"], r["split"] = full_name, split
        all_records.extend(records)
        print(f"    -> chèn thành công {len(records)}/{pos_per_repo + hn_per_repo}")

    print(f"\n[stage3] Lấy mẫu âm thật (cân bằng is_test_file theo {cfg.TARGET_TEST_FILE_RATIO:.0%})...")
    real_negs = sample_balanced_real_negatives(cfg.CANDIDATES_CSV, cfg.N_REAL_NEGATIVE_TOTAL,
                                                cfg.TARGET_TEST_FILE_RATIO, rng)
    all_records.extend(real_negs)

    if not all_records:
        print("[LỖI] Không có bản ghi nào.")
        return

    fieldnames = ["repo", "split", "language", "category", "provider", "file", "line", "varname",
                  "value_redacted", "entropy", "charset", "is_test_file", "is_comment",
                  "varname_hint", "is_known_placeholder_hash", "triggered_by", "label", "gen_style"] + STRUCTURE_FEATURES
    with open(cfg.LABELED_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_records)

    final_df = pd.DataFrame(all_records)
    print(f"\n[stage3] HOÀN TẤT -> {cfg.LABELED_CSV}")
    print(f"  Tổng: {len(final_df)}  |  Nhãn dương: {final_df['label'].mean():.1%}  |  "
          f"is_test_file toàn bộ: {final_df['is_test_file'].mean():.1%} (mục tiêu {cfg.TARGET_TEST_FILE_RATIO:.0%})")
    print("  is_test_file theo nhãn (cần gần bằng nhau, nếu không vẫn còn rò rỉ):")
    print(final_df.groupby("label")["is_test_file"].mean().to_string())

    # --- Đo GIỚI HẠN THẬT: mẫu dương trùng độ dài hash chuẩn, mô hình chỉ
    # còn trông vào varname_hint -- xem tỉ lệ "cứu được" là bao nhiêu ---
    final_df["length"] = final_df["value_redacted"].str.extract(r"len=(\d+)").astype(float)
    final_df["length"] = final_df["length"].fillna(final_df["value_redacted"].str.len())
    ambiguous_pos = final_df[(final_df["label"] == 1) & (final_df["length"].isin([32, 40, 64]))]
    if len(ambiguous_pos) >= 5:
        rescued = ambiguous_pos["varname_hint"].mean()
        print(f"\n  [GIỚI HẠN ĐO ĐƯỢC] Mẫu dương trùng độ dài hash chuẩn (32/40/64): "
              f"{len(ambiguous_pos)} mẫu. Trong số đó, {rescued:.1%} có varname_hint=True "
              f"(được 'cứu' nhờ tên biến). {1-rescued:.1%} còn lại KHÔNG có tín hiệu nào phân "
              f"biệt được với hash thật -- đây là giới hạn thật của phương pháp (entropy/độ dài "
              f"không phân biệt được hex ngẫu nhiên với hash thật), ghi rõ vào báo cáo, không "
              f"phải lỗi có thể sửa bằng kỹ thuật.")
    else:
        print(f"\n  [GIỚI HẠN] Chỉ có {len(ambiguous_pos)} mẫu dương trùng độ dài hash chuẩn -- "
              f"quá ít để đo tin cậy ở quy mô demo này, số liệu sẽ rõ hơn ở quy mô 30-40 repo.")
