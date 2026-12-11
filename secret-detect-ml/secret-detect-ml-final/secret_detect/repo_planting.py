"""Giai đoạn 3 (phần 2): chèn mẫu vào bản sao riêng của repo và lấy mẫu âm thật."""

import os
import shutil

from .config import cfg
from .sample_generators import get_generators
from .stage2_extract_candidates import extract_from_file, iter_scannable_files, looks_like_test_file


def insert_literal_into_file(filepath, varname, value, rng):
    """
    Chèn dòng gán biến MỚI vào vị trí ngẫu nhiên trong file thật. Dòng
    chèn có thể không hợp lệ cú pháp 100% với ngôn ngữ gốc của file --
    KHÔNG ảnh hưởng mục đích (chỉ cần trích đặc trưng từ văn bản bằng
    regex/entropy, không cần file biên dịch được).
    """
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    if not lines:
        return None
    insert_idx = rng.randint(0, len(lines) - 1)
    lines.insert(insert_idx, f'{varname} = "{value}"\n')
    with open(filepath, "w", encoding="utf-8", errors="ignore") as f:
        f.writelines(lines)
    return insert_idx + 1


def plant_samples_in_repo(repo_dir, n_positive, n_hard_negative, test_file_ratio, rng):
    """
    QUYẾT ĐỊNH THIẾT KẾ: sau khi chèn, gọi lại ĐÚNG hàm extract_from_file()
    của Giai đoạn 2 trên file đã sửa, KHÔNG tính tay đặc trưng riêng --
    đảm bảo nhất quán giữa mẫu tự tạo và mẫu thật.
    """
    all_files = list(iter_scannable_files(repo_dir))
    if not all_files:
        return []
    test_files = [f for f in all_files if looks_like_test_file(os.path.relpath(f, repo_dir))]
    non_test_files = [f for f in all_files if f not in set(test_files)]

    def pick_file(want_test):
        pool = test_files if want_test and test_files else non_test_files if not want_test and non_test_files else all_files
        return rng.choice(pool)

    records = []

    def do_plant(n, generator_fn, varname_fn, label):
        for _ in range(n):
            want_test = rng.random() < test_file_ratio
            fpath = pick_file(want_test)
            value, style = generator_fn(rng)
            varname = varname_fn(rng, style)
            lineno = insert_literal_into_file(fpath, varname, value, rng)
            if lineno is None:
                continue
            # SỬA LỖI (phát hiện khi đối chiếu với TruffleHog/gitleaks theo dòng): mỗi lần
            # chèn thêm MỘT dòng nên mọi mẫu đã chèn trước đó ở cùng tệp, nằm từ vị trí
            # này trở xuống, bị đẩy xuống một dòng; không cập nhật thì cột `line` của
            # các mẫu đó lệch khỏi vị trí thật trong bản sao. Đặc trưng không bị ảnh
            # hưởng (tính ngay lúc chèn), chỉ số dòng ghi ra là sai.
            _rel = os.path.relpath(fpath, repo_dir)
            for earlier in records:
                if earlier["file"] == _rel and earlier["line"] >= lineno:
                    earlier["line"] += 1
            extracted = extract_from_file(fpath, repo_dir)
            rel_path = os.path.relpath(fpath, repo_dir)
            match = next((r for r in extracted if r["file"] == rel_path and r["line"] == lineno
                          and r["varname"] == varname), None)
            if match is None:
                continue  # không đạt ngưỡng ứng viên sau khi chèn -- bỏ qua, không ép vào dữ liệu
            match["label"], match["gen_style"] = label, style
            records.append(match)

    gen_pos, gen_neg, pick_pos, pick_neg = get_generators()
    do_plant(n_positive, gen_pos, pick_pos, 1)
    do_plant(n_hard_negative, gen_neg, pick_neg, 0)
    return records


def sample_balanced_real_negatives(candidates_csv, n_target, target_test_ratio, rng):
    import pandas as pd
    df = pd.read_csv(candidates_csv)
    df = df[df["category"] == "ml_candidate"].copy()
    test_pool, non_test_pool = df[df["is_test_file"] == True], df[df["is_test_file"] == False]

    n_test_target = int(n_target * target_test_ratio)
    n_non_test_target = n_target - n_test_target
    n_test_actual = min(n_test_target, len(test_pool))
    n_non_test_actual = min(n_non_test_target, len(non_test_pool))

    if n_test_actual < n_test_target or n_non_test_actual < n_non_test_target:
        print(f"  [CẢNH BÁO] Không đủ mẫu để cân bằng đúng target: muốn {n_test_target} test + "
              f"{n_non_test_target} non-test, chỉ lấy được {n_test_actual} + {n_non_test_actual} "
              f"(pool: {len(test_pool)} test / {len(non_test_pool)} non-test). Mở rộng số repo để có đủ mẫu.")

    sampled_test = test_pool.sample(n=n_test_actual, random_state=rng.randint(0, 1_000_000)) if n_test_actual else test_pool.iloc[0:0]
    sampled_non_test = non_test_pool.sample(n=n_non_test_actual, random_state=rng.randint(0, 1_000_000)) if n_non_test_actual else non_test_pool.iloc[0:0]
    import pandas as pd
    records = pd.concat([sampled_test, sampled_non_test]).to_dict("records")
    for r in records:
        r["label"], r["gen_style"] = 0, "real_negative"
    return records


def get_fresh_planting_copy(repo_dir: str, safe_name: str) -> str:
    """
    SỬA LỖI NGHIÊM TRỌNG đã bắt được qua test trực tiếp (không phải suy
    đoán): bản trước gọi plant_samples_in_repo() THẲNG vào repo_dir trong
    REPO_CACHE_DIR -- cùng thư mục mà stage2/extract-candidates dùng làm
    cache dùng lại. Hậu quả đo được: chạy generate-labels 3 lần liên tiếp
    trên cùng 1 repo, số ứng viên trích lại được tăng dần KHÔNG GIỚI HẠN:
    0 -> 16 -> 34 -> 48 (các dòng chèn lần trước cộng dồn vào lần sau).
    Một người dùng chạy generate-labels hơn 1 lần (rất dễ xảy ra: thử lại
    tham số, chạy lại do nhầm) sẽ bị nhiễm dữ liệu ÂM THẦM, không cảnh báo.

    SỬA: copy MỘT BẢN RIÊNG (loại trừ .git, không cần cho việc chèn) sang
    PLANTED_CACHE_DIR trước khi chèn, XÓA bản copy cũ nếu có để đảm bảo
    luôn bắt đầu từ repo SẠCH (đúng snapshot gốc) ở MỌI lần chạy. Nhờ vậy
    REPO_CACHE_DIR (dùng bởi stage2) không bao giờ bị sửa đổi, và
    generate-labels trở nên idempotent -- chạy bao nhiêu lần cũng ra cùng
    kết quả (với cùng seed), không cộng dồn.
    """
    dest_dir = os.path.join(cfg.PLANTED_CACHE_DIR, safe_name)
    if os.path.exists(dest_dir):
        shutil.rmtree(dest_dir)
    # LỖI THẬT đã gặp khi chạy trên 36 repo (vercel/ncc): copytree mặc
    # định (symlinks=False) sẽ CỐ TRUY CẬP nội dung mà symlink trỏ tới để
    # copy, thay vì copy chính symlink đó. Một số repo JS có symlink HỎNG
    # (trỏ tới file chỉ sinh ra sau khi chạy `npm install`, không có sẵn
    # khi chỉ git clone) -- vd src/sourcemap-register.js.cache.js,
    # test/integration/node_modules/typescript/{index.js,lib} của
    # vercel/ncc. Gặp symlink hỏng, copytree raise shutil.Error và dừng
    # TOÀN BỘ generate-labels giữa chừng (không ghi được labeled.csv).
    # SỬA: symlinks=True -- copy CHÍNH symlink (kể cả khi hỏng), không
    # dereference. Phần quét file phía sau (iter_scannable_files) đã có
    # sẵn except OSError khi gọi os.path.getsize(), nên tự bỏ qua symlink
    # hỏng một cách an toàn -- đã xác minh lại bằng cách quét trực tiếp
    # thư mục vercel/ncc chứa 3 symlink hỏng này, không crash.
    shutil.copytree(repo_dir, dest_dir, symlinks=True, ignore=shutil.ignore_patterns(".git"))
    return dest_dir
