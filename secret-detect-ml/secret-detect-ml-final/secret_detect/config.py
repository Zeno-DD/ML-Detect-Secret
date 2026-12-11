"""Cấu hình tập trung: mọi tham số của pipeline nằm ở đây."""

import os


# ================================================================================
# CONFIG — mọi tham số tập trung ở đây
# ================================================================================
class Config:
    GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")
    GITHUB_API_BASE = "https://api.github.com"

    # Đã kiểm chứng thực tế: Search API 10 req/phút không token (30 có
    # token), Core API 60/giờ không token (5000 có token) -- hai hạn mức
    # TÁCH BIỆT hoàn toàn, không dùng chung một độ trễ.
    SEARCH_API_DELAY_SEC = 6.5
    CORE_API_DELAY_SEC = 1.5
    CLONE_DELAY_SEC = 3.0

    ALLOWED_LICENSES = ["mit", "apache-2.0", "bsd-3-clause"]
    MIN_STARS = 500
    MAX_STARS = 10000
    TARGET_LANGUAGES = ["Python", "JavaScript", "Go", "Java"]
    # Chọn PHÂN TẦNG: mỗi (ngôn ngữ, giấy phép, khoảng sao) lấy 1 repo => 4 x 3 x 3 = 36 repo.
    # (Bản cũ dừng ngay khi đủ 9 repo từ truy vấn đầu nên toàn bộ là MIT và sát mốc 10.000 sao.)
    STAR_BANDS = [(500, 1500), (1500, 5000), (5000, 10000)]
    REPOS_PER_LANGUAGE = 9  # ~9 x 4 ngôn ngữ = 30-40 repo, đúng mục tiêu kế hoạch

    TEST_SPLIT_RATIO = 0.25
    SPLIT_HASH_SALT = "secret-detect-ml-v1"

    MAX_FILES_PER_REPO = 200
    MAX_FILE_SIZE_BYTES = 500_000
    SCANNABLE_EXTENSIONS = {
        ".py", ".js", ".ts", ".jsx", ".tsx", ".go", ".java", ".rb", ".php",
        ".yml", ".yaml", ".json", ".env", ".ini", ".cfg", ".toml",
        ".sh", ".bash", ".properties", ".xml",
    }
    SKIP_DIR_NAMES = {
        ".git", "node_modules", "vendor", "venv", ".venv", "dist", "build",
        "target", "__pycache__", ".idea", ".vscode", "test_fixtures",
    }

    ENTROPY_THRESHOLD_BASE64 = 4.5
    ENTROPY_THRESHOLD_HEX = 3.0
    MIN_CANDIDATE_LENGTH = 12
    MAX_CANDIDATE_LENGTH = 200

    # Giai đoạn 3: tỉ lệ test-file CHỦ ĐỘNG đặt (khác tỉ lệ tự nhiên 73.7%
    # đã quan sát được) -- áp dụng ĐỒNG NHẤT cho cả mẫu dương/âm khó/âm
    # thật để is_test_file không còn là tín hiệu phân biệt nhãn giả tạo.
    TARGET_TEST_FILE_RATIO = 0.4
    N_POSITIVE_TOTAL = 160
    N_HARD_NEGATIVE_TOTAL = 160
    N_REAL_NEGATIVE_TOTAL = 160

    RANDOM_SEEDS = [13, 42, 101, 2024, 7]

    _PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # Thư mục dữ liệu có thể đổi bằng biến môi trường SECRET_DATA_DIR (đường dẫn tuyệt đối hoặc tương đối
    # so với thư mục dự án) để dữ liệu mới KHÔNG ghi đè dữ liệu đã đóng băng trong `data/`.
    _DATA_ENV = os.environ.get("SECRET_DATA_DIR", "data")
    DATA_DIR = _DATA_ENV if os.path.isabs(_DATA_ENV) else os.path.join(_PROJECT_ROOT, _DATA_ENV)
    # Phiên bản bộ sinh mẫu: v1 (đã đóng băng) hoặc v2 (đa dạng hơn, độ dài trùng khoảng giữa hai nhãn).
    GENERATOR_VERSION = os.environ.get("SECRET_GENERATOR", "v1")
    # Bộ đặc trưng của mô hình: v1 (6 đặc trưng) hoặc v2 (v1 + 6 đặc trưng cấu trúc chuỗi).
    FEATURE_SET = os.environ.get("SECRET_FEATURES", "v1")
    # Siêu tham số Random Forest dùng CHUNG cho mọi lệnh (mặc định giữ nguyên như bản đóng băng).
    RF_MAX_DEPTH = int(os.environ.get("SECRET_RF_DEPTH", "6"))
    RF_MIN_SAMPLES_LEAF = int(os.environ.get("SECRET_RF_LEAF", "3"))
    REPOS_CSV = os.path.join(DATA_DIR, "repos.csv")
    CANDIDATES_CSV = os.path.join(DATA_DIR, "candidates.csv")
    LABELED_CSV = os.path.join(DATA_DIR, "labeled.csv")
    REPO_CACHE_DIR = os.path.join(DATA_DIR, "_repos_cache")
    # Thư mục RIÊNG cho Giai đoạn 3 chèn mẫu -- KHÔNG dùng chung với
    # REPO_CACHE_DIR (xem SỬA LỖI NGHIÊM TRỌNG trong plant_all_repos()).
    PLANTED_CACHE_DIR = os.path.join(DATA_DIR, "_repos_planted")

    # --- Giai đoạn 7 (compare-tools): so sánh với TruffleHog và gitleaks ---
    # Có thể trỏ tới file chạy cụ thể bằng biến môi trường nếu chưa có trong PATH.
    GITLEAKS_BIN = os.environ.get("GITLEAKS_BIN", "gitleaks")
    TRUFFLEHOG_BIN = os.environ.get("TRUFFLEHOG_BIN", "trufflehog")
    TOOL_TIMEOUT_SECONDS = 900
    DETECT_SECRETS_BIN = os.environ.get("DETECT_SECRETS_BIN", "detect-secrets")
    COMPARE_TOOLS_CSV = os.path.join(DATA_DIR, "compare_tools.csv")

    # --- Mô hình cuối và chế độ quét (scan) ---
    MODEL_PATH = os.path.join(DATA_DIR, "model.joblib")
    FINAL_N_ESTIMATORS = 200          # cố định, trùng với paired-ttest / error-analysis / strict-eval
    SCAN_THRESHOLD = 0.5
    RUN_MANIFEST_JSON = os.path.join(DATA_DIR, "run_manifest.json")


cfg = Config()
