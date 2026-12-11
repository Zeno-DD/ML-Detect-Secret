"""
================================================================================
Nhận diện Secret và Hardcoded Credential bằng Học máy (Regex -> Entropy -> ML)
Bài tập lớn chuyên đề cơ sở ATTT — Đề tài 16
================================================================================

Mã nguồn được tổ chức thành các module, mỗi module đảm nhiệm một phần việc:

    config.py                    mọi tham số tập trung
    entropy.py                   entropy Shannon, phân loại bảng chữ cái
    patterns.py                  regex định dạng, từ khóa tên biến, hash nổi tiếng
    stage1_fetch_repos.py        lệnh fetch-repos
    stage2_extract_candidates.py lệnh extract-candidates
    sample_generators.py         sinh mẫu dương / âm khó (giai đoạn 3)
    repo_planting.py             chèn mẫu vào bản sao repo, lấy mẫu âm thật (giai đoạn 3)
    stage3_generate_labels.py    lệnh generate-labels
    data_loader.py               đọc labeled.csv, dựng ma trận đặc trưng
    stage5_train.py              lệnh train
    stage5b_paired_ttest.py      lệnh paired-ttest
    stage6_error_analysis.py     lệnh error-analysis
    cli.py                       giao diện dòng lệnh (chạy qua main.py)

CÁCH CHẠY (từ thư mục gốc của dự án):
    pip install -r requirements.txt
    export GITHUB_TOKEN=ghp_xxxx       (khuyến khích mạnh, xem giai đoạn 1)

    python3 main.py fetch-repos
    python3 main.py extract-candidates
    python3 main.py generate-labels
    python3 main.py train
    python3 main.py paired-ttest
    python3 main.py error-analysis
    # hoặc chạy hết 6 bước liên tiếp:
    python3 main.py all

TÓM TẮT CÁC LỖI ĐÃ BẮT ĐƯỢC QUA TESTING (xem chi tiết tại từng vị trí
trong code, đánh dấu "SỬA LỖI"):
  1. GitHub Search API giới hạn 10 req/PHÚT không token (không phải
     60/giờ như ước lượng ban đầu) -> thêm cơ chế kiểm tra trước khi chạy.
  2. Lấy commit SHA đổi từ REST API sang `git ls-remote` để không tốn
     hạn mức Core API (chỉ 60/giờ không token).
  3. Phân loại charset ban đầu loại nhầm mật khẩu có ký tự đặc biệt
     (vấn đề gốc là khoảng trắng, không phải ký tự đặc biệt).
  4. Entropy một mình bỏ sót mật khẩu con người đặt (entropy
     "Summer2024!" = 3.096, dưới hẳn ngưỡng 4.5) -> thêm kênh sinh ứng
     viên theo tên biến.
  5. 73.7% ứng viên tự nhiên đến từ test file -> phải CHỦ ĐỘNG cân bằng
     khi tạo dữ liệu huấn luyện, không dùng tỉ lệ tự nhiên.
  6. Mẫu dương kiểu "human_password" và mẫu âm "placeholder" ban đầu bị
     loại gần hết do độ dài dưới ngưỡng / không khớp cả hai kênh phân
     loại -> sửa độ dài tối thiểu + ghép tên biến có tính theo style.
  7. Random Forest: số cây không phải đòn bẩy chính chống overfitting
     (max_depth, min_samples_leaf mới là) -> chọn số cây bằng đường cong
     OOB error, không đoán số tùy tiện.

HẠN CHẾ CÒN TỒN TẠI (đưa vào phần "Hạn chế" của báo cáo):
  - Mẫu âm thật chỉ là "giả định không phải secret", chưa kiểm tra tay
    100%, có thể chứa secret thật chưa được phát hiện.
  - So sánh công bằng nhất là ML vs entropy thuần (KHÔNG phải so toàn bộ
    với TruffleHog/gitleaks, vì các công cụ đó có bước xác thực trực
    tiếp mà pipeline này không có).
  - Dữ liệu từ 30-40 repo mã nguồn mở nổi tiếng, có thể không đại diện
    cho code nội bộ doanh nghiệp thật.
================================================================================
"""