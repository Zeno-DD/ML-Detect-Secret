# Nhận diện Secret bằng học máy -- thư mục hoàn chỉnh (mã nguồn + dữ liệu đóng băng + kết quả)

## Thư mục này có gì
- `main.py`, `secret_detect/`, `requirements.txt`, `tests/`: mã nguồn (15 module, 9 kiểm thử).
- `data/`: bộ dữ liệu ĐÃ ĐÓNG BĂNG, dùng chung cho mọi kết quả trong báo cáo.
    - `repos.csv`: 36 kho GitHub phân tầng (9 kho mỗi ngôn ngữ Python, JavaScript, Go, Java; 12 kho mỗi giấy phép MIT, Apache-2.0, BSD-3; 1.382 đến 9.997 sao), kèm commit cố định.
    - `candidates.csv`: 306 ứng viên trích từ mã thật.
    - `labeled.csv`: 389 mẫu có nhãn (126 dương tự sinh, 263 âm gồm 160 mẫu âm thật).
- `ket_qua/`: đầu ra của `train`, `paired-ttest`, `error-analysis`, `strict-eval`, `compare-tools`, nhật ký tạo dữ liệu và `run_manifest.json`.

## Hai bộ dữ liệu: v1 (đóng băng) và v2 (vòng cải tiến)
- `data/` (v1): bộ đầu tiên, bộ sinh mẫu đơn giản (4 kiểu dương, 7 kiểu âm nhân tạo), 6 đặc trưng. Kết quả trong `ket_qua/`.
- `data_v2/`: bộ sinh mẫu đa dạng hơn (8 kiểu dương, 13 kiểu âm nhân tạo, độ dài hex hai nhãn lấy từ cùng một tập, chuỗi kết nối có độ dài thay đổi), có thêm 6 cột đặc trưng cấu trúc chuỗi. 36 kho giống v1 (cùng `repos.csv` và commit cố định), 373 mẫu (119 dương), 160 mẫu âm thật. Kết quả trong `data_v2/`.
- Chạy với bộ v2 bằng biến môi trường (không ghi đè `data/`):
      SECRET_DATA_DIR=data_v2 SECRET_GENERATOR=v2 SECRET_FEATURES=v2 python3 main.py strict-eval
  `SECRET_FEATURES=v1` là 6 đặc trưng gốc, `v2` là 12 đặc trưng. `SECRET_RF_DEPTH` và `SECRET_RF_LEAF` đổi siêu tham số Random Forest (mặc định 6 và 3).
- Ba cấu hình đã khai báo trước khi chạy và đo trên cùng `data_v2`: R0 (6 đặc trưng), R1 (12 đặc trưng), R2 (12 đặc trưng, độ sâu 4, lá 8). Quy tắc kết luận đặt trước: chỉ coi là cải thiện kiểu lạ nếu điểm cân bằng kiểu lạ tăng ít nhất 0,05 mà MCC không giảm quá 0,03. Kết quả: MCC tăng rõ (0,502 lên 0,738) nhưng điểm cân bằng kiểu lạ không đổi (0,552, 0,540, 0,561), nên KHÔNG đạt tiêu chí về kiểu lạ.

## Mã băm SHA-256 của dữ liệu đóng băng (kiểm tra tệp không bị đổi)
- repos.csv      a77d65887cf00b5f7f8c73cf315e8b9677af2420b36612a4b2860e17a2fc9604
- candidates.csv 414d2e516c10e830ed07c47a85a870f9e48241f375d64a6fd0ab00232fab9740
- labeled.csv    6f657175c198747d29dc9d3a707f8fad2184fc4cdfa9ee49e0d02a74bca08484

## Cách kiểm chứng trên máy bạn (không cần mạng)
    python3 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
    pip install -r requirements.txt pytest detect-secrets
    python3 -m pytest tests -q                              # mong đợi: 9 passed
    python3 main.py train                                   # so với ket_qua/ketqua_train.txt
    python3 main.py paired-ttest                            # so với ket_qua/ketqua_paired-ttest.txt
    python3 main.py error-analysis
    python3 main.py strict-eval

Các lệnh trên chỉ đọc `data/labeled.csv` nên cho cùng kết quả với `ket_qua/` (lưu ý: số trong `ketqua_train.txt` chỉ đúng khi cùng phiên bản scikit-learn; xem `run_manifest.json`).
Muốn kiểm tra thêm việc TÁI TẠO dữ liệu: giữ `data/repos.csv`, xóa hai tệp còn lại rồi chạy `extract-candidates` và `generate-labels` (cần mạng và git); trong môi trường của tôi, cách này cho ra đúng cùng mã băm. Thứ tự duyệt tệp trên máy khác có thể làm khác đi, nên khi lệch hãy dùng CSV đóng băng làm nguồn chính.
`compare-tools` cần thêm gitleaks, trufflehog (bản phát hành trên GitHub) và `pip install detect-secrets`, cùng thư mục `data/_repos_planted/` do `generate-labels` tạo ra (nặng khoảng 0,9 GB, không đóng gói).

## Giới hạn quan trọng khi dùng kết quả
Mẫu dương là mẫu tự sinh; `length` có thể đang tách nhãn nhờ dấu vết của bộ sinh; ở ngưỡng 0,5 mô hình báo nhầm khoảng 19% ứng viên âm thật. Xem `ket_qua/ketqua_strict-eval.txt`.

---

# Nhận diện Secret & Hardcoded Credential bằng Học máy
Bài tập lớn — Chuyên đề cơ sở ATTT — Đề tài 16

## 1. Tổng quan

Pipeline 3 lớp: **Regex** (định dạng secret đã biết: AWS, GitHub, Stripe...)
→ **Entropy + tên biến** (sinh tập ứng viên nghi ngờ) → **Học máy** (Random
Forest phân xử các ứng viên entropy/regex không giải quyết được).

**Câu hỏi nghiên cứu:** Mô hình học máy dựa trên ngữ cảnh có phát hiện
được các loại secret mà entropy thuần bỏ sót không (và ngược lại), so
với baseline entropy-only — KHÔNG so trực tiếp với TruffleHog/gitleaks
toàn diện, vì các công cụ đó có bước xác thực trực tiếp (gọi API kiểm
tra credential còn sống) mà pipeline này không có.

## 2. File trong bản giao này

```
main.py                          <- điểm vào: python3 main.py <lệnh>
requirements.txt                 <- thư viện cần cài
secret_detect/                   <- gói mã nguồn, mỗi module một việc
    __init__.py                  <- mô tả tổng quan + lịch sử lỗi đã bắt được
    config.py                    <- mọi tham số tập trung (ngưỡng entropy, hạn mức API, ...)
    entropy.py                   <- entropy Shannon, phân loại bảng chữ cái
    patterns.py                  <- 15 regex định dạng, 30 từ khóa tên biến, hash nổi tiếng
    stage1_fetch_repos.py        <- lệnh fetch-repos
    stage2_extract_candidates.py <- lệnh extract-candidates
    sample_generators.py         <- sinh mẫu dương / âm khó (giai đoạn 3)
    repo_planting.py             <- chèn mẫu vào bản sao repo, lấy mẫu âm thật (giai đoạn 3)
    stage3_generate_labels.py    <- lệnh generate-labels
    data_loader.py               <- đọc labeled.csv, dựng ma trận đặc trưng
    stage5_train.py              <- lệnh train
    stage5b_paired_ttest.py      <- lệnh paired-ttest
    stage6_error_analysis.py     <- lệnh error-analysis
    stage7_compare_tools.py      <- lệnh compare-tools (so sánh với TruffleHog/gitleaks)
    stage8_strict_eval.py        <- lệnh strict-eval (đánh giá nghiêm khắc)
    stage9_scan.py               <- lệnh scan (quét một thư mục bằng mô hình đã huấn luyện)
    model_store.py               <- huấn luyện/lưu/nạp mô hình cuối (data/model.joblib)
    manifest.py                  <- ghi data/run_manifest.json (phiên bản, mã băm dữ liệu)
    cli.py                       <- giao diện dòng lệnh
data/repos.csv                   <- danh sách repo demo (8 repo đã chạy thử)
data/candidates.csv             <- ứng viên trích được từ 8 repo demo (99 dòng)
data/labeled.csv                <- dữ liệu gán nhãn demo (356 mẫu)
tests/test_core.py               <- kiểm thử đơn vị (python3 -m pytest tests -q)
README.md                        <- file này
```

`data/*.csv` là **kết quả demo thật** (không phải dữ liệu mẫu giả), chạy
trên 8 repo công khai trong môi trường của Claude. Đây KHÔNG PHẢI bộ dữ
liệu cuối cùng — kế hoạch gốc cần 30-40 repo, bạn cần tự chạy lại trên
máy mình với `GITHUB_TOKEN` để có dữ liệu đủ lớn dùng cho báo cáo chính
thức. Xem mục 6.

**LƯU Ý QUAN TRỌNG:** `candidates.csv`/`labeled.csv` đi kèm chỉ để bạn
xem định dạng output, KHÔNG dùng để chạy tiếp `generate-labels` được —
bước đó cần chèn trực tiếp vào file repo thật trên đĩa (`data/_repos_cache/`),
mà bản giao này không kèm theo (quá nặng, hàng trăm MB). Bạn phải tự chạy
lại từ `fetch-repos` trên máy mình, không thể "tiếp nối" từ các file CSV
demo này.

## 3. Cách chạy

```bash
pip install -r requirements.txt
export GITHUB_TOKEN=ghp_xxxx   # tạo tại https://github.com/settings/tokens, không cần quyền đặc biệt

python3 main.py fetch-repos        # -> data/repos.csv
python3 main.py extract-candidates # -> data/candidates.csv
python3 main.py generate-labels    # -> data/labeled.csv
python3 main.py train              # huấn luyện + đánh giá
python3 main.py paired-ttest        # kiểm định thống kê ML vs entropy-only
python3 main.py error-analysis      # case cụ thể ML đúng/sai so với entropy-only

# hoặc chạy hết 6 bước liên tiếp:
python3 main.py all
```

**Lưu ý khi đọc kết quả `paired-ttest`:** Entropy-only F1 sẽ giống hệt nhau ở
mọi seed (độ lệch chuẩn = 0.000) — đây là ĐÚNG, không phải lỗi. Entropy-only
là một quy tắc cố định (không "học" từ train), nên khi gộp kết quả out-of-fold
của toàn bộ các fold lại (luôn phủ kín toàn bộ dữ liệu bất kể chia thế nào),
kết quả của nó không đổi dù seed khác nhau. Chỉ có ML dao động theo seed vì
được huấn luyện lại mỗi lần — bài test vì vậy đang hỏi đúng câu cần hỏi: ML có
vượt trội hơn baseline cố định một cách nhất quán không, qua nhiều lần thử.

GITHUB_TOKEN gần như bắt buộc: Search API không token chỉ 10 req/phút,
dễ nghẽn với 30-40 repo x nhiều ngôn ngữ/giấy phép.

## 4. Kết quả demo (8 repo, KHÔNG phải kết quả cuối cùng)

- 99 ứng viên trích được, 0 khớp regex định dạng đã biết (repo mã nguồn
  mở tốt, không có secret thật bị lộ — như kỳ vọng).
- 356 mẫu gán nhãn (mẫu dương + mẫu âm khó tự chèn + mẫu âm thật lấy mẫu
  cân bằng theo is_test_file).
- **ML Val ROC-AUC: 0.904  |  ML Val PR-AUC: 0.868**
- **Entropy-only ROC-AUC: ~0.60  |  Entropy-only PR-AUC: ~0.44** (gần sát mốc
  đoán ngẫu nhiên 0.39 -- PR-AUC cho thấy entropy-only yếu hơn nhiều so với
  những gì ROC-AUC thể hiện, đúng mối lo về mất cân bằng lớp đã nêu từ đầu)
- Chênh lệch train-val AUC: ~0.07 (hợp lý, không có dấu hiệu overfitting
  rõ rệt ở quy mô demo này).

## 5. Các lỗi đã bắt được qua testing (quan trọng — không phải lý thuyết suông)

Tất cả phần dưới đây được phát hiện bằng cách CHẠY THẬT và kiểm tra số
liệu, không phải suy đoán trước:

1. **Giới hạn GitHub Search API bị ước lượng sai ban đầu** (nói 60/giờ,
   thực tế 10/PHÚT không token) -> sửa cơ chế kiểm tra hạn mức trước khi
   chạy, dùng hai độ trễ riêng cho Search API và Core API.
2. **Lấy commit SHA đổi từ REST API sang `git ls-remote`** để không tốn
   hạn mức Core API (60/giờ không token, dễ hết với 30-40 repo).
3. **Lỗi phân loại charset loại nhầm mật khẩu có ký tự đặc biệt**
   (`xK9#mP2$vL8@qR5!` bị loại oan) — vấn đề gốc là khoảng trắng (văn bản
   tự do), không phải ký tự đặc biệt.
4. **Entropy một mình bỏ sót mật khẩu con người đặt**: `"Summer2024!"` có
   entropy 3.096, dưới hẳn ngưỡng 4.5 — bằng chứng thực nghiệm trực tiếp
   cho câu hỏi nghiên cứu. Thêm kênh sinh ứng viên theo tên biến để bù.
5. **73.7% ứng viên tự nhiên đến từ test/fixture file** — nguy cơ mô
   hình học tắt theo `is_test_file`. Giai đoạn 3 CHỦ ĐỘNG cân bằng tỉ lệ
   test-file khi chèn mẫu (không dùng tỉ lệ tự nhiên).
6. **Mẫu dương "human_password" và mẫu âm "placeholder" ban đầu gần như
   biến mất khỏi dữ liệu** (độ dài dưới ngưỡng / không khớp cả 2 kênh
   phân loại) — sửa độ dài tối thiểu + ghép tên biến có tính theo style.
7. **Một lỗi thứ tự tham số** giữa hai hàm sinh tên biến khi ghép lại —
   bắt được ngay khi test trước khi chạy thật.
8. **`length` là feature quan trọng nhất một cách đáng ngờ** — điều tra
   bằng permutation importance (không chỉ Gini, vì Gini thiên lệch với
   feature liên tục) xác nhận đây là tín hiệu THẬT: hash chuẩn (MD5=32,
   git SHA=40, SHA256=64) có độ dài cố định trùng với dải độ dài mẫu
   dương ban đầu. Thử "né" các mốc này -> chỉ che giấu vấn đề (gần như
   xóa sạch case khó khỏi dữ liệu, 4/141 mẫu). Sửa đúng: CHỦ ĐỘNG giữ lại
   ~20% mẫu dương ở đúng các mốc đó, đo được tỉ lệ "cứu" thật: 76.5-81.8%
   nhờ `varname_hint`, phần còn lại (~18-24%) là GIỚI HẠN THẬT không sửa
   được (hex ngẫu nhiên và hash thật giống hệt nhau về thống kê).
9c. **[NGHIÊM TRỌNG — bắt được khi Zeno tự chạy thật trên 36 repo, không
   phải trong môi trường test của Claude]** `shutil.copytree()` ở Giai
   đoạn 3 (bản sao sạch trước khi chèn mẫu, xem mục 9b) dùng mặc định
   `symlinks=False` — khi gặp symlink HỎNG (trỏ tới file không tồn tại,
   ví dụ file chỉ sinh ra sau khi chạy `npm install`), nó cố copy NỘI
   DUNG mà symlink trỏ tới thay vì copy chính symlink, gây crash toàn bộ
   `generate-labels` giữa chừng. Repo thật gặp: `vercel/ncc` (3 symlink
   hỏng: `src/sourcemap-register.js.cache.js`,
   `test/integration/node_modules/typescript/{index.js,lib}`). Tái hiện
   lại đúng bằng cách clone lại chính repo đó — xác nhận đúng 3 file lỗi
   khớp traceback. SỬA: thêm `symlinks=True` vào `copytree()` -- copy
   chính symlink (kể cả hỏng), không dereference. Phần quét file phía
   sau đã có sẵn `except OSError` nên tự bỏ qua symlink hỏng an toàn
   (xác nhận lại bằng cách quét trực tiếp thư mục chứa 3 symlink hỏng
   này, không crash).

9b. **[NGHIÊM TRỌNG] Giai đoạn 3 từng chèn trực tiếp vào cache dùng chung
   với Giai đoạn 2, gây nhiễm dữ liệu khi chạy lại** — đo được qua test:
   chạy `generate-labels` 3 lần liên tiếp trên cùng 1 repo, số ứng viên
   trích lại tăng KHÔNG GIỚI HẠN (0 -> 16 -> 34 -> 48), vì mỗi lần chèn
   cộng dồn lên lần trước, không có cảnh báo. Đây là lỗi thật, không phải
   giả định — bắt được bằng cách thử chạy lại nhiều lần, đúng kịch bản
   người dùng thực tế dễ gặp (thử lại tham số, chạy lại do nhầm). ĐÃ SỬA:
   Giai đoạn 3 giờ copy một bản SẠCH riêng (`_repos_planted/`) trước khi
   chèn, không đụng vào `_repos_cache/` mà Giai đoạn 2 dùng — xác nhận lại
   bằng test: chạy `generate-labels` 3 lần liên tiếp giờ cho ĐÚNG kết quả
   giống hệt nhau mỗi lần (idempotent).

9. **Thử xác minh hex qua lịch sử Git** (commit SHA có thật trong repo
   không) — kiểm chứng trực tiếp: shallow clone (`--depth 1`) chỉ giữ
   đúng 1 commit, nên cách này gần như vô dụng trong thiết kế hiện tại.
   Thay bằng giải pháp rẻ hơn: so khớp chính xác với danh sách hash
   "nổi tiếng" (hash rỗng, hash toàn số 0...) — `is_known_placeholder_hash`,
   phạm vi hẹp nhưng chính xác tuyệt đối, không rủi ro.
10. **Một pattern regex "chết" bị bỏ**: `aws_secret_key` yêu cầu dấu nháy
    ngay trước/sau chuỗi 40 ký tự, nhưng hàm gọi nó chỉ nhận value ĐÃ BÓC
    dấu nháy -- điều kiện không bao giờ thỏa. Kiểm chứng bằng test trực
    tiếp (kể cả giá trị có chữ "aws" ở đầu cũng không khớp). Bỏ pattern
    này thay vì sửa, vì AWS secret key không có định dạng riêng để nhận
    diện bằng regex (chỉ là 40 ký tự base64 ngẫu nhiên) -- đúng việc của
    kênh entropy+varname_hint, không phải regex định dạng cố định.
11. **[Phát hiện khi review tổng quan] Thiếu PR-AUC dù đã nói sẽ báo cáo,
    và entropy-only AUC tính sai cách**: kế hoạch từ đầu dự án đã nêu rõ
    "cần báo cáo PR-AUC... vì dữ liệu mất cân bằng", nhưng code thực tế
    CHƯA BAO GIỜ tính PR-AUC -- chỉ có ROC-AUC và F1. Đồng thời, AUC của
    entropy-only trước đó tính trên giá trị ĐÃ QUA NGƯỠNG (0/1) thay vì
    entropy liên tục, mất thông tin và đánh giá không công bằng so với ML
    (dùng xác suất liên tục). Đã sửa cả hai. Kết quả PR-AUC lộ ra sự thật
    đáng chú ý: Entropy-only PR-AUC chỉ 0.435, GẦN SÁT mốc đoán ngẫu nhiên
    (~0.39, bằng tỉ lệ nhãn dương), trong khi ML đạt 0.868 -- dưới góc
    nhìn phù hợp với dữ liệu mất cân bằng, entropy-only gần như không hơn
    đoán mò, một bằng chứng mạnh hơn hẳn ROC-AUC đơn thuần (0.60 so với
    0.90) cho luận điểm cần ML.

## 6. Việc CÒN LẠI bạn cần tự làm

1. Chạy `fetch-repos` trên máy bạn với `GITHUB_TOKEN` để lấy đủ 30-40
   repo theo kế hoạch gốc (demo ở đây chỉ có 8 repo do giới hạn môi
   trường test).
2. Chạy lại `extract-candidates`, `generate-labels`, `train` trên bộ dữ
   liệu đầy đủ — các con số AUC ở mục 4 SẼ THAY ĐỔI (nhiều khả năng ổn
   định hơn, và cảnh báo "không đủ mẫu âm thật để cân bằng" sẽ tự hết vì
   có nhiều repo hơn).
3. ~~Thêm paired t-test~~ — ĐÃ XONG, chạy `python3 main.py
   paired-ttest`. Trên dữ liệu thật 36 repo (392 mẫu), kết quả thật cần dùng
   cho báo cáo — chạy lệnh trên để lấy, không dùng số liệu demo trong README
   này (số demo chỉ để minh họa cách đọc kết quả).
4. ~~Phân tích lỗi (Giai đoạn 6)~~ — ĐÃ XONG, chạy `python3
   main.py error-analysis`. Dùng dự đoán OUT-OF-FOLD
   (mô hình chưa từng thấy mẫu đó lúc huấn luyện), không phải tự đoán lại
   dữ liệu đã học — đảm bảo case minh họa là thật, không phải học thuộc.
   In ra 3 nhóm: ML đúng/entropy sai, entropy đúng/ML sai, cả hai đều sai
   — mỗi case kèm đặc trưng cụ thể để giải thích, dùng trực tiếp làm ví
   dụ minh họa trong báo cáo. Nhớ chạy lại trên `labeled.csv` thật (392
   mẫu), không dùng số liệu demo trong README này.
5. Viết báo cáo (Giai đoạn 7), dùng mục 5 ở trên làm phần "Hạn chế".

## 7. Hạn chế cần nêu trong báo cáo (tổng hợp từ mục 5)

- Mẫu âm thật chỉ là "giả định không phải secret", chưa kiểm tra tay
  100%, có thể chứa secret thật chưa phát hiện.
- So sánh công bằng nhất là ML vs entropy thuần, không phải so toàn diện
  với TruffleHog/gitleaks.
- Dữ liệu từ repo mã nguồn mở nổi tiếng có thể không đại diện cho code
  nội bộ doanh nghiệp thật (nơi secret hay bị hardcode nhiều hơn).
- Mất cân bằng lớp: dữ liệu tự tạo cân bằng gần 50/50, khác xa tỉ lệ
  secret thật trong code thật (hiếm hơn nhiều) — cần báo cáo PR-AUC và
  tỉ lệ lớp thật, không chỉ accuracy.
- Giới hạn thật đã đo được: ~18-24% secret ngẫu nhiên trùng đúng độ dài
  hash chuẩn VÀ có tên biến trung tính sẽ không bị phát hiện — đây là
  giới hạn lý thuyết (entropy/độ dài không phân biệt được hex ngẫu nhiên
  với hash thật), không phải lỗi có thể sửa.
- Nếu paired t-test giữa ML và entropy-only cho p > 0.05, kết luận trung
  thực là "chưa đủ bằng chứng khác biệt", không ép diễn giải có lợi.


## Hai lệnh mở rộng (không nằm trong `all`)

### `python3 main.py compare-tools` -- so sánh với TruffleHog và gitleaks
Chạy hai công cụ trên đúng các bản sao repo đã chèn mẫu (`data/_repos_planted/`, do
`generate-labels` để lại) rồi đối chiếu theo (repo, tệp, dòng) với `labeled.csv`, nên
mọi phương pháp được chấm trên CÙNG tập mẫu và CÙNG nhãn.

Cài công cụ (cần cả hai trong PATH, hoặc đặt biến `GITLEAKS_BIN`, `TRUFFLEHOG_BIN`):
    gitleaks:   https://github.com/gitleaks/gitleaks/releases
    trufflehog: https://github.com/trufflesecurity/trufflehog/releases
Đã kiểm tra với gitleaks 8.30.1 và trufflehog 3.99.9. Điều kiện công bằng đã cố định
trong mã: cấu hình mặc định, TruffleHog chạy `--no-verification` (mẫu tự sinh không có
hiệu lực thật), chỉ quét thư mục làm việc (không quét lịch sử Git). Số dòng ghi trong
`labeled.csv` được định vị lại theo nội dung, vì bản sinh nhãn cũ có lỗi lệch dòng
(đã sửa ở `repo_planting.py` cho các lần chạy sau).

### `python3 main.py strict-eval` -- đánh giá nghiêm khắc
Mười nhóm kiểm tra A đến J (theo danh mục "10 sai lầm" của Arp và cộng sự, USENIX Security 2022): ma trận nhầm lẫn kèm MCC, quy tắc đơn giản không cần học, ablation,
bootstrap theo repo, kiểm tra dấu vết nhân tạo của bộ sinh mẫu, đổi ngưỡng, kết quả theo kiểu mẫu, ước tính cảnh báo sai theo tỉ lệ nền, giữ lại từng kiểu mẫu ra khỏi huấn luyện, kiểm tra mẫu trùng lặp.
Dùng để biết trước điểm yếu của kết quả trước khi hội đồng hỏi.


### `python3 main.py scan <thư_mục>` -- quét thực tế
Chạy đủ ba lớp trên một thư mục mã nguồn: regex định dạng đã biết (báo trực tiếp, có ghi chú
nếu nằm trong tệp kiểm thử hoặc dòng chú thích), rồi ứng viên entropy/tên biến được Random
Forest phân xử. Tùy chọn: `--threshold 0.5`, `--json ket_qua.json`, `--retrain`.
Lần đầu sẽ huấn luyện mô hình từ `data/labeled.csv` (200 cây) và lưu `data/model.joblib`.
Chỉ in giá trị đã che bớt. Giới hạn: chỉ thấy phép gán "tên = giá trị", không quét lịch sử Git,
và mô hình học trên mẫu dương tự sinh nên điểm xác suất không phải xác suất thật.

### Bản ghi lần chạy và kiểm thử
`compare-tools`, `strict-eval`, `scan` ghi vào `data/run_manifest.json` (phiên bản Python và
thư viện, mã SHA-256 của `labeled.csv`, phiên bản công cụ ngoài). Công cụ ngoài hỗ trợ:
gitleaks, trufflehog, detect-secrets (`pip install detect-secrets`).
Kiểm thử: `pip install pytest && python3 -m pytest tests -q` (8 kiểm thử).
