"""Mẫu định dạng secret đã biết (regex), từ khóa tên biến, và danh sách hash nổi tiếng."""

import re


# ================================================================================
# PATTERNS: regex định dạng secret đã biết + từ khóa tên biến
# ================================================================================
REGEX_PATTERNS = [
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "AWS Access Key ID"),
    # LỖI ĐÃ BẮT ĐƯỢC QUA TEST (và đã BỎ pattern này, không sửa): bản gốc có
    # thêm "aws_secret_key" yêu cầu dấu nháy ['"] ngay trước/sau chuỗi 40 ký
    # tự. Nhưng match_known_format() chỉ nhận value ĐÃ BÓC dấu nháy (do
    # ASSIGNMENT_RE loại bỏ ký tự "/' khi trích value), nên điều kiện đó
    # KHÔNG BAO GIỜ thỏa -- pattern chết hoàn toàn, dù có vẻ hợp lý khi đọc.
    # Lý do sâu hơn để bỏ hẳn, không chỉ sửa cú pháp: AWS secret access key
    # chỉ là 40 ký tự base64 ngẫu nhiên, KHÔNG có định dạng riêng để phân
    # biệt với bất kỳ chuỗi base64 nào khác -- muốn bắt được phải dựa vào
    # NGỮ CẢNH (gần AKIA key, hoặc tên biến gợi ý), đúng việc kênh
    # entropy+varname_hint đã đảm nhiệm, không phải việc của regex định
    # dạng cố định.
    ("github_pat", re.compile(r"\bghp_[0-9A-Za-z]{36}\b"), "GitHub Personal Access Token"),
    ("github_oauth", re.compile(r"\bgho_[0-9A-Za-z]{36}\b"), "GitHub OAuth Token"),
    ("github_app", re.compile(r"\b(ghu|ghs)_[0-9A-Za-z]{36}\b"), "GitHub App Token"),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,72}\b"), "Slack Token"),
    ("slack_webhook", re.compile(r"https://hooks\.slack\.com/services/T[0-9A-Za-z]+/B[0-9A-Za-z]+/[0-9A-Za-z]+"), "Slack Webhook URL"),
    ("stripe_live", re.compile(r"\bsk_live_[0-9A-Za-z]{24,}\b"), "Stripe Live Secret Key"),
    ("stripe_test", re.compile(r"\bsk_test_[0-9A-Za-z]{24,}\b"), "Stripe Test Secret Key"),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b"), "Google API Key"),
    ("jwt", re.compile(r"\beyJ[0-9A-Za-z_-]+\.[0-9A-Za-z_-]+\.[0-9A-Za-z_-]+\b"), "JSON Web Token"),
    ("private_key_header", re.compile(r"-----BEGIN (RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----"), "Private Key Header"),
    ("twilio_sid", re.compile(r"\bAC[0-9a-fA-F]{32}\b"), "Twilio Account SID"),
    ("mailgun_key", re.compile(r"\bkey-[0-9a-zA-Z]{32}\b"), "Mailgun API Key"),
    ("generic_bearer", re.compile(r"(?i)bearer\s+[0-9A-Za-z\-_.]{20,}"), "Generic Bearer Token"),
    ("npm_token", re.compile(r"\bnpm_[0-9A-Za-z]{36}\b"), "NPM Access Token"),
]


def match_known_format(value: str):
    for provider, pattern, desc in REGEX_PATTERNS:
        if pattern.search(value):
            return provider, desc
    return None


SECRET_VARNAME_KEYWORDS = [
    "password", "passwd", "pwd", "pass", "secret", "token", "apikey",
    "api_key", "api-key", "accesskey", "access_key", "access-key",
    "privatekey", "private_key", "private-key", "credential", "cred",
    "auth", "authtoken", "auth_token", "clientsecret", "client_secret",
    "sessionkey", "session_key", "session_secret", "signingkey",
    "signing_key", "dsn", "connectionstring", "connection_string",
]


_KEYWORD_PATTERN = re.compile(
    "(" + "|".join(re.escape(k) for k in SECRET_VARNAME_KEYWORDS) + ")", re.IGNORECASE,
)


def varname_suggests_secret(varname: str) -> bool:
    return bool(_KEYWORD_PATTERN.search(varname))


# --- Danh sách hash "nổi tiếng" hay gặp trong code mẫu/test/tài liệu ---
# Ý TƯỞNG: không thể xác minh hash TỔNG QUÁT có khớp nội dung thật không
# (cần hiểu ngữ nghĩa code, ngoài phạm vi regex/entropy -- xem thảo luận
# về việc thử xác minh qua lịch sử Git, bị chặn bởi shallow clone). Nhưng
# CÓ THỂ so khớp CHÍNH XÁC với một số hash "nổi tiếng" lặp lại khắp nơi
# (hash chuỗi rỗng, hash toàn số 0...) -- một tín hiệu độc lập, không
# trùng với entropy/độ dài/tên biến đã có.
KNOWN_PLACEHOLDER_HASHES = {
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",  # SHA256("")
    "d41d8cd98f00b204e9800998ecf8427e",  # MD5("")
    "da39a3ee5e6b4b0d3255bfef95601890afd80709",  # SHA1("")
    "0000000000000000000000000000000000000000",  # Git "zero commit" / 40 số 0
    "00000000000000000000000000000000000000",   # biến thể (nếu ai đó gõ thiếu 2 số 0)
    "0" * 32, "0" * 40, "0" * 64,  # toàn số 0, độ dài khác nhau (MD5/git-SHA/SHA256)
    "ffffffffffffffffffffffffffffffff",  # toàn chữ f (giá trị "rỗng" thường gặp khác)
}


def is_known_placeholder_hash(value: str) -> bool:
    return value.lower() in KNOWN_PLACEHOLDER_HASHES
