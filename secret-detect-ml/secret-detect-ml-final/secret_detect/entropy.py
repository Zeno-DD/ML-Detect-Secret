"""Entropy Shannon và phân loại bảng chữ cái (hex / token / văn bản tự do)."""

from collections import Counter
import math
import re


# ================================================================================
# UTILS: ENTROPY — đã test kỹ, xem lịch sử lỗi trong docstring từng hàm
# ================================================================================
def shannon_entropy(s: str) -> float:
    """H = -sum(p(x) * log2(p(x))). Chuỗi rỗng/1 ký tự -> 0."""
    if not s or len(s) <= 1:
        return 0.0
    length = len(s)
    freq = Counter(s)
    entropy = 0.0
    for count in freq.values():
        p = count / length
        entropy -= p * math.log2(p)
    return entropy


_HEX_RE = re.compile(r"^[0-9a-fA-F]+$")


_HAS_WHITESPACE_RE = re.compile(r"\s")


def classify_charset(s: str) -> str:
    """
    "hex" (bảng 16 ký tự, entropy max thấp hơn hẳn) / "token" (không
    khoảng trắng) / "free_text" (có khoảng trắng -> loại khỏi xét entropy).

    SỬA LỖI đã bắt được qua test: bản đầu coi mọi ký tự ngoài base64 (kể
    cả #$@!) là "mixed" rồi loại thẳng -> loại nhầm mật khẩu có ký tự đặc
    biệt như "xK9#mP2$vL8@qR5!". Vấn đề GỐC là khoảng trắng (dấu hiệu văn
    bản tự do), không phải ký tự đặc biệt -- sửa lại chỉ loại theo đó.
    """
    if _HAS_WHITESPACE_RE.search(s):
        return "free_text"
    if _HEX_RE.match(s):
        return "hex"
    return "token"


def is_high_entropy_candidate(s: str, hex_threshold: float, token_threshold: float) -> bool:
    charset = classify_charset(s)
    if charset == "free_text":
        return False
    elif charset == "hex":
        return shannon_entropy(s) >= hex_threshold
    else:
        return shannon_entropy(s) >= token_threshold


STRUCTURE_FEATURES = ["frac_digit", "frac_upper", "frac_symbol", "class_transition_rate",
                      "unique_char_ratio", "longest_alpha_run_ratio"]


def _char_class(c):
    if c.isdigit():
        return 0
    if c.isalpha():
        return 1 if c.isupper() else 2
    return 3


def structure_features(value):
    """6 đặc trưng cấu trúc chuỗi (bộ đặc trưng v2): tỉ lệ chữ số / chữ hoa / ký hiệu, tốc độ đổi loại ký tự,
    mức dùng lại ký tự, độ dài đoạn chữ cái liên tiếp dài nhất. Tính từ GIÁ TRỊ THẬT nên phải tính lúc trích
    ứng viên (labeled.csv chỉ lưu bản che bớt)."""
    n = len(value)
    if n == 0:
        return {k: 0.0 for k in STRUCTURE_FEATURES}
    classes = [_char_class(c) for c in value]
    transitions = sum(1 for a, b in zip(classes, classes[1:]) if a != b)
    longest = run = 0
    for c in value:
        run = run + 1 if c.isalpha() else 0
        longest = max(longest, run)
    return {
        "frac_digit": round(sum(1 for k in classes if k == 0) / n, 4),
        "frac_upper": round(sum(1 for k in classes if k == 1) / n, 4),
        "frac_symbol": round(sum(1 for k in classes if k == 3) / n, 4),
        "class_transition_rate": round(transitions / max(n - 1, 1), 4),
        "unique_char_ratio": round(len(set(value)) / n, 4),
        "longest_alpha_run_ratio": round(longest / n, 4),
    }
