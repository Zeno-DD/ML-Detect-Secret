"""Giai đoạn 3 (phần 1): sinh giá trị mẫu dương, mẫu âm khó và chọn tên biến."""

import string
import uuid

from .config import cfg
from .patterns import KNOWN_PLACEHOLDER_HASHES, match_known_format


# ================================================================================
# GIAI ĐOẠN 3: Sinh mẫu dương/âm khó + lấy mẫu âm thật cân bằng
# ================================================================================
def _random_hex(rng, length):
    return "".join(rng.choice("0123456789abcdef") for _ in range(length))


def _random_base64ish(rng, length):
    alphabet = string.ascii_letters + string.digits + "+/"
    return "".join(rng.choice(alphabet) for _ in range(length))


def _random_human_password(rng):
    """SỬA LỖI đã bắt được qua test: đảm bảo LUÔN >= MIN_CANDIDATE_LENGTH
    (12), bản đầu có thể sinh chuỗi 7 ký tự, bị loại gần hết (chỉ 3/28
    mẫu lọt qua khi test thật)."""
    words = ["Summer", "Winter", "Dragon", "Shadow", "Thunder", "Phoenix",
             "Falcon", "Eagle", "Tiger", "Storm", "Blaze", "Nova"]
    word = rng.choice(words)
    symbol = rng.choice("!@#$%^&*")
    min_digit_len = max(2, 12 - len(word) - len(symbol))
    digits = "".join(rng.choice(string.digits) for _ in range(rng.randint(min_digit_len, min_digit_len + 2)))
    return f"{word}{digits}{symbol}"


_COMMON_HASH_LENGTHS = {32, 40, 64}  # MD5, git SHA, SHA256 -- độ dài CỐ ĐỊNH theo chuẩn thật


def _random_hex_length_mixed(rng, low, high):
    """
    GHI CHÚ QUAN TRỌNG (đã thử 2 cách, đây là cách ĐÚNG hơn):
    Cách đầu (đã bỏ): NÉ hẳn các mốc 32/40/64 khi sinh mẫu dương. Kết quả
    kiểm tra lại cho thấy cách này chỉ che giấu vấn đề: tập dữ liệu gần
    như không còn mẫu dương nào ở các mốc đó (4/141), nên KHÔNG HỀ kiểm
    chứng được mô hình xử lý case khó này ra sao -- chỉ làm feature
    importance "trông đẹp hơn" mà không giải quyết gì.

    Cách này: CHỦ ĐỘNG giữ lại ~20% mẫu dương rơi đúng các mốc hash
    chuẩn, với tên biến chọn NGẪU NHIÊN BÌNH THƯỜNG (không ép gợi ý) --
    để đo được THẬT xem kênh varname_hint có đủ "cứu" các case này hay
    không. Đây là giới hạn CÓ THẬT của phương pháp (một chuỗi hex ngẫu
    nhiên 32 ký tự và một MD5 hash thật có entropy giống hệt nhau về mặt
    thống kê -- không thể phân biệt chỉ bằng entropy/độ dài), nên không
    thể "sửa" triệt để, chỉ có thể ĐO và báo cáo trung thực mức độ ảnh
    hưởng, xem phần in ra ở cuối stage3_generate_labels().
    """
    if rng.random() < 0.20:
        return rng.choice(sorted(_COMMON_HASH_LENGTHS))
    return rng.randint(low, high)


def generate_positive_value(rng):
    style = rng.choice(["random_hex_token", "random_base64_token", "human_password", "connection_string"])
    if style == "random_hex_token":
        value = _random_hex(rng, _random_hex_length_mixed(rng, 32, 64))
    elif style == "random_base64_token":
        value = _random_base64ish(rng, rng.randint(24, 48))
    elif style == "human_password":
        value = _random_human_password(rng)
    else:
        value = f"postgres://admin:{_random_base64ish(rng, 16)}@db.internal:5432/app"
    return value, style


def generate_hard_negative_value(rng):
    style = rng.choice(["git_sha", "uuid", "md5_hash", "sha256_hash", "base64_blob",
                         "placeholder", "known_placeholder_hash"])
    if style == "git_sha":
        value = _random_hex(rng, 40)
    elif style == "uuid":
        value = str(uuid.UUID(int=rng.getrandbits(128)))
    elif style == "md5_hash":
        value = _random_hex(rng, 32)
    elif style == "sha256_hash":
        value = _random_hex(rng, 64)
    elif style == "base64_blob":
        value = _random_base64ish(rng, rng.randint(40, 80))
    elif style == "known_placeholder_hash":
        # Style MỚI: dùng chính hash "nổi tiếng" (xem KNOWN_PLACEHOLDER_HASHES)
        # -- tạo dữ liệu huấn luyện cho đặc trưng is_known_placeholder_hash
        value = rng.choice(sorted(KNOWN_PLACEHOLDER_HASHES))
    else:
        # SỬA LỖI: "changeme123" (11 ký tự) bị loại vì dưới ngưỡng 12 -->
        # kéo dài thành "changeme123456"
        value = rng.choice(["your-api-key-here", "REPLACE_WITH_YOUR_SECRET",
                             "xxxxxxxxxxxxxxxxxxxx", "changeme123456"])
    return value, style


POSITIVE_VARNAMES_SUGGESTIVE = ["api_key", "secret_key", "password", "db_password", "auth_token",
                                 "access_token", "client_secret", "private_key", "session_secret"]


POSITIVE_VARNAMES_NEUTRAL = ["value", "data", "result", "config_value", "setting"]


HARD_NEG_VARNAMES_NEUTRAL = ["commit_hash", "checksum", "file_id", "session_id", "request_id",
                             "build_id", "etag", "content_hash", "revision"]


HARD_NEG_VARNAMES_SUGGESTIVE = ["cache_key", "lookup_key", "signing_key"]


LOW_ENTROPY_STYLES = {"uuid", "md5_hash", "placeholder"}


def pick_positive_varname(rng, style=None):
    return rng.choice(POSITIVE_VARNAMES_SUGGESTIVE) if rng.random() < 0.7 else rng.choice(POSITIVE_VARNAMES_NEUTRAL)


def pick_hard_negative_varname_for_style(rng, style):
    """
    SỬA LỖI đã bắt được qua test: style entropy thấp (uuid, md5, placeholder)
    cần tỉ lệ tên gợi ý CAO HƠN hẳn để còn cơ hội lọt vào tập ứng viên qua
    kênh varname -- bản đầu ghép ngẫu nhiên độc lập khiến "placeholder"
    biến mất 100% khỏi dữ liệu khi test thật.
    """
    if style in LOW_ENTROPY_STYLES:
        return rng.choice(HARD_NEG_VARNAMES_SUGGESTIVE) if rng.random() < 0.75 else rng.choice(HARD_NEG_VARNAMES_NEUTRAL)
    return rng.choice(HARD_NEG_VARNAMES_NEUTRAL) if rng.random() < 0.8 else rng.choice(HARD_NEG_VARNAMES_SUGGESTIVE)


# ================================================================================
# BỘ SINH v2 (SECRET_GENERATOR=v2) -- đa dạng hơn, bỏ các dấu vết nhân tạo đã đo được ở v1
# ================================================================================
# Vì sao có v2: strict-eval trên bộ v1 cho thấy (a) độ dài hex của mẫu dương lệch chuẩn còn mẫu âm hash thì
# chuẩn 32/40/64; (b) chuỗi kết nối dương luôn dài đúng 54 ký tự; (c) chỉ có 4 kiểu dương và 7 kiểu âm nên
# mô hình học thuộc kiểu. v2: 8 kiểu dương, 13 kiểu âm, độ dài hex của hai nhãn lấy từ CÙNG một tập, độ dài
# base64 hai nhãn cùng khoảng, chuỗi kết nối có độ dài thay đổi, có mẫu âm trông giống mẫu dương (URI không
# mật khẩu, UUID, chuỗi toàn vẹn của lockfile). v2 vẫn là dữ liệu tự sinh: KHÔNG thay thế được dữ liệu thật.
HEX_LENGTHS_V2 = (16, 20, 24, 32, 40, 48, 56, 64)
_WORDS = ["river", "stone", "maple", "cloud", "tiger", "ember", "falcon", "harbor", "violet", "copper",
          "meadow", "anchor", "lantern", "pebble", "thunder", "willow", "garden", "silver", "orange", "winter",
          "bridge", "coffee", "planet", "rocket", "canyon", "marble", "forest", "pepper", "castle", "island",
          "velvet", "button", "market", "shadow", "summer", "yellow", "window", "pillow", "carpet", "bottle"]
_CAMEL = ["get", "set", "user", "account", "profile", "order", "handler", "service", "manager", "builder",
          "config", "payment", "session", "request", "response", "factory", "client", "adapter", "parser",
          "render", "update", "create", "delete", "list", "item", "cache", "queue", "event", "token", "state"]
_HOSTS = ["db.internal", "cache.local", "mq.prod", "10.0.3.12", "pg-primary.svc", "redis-01.corp"]
_DBS = ["appdb", "orders", "analytics", "users", "billing", "inventory"]
_SCHEMES = {"postgres": 5432, "mysql": 3306, "mongodb": 27017, "redis": 6379, "amqp": 5672}
LOW_ENTROPY_STYLES_V2 = LOW_ENTROPY_STYLES | {"long_identifier", "url_path", "uri_no_credentials", "build_id",
                                              "hex_digest"}


def _random_alnum(rng, n):
    return "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(n))


def _random_hex_n(rng, n):
    return "".join(rng.choice("0123456789abcdef") for _ in range(n))


def generate_positive_value_v2(rng):
    style = rng.choice(["random_hex_token", "random_base64_token", "human_password", "connection_string",
                        "passphrase", "base32_secret", "prefixed_token", "uuid_key"])
    if style == "random_hex_token":
        return _random_hex_n(rng, rng.choice(HEX_LENGTHS_V2)), style
    if style == "random_base64_token":
        return "".join(rng.choice(string.ascii_letters + string.digits + "+/_-") for _ in range(rng.randint(20, 64))), style
    if style == "human_password":
        if rng.random() < 0.5:
            return rng.choice(_WORDS).capitalize() + rng.choice(_WORDS).capitalize() + str(rng.randint(10, 9999)) + rng.choice("!@#$%"), style
        return rng.choice(_WORDS).capitalize() + str(rng.randint(1000, 99999)) + rng.choice("!@#$%^&*"), style
    if style == "connection_string":
        scheme = rng.choice(sorted(_SCHEMES))
        user = rng.choice(["admin", "app", "svc", "root", "reporting", "web"])
        pw = _random_alnum(rng, rng.randint(8, 24))
        return f"{scheme}://{user}:{pw}@{rng.choice(_HOSTS)}:{_SCHEMES[scheme]}/{rng.choice(_DBS)}", style
    if style == "passphrase":
        return "-".join(rng.choice(_WORDS) for _ in range(rng.randint(3, 5))), style
    if style == "base32_secret":
        return "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ234567") for _ in range(rng.randint(16, 32))), style
    if style == "prefixed_token":
        while True:  # tránh trùng định dạng nhà cung cấp mà lớp regex đã bắt
            value = rng.choice(["api_", "tok_", "key-", "sec_", "live_", "prod-", "acc_", "svc-"]) + \
                _random_alnum(rng, rng.randint(20, 40))
            if match_known_format(value) is None:
                return value, style
    return str(uuid.UUID(int=rng.getrandbits(128), version=4)), "uuid_key"


def generate_hard_negative_value_v2(rng):
    style = rng.choice(["git_sha", "md5_hash", "sha256_hash", "hex_digest", "uuid", "base64_blob", "placeholder",
                        "known_placeholder_hash", "lockfile_integrity", "long_identifier", "url_path",
                        "uri_no_credentials", "build_id"])
    if style == "git_sha":
        return _random_hex_n(rng, 40), style
    if style == "md5_hash":
        return _random_hex_n(rng, 32), style
    if style == "sha256_hash":
        return _random_hex_n(rng, 64), style
    if style == "hex_digest":
        return _random_hex_n(rng, rng.choice(HEX_LENGTHS_V2)), style
    if style == "uuid":
        return str(uuid.UUID(int=rng.getrandbits(128), version=4)), style
    if style == "base64_blob":
        return "".join(rng.choice(string.ascii_letters + string.digits + "+/_-") for _ in range(rng.randint(20, 64))), style
    if style == "placeholder":
        return rng.choice(["changeme-changeme", "your-api-key-here", "REPLACE_ME_WITH_REAL_KEY",
                           "example-example-example", "xxxxxxxxxxxxxxxx"]), style
    if style == "known_placeholder_hash":
        return rng.choice(sorted(KNOWN_PLACEHOLDER_HASHES)), style
    if style == "lockfile_integrity":
        if rng.random() < 0.7:
            return "sha512-" + "".join(rng.choice(string.ascii_letters + string.digits + "+/") for _ in range(86)) + "==", style
        return "sha1-" + "".join(rng.choice(string.ascii_letters + string.digits + "+/") for _ in range(27)) + "=", style
    if style == "long_identifier":
        parts = [rng.choice(_CAMEL) for _ in range(rng.randint(3, 5))]
        if rng.random() < 0.5:
            return parts[0] + "".join(p.capitalize() for p in parts[1:]), style
        return "_".join(parts), style
    if style == "url_path":
        segs = "/".join(_random_alnum(rng, rng.randint(4, 10)).lower() for _ in range(rng.randint(2, 5)))
        return f"https://{rng.choice(['cdn.example.com', 'assets.example.org', 'static.cdn.net'])}/{segs}", style
    if style == "uri_no_credentials":
        scheme = rng.choice(sorted(_SCHEMES))
        return f"{scheme}://{rng.choice(_HOSTS)}:{_SCHEMES[scheme]}/{rng.choice(_DBS)}", style
    return f"build-{rng.randint(2022, 2026)}.{rng.randint(1, 12):02d}.{rng.randint(1, 28):02d}-{_random_hex_n(rng, 7)}", "build_id"


def pick_hard_negative_varname_for_style_v2(rng, style):
    """Cùng quy ước như v1 (nhiễu 80% tên trung tính; kiểu entropy thấp 75% tên gợi ý để vào được tập ứng viên)."""
    if style in LOW_ENTROPY_STYLES_V2:
        return rng.choice(HARD_NEG_VARNAMES_SUGGESTIVE if rng.random() < 0.75 else HARD_NEG_VARNAMES_NEUTRAL)
    return rng.choice(HARD_NEG_VARNAMES_NEUTRAL if rng.random() < 0.8 else HARD_NEG_VARNAMES_SUGGESTIVE)


def get_generators():
    """Chọn bộ sinh theo cfg.GENERATOR_VERSION (v1 mặc định, đã đóng băng)."""
    if cfg.GENERATOR_VERSION == "v2":
        return (generate_positive_value_v2, generate_hard_negative_value_v2, pick_positive_varname,
                pick_hard_negative_varname_for_style_v2)
    return (generate_positive_value, generate_hard_negative_value, pick_positive_varname,
            pick_hard_negative_varname_for_style)
