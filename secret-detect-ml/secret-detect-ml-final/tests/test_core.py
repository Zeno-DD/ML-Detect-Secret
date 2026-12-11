"""Kiểm thử đơn vị cho các thành phần cốt lõi. Chạy: python3 -m pytest tests -q"""

import json
import os

from secret_detect.config import cfg
from secret_detect.entropy import classify_charset, shannon_entropy
from secret_detect.patterns import is_known_placeholder_hash, match_known_format, varname_suggests_secret
from secret_detect.stage2_extract_candidates import extract_from_file
from secret_detect.stage7_compare_tools import resolve_lines_in_file


def test_entropy_known_values():
    assert shannon_entropy("aaaa") == 0.0
    assert abs(shannon_entropy("abcd") - 2.0) < 1e-9


def test_charset_classes():
    assert classify_charset("deadbeef" * 4) == "hex"
    assert classify_charset("hello world foo") == "free_text"
    assert classify_charset("Zm9vYmFyYmF6cXV4") == "token"


def test_regex_layer_recognises_known_formats():
    # Chuỗi đúng định dạng nhưng KHÔNG phải secret thật (ghép từ mảnh để công cụ quét không báo tệp này).
    samples = {
        "aws_access_key": "AKIA" + "IOSFODNN7EXAMPLE",
        "github_pat": "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8",
        "slack_token": "xoxb-" + "123456789012-123456789012-abcdefghijklmnopqrstuvwx",
        "stripe_live": "sk_live_" + "a1B2c3D4e5F6g7H8i9J0k1L2",
        "jwt": "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dBjftJeZ4CVPmB92K27uhbUJU1p1r_wW1gFWFOEjXk",
    }
    for name, value in samples.items():
        got = match_known_format(value)
        assert got is not None and got[0] == name, name
    assert match_known_format("just_a_plain_variable_name_value") is None


def test_varname_keywords_are_substring_matches_known_limitation():
    # Ghi lại GIỚI HẠN đã biết: khớp theo chuỗi con nên authorizationHeader cũng bị coi là gợi ý secret.
    assert varname_suggests_secret("api_key")
    assert not varname_suggests_secret("username")
    assert varname_suggests_secret("authorizationHeader")


def test_known_placeholder_hashes():
    assert is_known_placeholder_hash("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
    assert is_known_placeholder_hash("0" * 40)
    assert not is_known_placeholder_hash("9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08")


def test_resolve_lines_recovers_shifted_lines():
    lines = ["x = 1", 'api_key = "Qz8pLm2VrT9xKd4W"', "y = 2", 'password = "Summer2024!xyz"', "z = 3"]
    samples = [
        {"varname": "api_key", "value_redacted": "Qz8***d4W (len=16)", "line": 1},        # ghi lệch: thật ở dòng 2
        {"varname": "password", "value_redacted": "Sum***xyz (len=14)", "line": 3},     # ghi lệch: thật ở dòng 4
    ]
    resolved = [r[0] for r in resolve_lines_in_file(lines, samples)]
    assert resolved == [2, 4]


def test_extract_two_channels(tmp_path):
    f = tmp_path / "app.py"
    f.write_text('aws_key = "AKIA' + 'IOSFODNN7EXAMPLE"\n'
                 'token = "Qz8pLm2VrT9xKd4WbN7sYc1HgF5eJ3aU"\n'
                 'password = "Summer2024!xyz"\n'
                 'name = "just a normal string value"\n', encoding="utf-8")
    recs = extract_from_file(str(f), str(tmp_path))
    cats = {r["varname"]: r["category"] for r in recs}
    assert cats["aws_key"] == "known_format"
    assert cats["token"] == "ml_candidate"
    assert cats["password"] == "ml_candidate"
    assert "name" not in cats
    assert all("***" in r["value_redacted"] or set(r["value_redacted"].split(" ")[0]) == {"*"} for r in recs)


def test_scan_end_to_end_never_prints_raw_secrets(tmp_path, monkeypatch):
    from secret_detect.stage9_scan import scan_directory
    demo_labeled = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "labeled.csv")
    monkeypatch.setattr(cfg, "LABELED_CSV", demo_labeled)
    monkeypatch.setattr(cfg, "MODEL_PATH", str(tmp_path / "model.joblib"))
    monkeypatch.setattr(cfg, "RUN_MANIFEST_JSON", str(tmp_path / "manifest.json"))
    target = tmp_path / "repo"
    target.mkdir()
    secret = "Qz8pLm2VrT9xKd4WbN7sYc1HgF5eJ3aU"
    (target / "conf.py").write_text('aws_key = "AKIA' + 'IOSFODNN7EXAMPLE"\ntoken = "' + secret + '"\n', encoding="utf-8")
    findings, stats = scan_directory(str(target), quiet=True)
    assert stats["files"] == 1 and stats["known_format"] == 1
    assert any(d["layer"] == "regex" and d["provider"] == "aws_access_key" for d in findings)
    blob = json.dumps(findings)
    assert secret not in blob and ("AKIA" + "IOSFODNN7EXAMPLE") not in blob
    assert os.path.exists(cfg.MODEL_PATH)


def test_sample_generation_is_reproducible_across_processes():
    """Sinh mẫu với cùng hạt giống phải cho đúng cùng kết quả ở mọi lần chạy (đã sửa lỗi list(set(...)))."""
    import subprocess
    import sys
    code = (
        "import sys,random,hashlib\n"
        f"sys.path.insert(0,{os.path.dirname(os.path.dirname(os.path.abspath(__file__)))!r})\n"
        "from secret_detect.sample_generators import generate_positive_value, generate_hard_negative_value\n"
        "r=random.Random(42)\n"
        "v=[generate_positive_value(r) for _ in range(100)]+[generate_hard_negative_value(r) for _ in range(150)]\n"
        "print(hashlib.sha1(repr(v).encode()).hexdigest())\n"
    )
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           env={**os.environ, "PYTHONHASHSEED": str(h)}).stdout.strip() for h in (1, 2, 3)}
    assert len(outs) == 1 and "" not in outs


def test_structure_features_values():
    from secret_detect.entropy import structure_features
    f = structure_features("aA1!aA1!")
    assert f["frac_digit"] == 0.25 and f["frac_upper"] == 0.25 and f["frac_symbol"] == 0.25
    assert f["class_transition_rate"] == 1.0
    assert abs(f["unique_char_ratio"] - 0.5) < 1e-9
    assert structure_features("")["frac_digit"] == 0.0


def test_generator_v2_removes_fixed_length_artifacts():
    import random
    from secret_detect.sample_generators import HEX_LENGTHS_V2, generate_hard_negative_value_v2, generate_positive_value_v2
    r = random.Random(7)
    pos = [generate_positive_value_v2(r) for _ in range(600)]
    neg = [generate_hard_negative_value_v2(r) for _ in range(600)]
    assert len({s for _, s in pos}) == 8 and len({s for _, s in neg}) >= 12
    conn_lengths = {len(v) for v, s in pos if s == "connection_string"}
    assert len(conn_lengths) > 5                      # không còn dài cố định 54 ký tự như v1
    hex_pos = {len(v) for v, s in pos if s == "random_hex_token"}
    assert hex_pos <= set(HEX_LENGTHS_V2) and len(hex_pos) >= 6
