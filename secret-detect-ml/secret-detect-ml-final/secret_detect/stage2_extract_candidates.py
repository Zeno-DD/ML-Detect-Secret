"""Giai đoạn 2 (lệnh extract-candidates): sao chép đúng commit và trích ứng viên theo hai kênh."""

import csv
import hashlib
import os
import re
import subprocess
import time

from .config import cfg
from .entropy import STRUCTURE_FEATURES, structure_features, classify_charset, is_high_entropy_candidate, shannon_entropy
from .patterns import is_known_placeholder_hash, match_known_format, varname_suggests_secret


# ================================================================================
# GIAI ĐOẠN 2: Clone đúng commit + trích ứng viên 2 kênh
# ================================================================================
ASSIGNMENT_RE = re.compile(r"""(?P<varname>[A-Za-z_][A-Za-z0-9_\-]{0,40})\s*[:=]\s*["'](?P<value>[^"'\n]{8,200})["']""")


COMMENT_PREFIXES = ("#", "//", "/*", "*", "--")


def clone_at_commit(full_name: str, commit_sha: str, dest_dir: str) -> bool:
    """fetch --depth 1 origin <sha cố định> -- ĐÃ KIỂM CHỨNG GitHub cho
    phép fetch chính xác một SHA bất kỳ (không chỉ HEAD mới nhất)."""
    url = f"https://github.com/{full_name}.git"
    os.makedirs(dest_dir, exist_ok=True)
    try:
        subprocess.run(["git", "init", "-q"], cwd=dest_dir, check=True, capture_output=True)
        subprocess.run(["git", "remote", "add", "origin", url], cwd=dest_dir, check=True, capture_output=True)
        result = subprocess.run(["git", "fetch", "--depth", "1", "origin", commit_sha],
                                 cwd=dest_dir, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            print(f"  [lỗi fetch] {full_name}@{commit_sha[:8]}: {result.stderr.strip()[:200]}")
            return False
        subprocess.run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=dest_dir, check=True, capture_output=True)
        return True
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as e:
        print(f"  [lỗi git] {full_name}: {e}")
        return False


def iter_scannable_files(repo_dir: str, max_files=None):
    """max_files=None dùng giới hạn của cấu hình (200, cho việc dựng dữ liệu);
    max_files=0 là không giới hạn (dùng cho lệnh scan)."""
    limit = cfg.MAX_FILES_PER_REPO if max_files is None else max_files
    count = 0
    for root, dirs, files in os.walk(repo_dir):
        dirs[:] = [d for d in dirs if d not in cfg.SKIP_DIR_NAMES and not d.startswith(".git")]
        for fname in files:
            if limit and count >= limit:
                return
            ext = os.path.splitext(fname)[1].lower()
            if ext not in cfg.SCANNABLE_EXTENSIONS:
                continue
            fpath = os.path.join(root, fname)
            try:
                if os.path.getsize(fpath) > cfg.MAX_FILE_SIZE_BYTES:
                    continue
            except OSError:
                continue
            count += 1
            yield fpath


def looks_like_test_file(filepath: str) -> bool:
    lower = filepath.lower()
    return any(m in lower for m in ("test", "spec", "mock", "fixture", "example", "sample"))


def looks_like_comment_line(line: str) -> bool:
    return line.strip().startswith(COMMENT_PREFIXES)


def _redact(value: str) -> str:
    """KHÔNG lưu giá trị secret thật nguyên vẹn -- chỉ lưu dạng che bớt."""
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:3]}***{value[-3:]} (len={len(value)})"


def extract_from_file(filepath: str, repo_root: str):
    """
    Trích ứng viên từ MỘT file, 2 kênh phân loại:
      (a) known_format -- khớp regex định dạng đã biết, không cần ML
      (b) ml_candidate  -- entropy cao HOẶC tên biến gợi ý, cần ML phân xử

    GIỚI HẠN ĐÃ BIẾT: regex trích "tên_biến = giá trị" là heuristic,
    không phải parser cú pháp thật -- bỏ sót literal vị trí (positional)
    không có tên biến đi kèm.
    """
    rel_path = os.path.relpath(filepath, repo_root)
    is_test = looks_like_test_file(rel_path)
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
    except (UnicodeDecodeError, OSError):
        return []

    results = []
    for lineno, line in enumerate(lines, start=1):
        if len(line) > 2000:
            continue
        is_comment = looks_like_comment_line(line)
        for m in ASSIGNMENT_RE.finditer(line):
            varname, value = m.group("varname"), m.group("value")
            if not (cfg.MIN_CANDIDATE_LENGTH <= len(value) <= cfg.MAX_CANDIDATE_LENGTH):
                continue

            is_placeholder_hash = is_known_placeholder_hash(value)

            known = match_known_format(value)
            if known:
                results.append({
                    "category": "known_format", "provider": known[0],
                    "file": rel_path, "line": lineno, "varname": varname,
                    "value_redacted": _redact(value), "entropy": round(shannon_entropy(value), 3),
                    "charset": classify_charset(value), "is_test_file": is_test, "is_comment": is_comment,
                    "varname_hint": varname_suggests_secret(varname),
                    "is_known_placeholder_hash": is_placeholder_hash,
                    **structure_features(value),
                })
                continue

            entropy_hit = is_high_entropy_candidate(value, cfg.ENTROPY_THRESHOLD_HEX, cfg.ENTROPY_THRESHOLD_BASE64)
            varname_hit = varname_suggests_secret(varname)
            # Giá trị khớp hash nổi tiếng CŨNG được đưa vào tập ứng viên dù
            # entropy/varname không đạt -- để ML CÓ CƠ HỘI học dùng tín hiệu
            # is_known_placeholder_hash này (một mẫu âm rất rõ ràng).
            if entropy_hit or varname_hit or is_placeholder_hash:
                results.append({
                    "category": "ml_candidate", "provider": "",
                    "file": rel_path, "line": lineno, "varname": varname,
                    "value_redacted": _redact(value), "entropy": round(shannon_entropy(value), 3),
                    "charset": classify_charset(value), "is_test_file": is_test, "is_comment": is_comment,
                    "varname_hint": varname_hit, "is_known_placeholder_hash": is_placeholder_hash,
                    **structure_features(value),
                    "triggered_by": "placeholder_hash" if is_placeholder_hash and not (entropy_hit or varname_hit)
                                    else "entropy" if entropy_hit and not varname_hit
                                    else "varname" if varname_hit and not entropy_hit else "both",
                })
    return results


def stage2_extract_candidates():
    import pandas as pd
    if not os.path.exists(cfg.REPOS_CSV):
        print(f"[LỖI] Thiếu {cfg.REPOS_CSV}. Chạy stage fetch-repos trước.")
        return

    repos_df = pd.read_csv(cfg.REPOS_CSV)
    os.makedirs(cfg.REPO_CACHE_DIR, exist_ok=True)
    all_candidates = []
    stats = {"repos_ok": 0, "repos_failed": 0, "known_format": 0, "ml_candidate": 0}

    for _, row in repos_df.iterrows():
        full_name, commit_sha, split = row["full_name"], row["commit_sha"], row["split"]
        safe_name = hashlib.sha1(full_name.encode()).hexdigest()[:12]
        repo_dir = os.path.join(cfg.REPO_CACHE_DIR, safe_name)

        if os.path.exists(os.path.join(repo_dir, ".git")):
            print(f"[skip-clone] {full_name} đã có sẵn trong cache")
        else:
            print(f"[clone] {full_name} @ {commit_sha[:8]}...")
            if not clone_at_commit(full_name, commit_sha, repo_dir):
                stats["repos_failed"] += 1
                time.sleep(cfg.CLONE_DELAY_SEC)
                continue
            time.sleep(cfg.CLONE_DELAY_SEC)

        stats["repos_ok"] += 1
        file_count = 0
        for filepath in iter_scannable_files(repo_dir):
            file_count += 1
            for cand in extract_from_file(filepath, repo_dir):
                cand.update({"repo": full_name, "split": split, "language": row["language"]})
                all_candidates.append(cand)
                stats[cand["category"]] += 1
        print(f"  -> quét {file_count} file, tích lũy {len(all_candidates)} ứng viên")

    if not all_candidates:
        print("\n[LỖI] Không trích được ứng viên nào.")
        return

    fieldnames = ["repo", "split", "language", "category", "provider", "file", "line",
                  "varname", "value_redacted", "entropy", "charset", "is_test_file",
                  "is_comment", "varname_hint", "is_known_placeholder_hash", "triggered_by"] + STRUCTURE_FEATURES
    with open(cfg.CANDIDATES_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_candidates)

    print(f"\n[stage2] HOÀN TẤT -> {cfg.CANDIDATES_CSV}")
    print(f"  repo OK: {stats['repos_ok']}  |  lỗi: {stats['repos_failed']}  |  "
          f"known_format: {stats['known_format']}  |  ml_candidate: {stats['ml_candidate']}")
