"""Giai đoạn 1 (lệnh fetch-repos): lấy danh sách repo qua GitHub API."""

import csv
import hashlib
import os
import subprocess
import time

import requests

from .config import cfg


# ================================================================================
# GIAI ĐOẠN 1: Lấy danh sách repo
# ================================================================================
def _gh_headers():
    headers = {"Accept": "application/vnd.github+json"}
    if cfg.GITHUB_TOKEN:
        headers["Authorization"] = f"Bearer {cfg.GITHUB_TOKEN}"
    return headers


def check_rate_limit():
    resp = requests.get(f"{cfg.GITHUB_API_BASE}/rate_limit", headers=_gh_headers())
    resp.raise_for_status()
    data = resp.json()
    search, core = data["resources"]["search"], data["resources"]["core"]
    for r, name in [(search, "Search API"), (core, "Core API  ")]:
        reset_str = time.strftime('%H:%M:%S', time.localtime(r['reset']))
        print(f"[rate_limit] {name}: còn {r['remaining']}/{r['limit']} request, reset lúc {reset_str}")
    if not cfg.GITHUB_TOKEN:
        print("[CẢNH BÁO] Chưa đặt GITHUB_TOKEN -- hạn mức thấp nhất (10 search/phút, "
              "60 core/giờ). Tạo tại https://github.com/settings/tokens rồi "
              "export GITHUB_TOKEN=ghp_xxx")
    return search["remaining"], core["remaining"]


def _wait_for_search_quota():
    """Nếu hạn mức Search API (10 call/phút khi không có token) đã hết thì chờ đến lúc reset
    rồi mới gọi tiếp. Gọi /rate_limit không tốn hạn mức."""
    try:
        data = requests.get(f"{cfg.GITHUB_API_BASE}/rate_limit", headers=_gh_headers(), timeout=20).json()
        search = data["resources"]["search"]
    except (requests.RequestException, KeyError, ValueError):
        return
    if search["remaining"] <= 0:
        wait = max(search["reset"] - time.time(), 0) + 2
        print(f"  [chờ] Hết hạn mức Search API, đợi {wait:.0f}s đến lúc reset...")
        time.sleep(wait)


def search_repos_stratified(language: str):
    """Mỗi ô (giấy phép x khoảng sao) lấy repo nhiều sao nhất trong ô; ô nào trống thì bù bằng repo
    tiếp theo của ngôn ngữ đó. Trả về tối đa len(giấy phép) x len(khoảng sao) repo."""
    chosen, spare = {}, []
    for lic in cfg.ALLOWED_LICENSES:
        for lo, hi in cfg.STAR_BANDS:
            query = f"language:{language} license:{lic} stars:{lo}..{hi} archived:false"
            params = {"q": query, "sort": "stars", "order": "desc", "per_page": 5}
            _wait_for_search_quota()
            resp = requests.get(f"{cfg.GITHUB_API_BASE}/search/repositories", headers=_gh_headers(), params=params)
            time.sleep(cfg.SEARCH_API_DELAY_SEC)
            if resp.status_code != 200:
                print(f"  [cảnh báo] {language}/{lic}/{lo}-{hi} lỗi {resp.status_code}: {resp.text[:120]}")
                continue
            items = resp.json().get("items", [])
            rows = [{"full_name": it["full_name"], "language": language, "license": lic,
                     "stars": it["stargazers_count"], "default_branch": it["default_branch"],
                     "html_url": it["html_url"]} for it in items]
            fresh = [r for r in rows if r["full_name"] not in chosen]
            if fresh:
                chosen[fresh[0]["full_name"]] = fresh[0]
                spare.extend(fresh[1:])
            else:
                print(f"  [thiếu] ô {language}/{lic}/{lo}-{hi} không có repo")
    target = len(cfg.ALLOWED_LICENSES) * len(cfg.STAR_BANDS)
    for r in spare:
        if len(chosen) >= target:
            break
        chosen.setdefault(r["full_name"], r)
    return list(chosen.values())[:target]


def search_repos_for_language(language: str, count: int):
    collected = {}
    for lic in cfg.ALLOWED_LICENSES:
        if len(collected) >= count:
            break
        query = f"language:{language} license:{lic} stars:{cfg.MIN_STARS}..{cfg.MAX_STARS} archived:false"
        params = {"q": query, "sort": "stars", "order": "desc", "per_page": 30}
        _wait_for_search_quota()
        resp = requests.get(f"{cfg.GITHUB_API_BASE}/search/repositories", headers=_gh_headers(), params=params)
        time.sleep(cfg.SEARCH_API_DELAY_SEC)
        if resp.status_code != 200:
            print(f"  [cảnh báo] query license={lic} lỗi {resp.status_code}: {resp.text[:200]}")
            continue
        for item in resp.json().get("items", []):
            full_name = item["full_name"]
            if full_name not in collected:
                collected[full_name] = {
                    "full_name": full_name, "language": language, "license": lic,
                    "stars": item["stargazers_count"], "default_branch": item["default_branch"],
                    "html_url": item["html_url"],
                }
            if len(collected) >= count:
                break
    return list(collected.values())[:count]


def get_latest_commit_sha(full_name: str, branch: str):
    """
    SỬA LỖI đã bắt được qua test: dùng `git ls-remote` thay vì REST API,
    vì REST API tốn hạn mức Core API (chỉ 60/giờ không token, dễ hết với
    30-40 repo). `git ls-remote` không tốn hạn mức GitHub API nào.
    """
    url = f"https://github.com/{full_name}.git"
    try:
        result = subprocess.run(["git", "ls-remote", url, "HEAD"],
                                 capture_output=True, text=True, timeout=15)
        time.sleep(0.3)
        if result.returncode != 0 or not result.stdout.strip():
            return None
        return result.stdout.split()[0]
    except subprocess.TimeoutExpired:
        return None


def assign_split(full_name: str) -> str:
    """Chia train/test DETERMINISTIC theo hash tên repo -- một repo luôn
    thuộc đúng một tập ở mọi lần chạy, tránh rò rỉ giữa train/test."""
    h = hashlib.sha256(f"{cfg.SPLIT_HASH_SALT}:{full_name}".encode()).hexdigest()
    bucket = int(h[:8], 16) / 0xFFFFFFFF
    return "test" if bucket < cfg.TEST_SPLIT_RATIO else "train"


def stage1_fetch_repos():
    search_remaining, _ = check_rate_limit()
    needed_max = len(cfg.TARGET_LANGUAGES) * len(cfg.ALLOWED_LICENSES) * len(cfg.STAR_BANDS)  # 36 truy vấn
    if search_remaining < 1:
        print("\n[LỖI] Search API đã hết hạn mức. Đặt GITHUB_TOKEN hoặc đợi reset rồi chạy lại.\n")
        return
    if search_remaining < needed_max:
        print(f"[INFO] Còn {search_remaining} call search, cần {needed_max}; chương trình sẽ tự chờ reset hạn mức.")

    all_repos = []
    for lang in cfg.TARGET_LANGUAGES:
        print(f"\n[stage1] Tìm repo ngôn ngữ {lang}...")
        repos = search_repos_stratified(lang)
        print(f"  -> tìm được {len(repos)} repo")
        all_repos.extend(repos)

    print(f"\n[stage1] Lấy commit SHA cố định cho {len(all_repos)} repo...")
    rows = []
    for repo in all_repos:
        sha = get_latest_commit_sha(repo["full_name"], repo["default_branch"])
        if sha is None:
            print(f"  [bỏ qua] Không lấy được commit SHA cho {repo['full_name']}")
            continue
        rows.append({**repo, "commit_sha": sha, "split": assign_split(repo["full_name"])})
        del rows[-1]["default_branch"]

    os.makedirs(cfg.DATA_DIR, exist_ok=True)
    with open(cfg.REPOS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["full_name", "language", "license", "stars",
                                                 "commit_sha", "split", "html_url"])
        writer.writeheader()
        writer.writerows(rows)

    train_n = sum(1 for r in rows if r["split"] == "train")
    test_n = sum(1 for r in rows if r["split"] == "test")
    print(f"\n[stage1] HOÀN TẤT: {len(rows)} repo -> {cfg.REPOS_CSV}")
    print(f"  train: {train_n}  |  test: {test_n} ({test_n/len(rows)*100:.1f}%, mục tiêu {cfg.TEST_SPLIT_RATIO*100:.0f}%)")
