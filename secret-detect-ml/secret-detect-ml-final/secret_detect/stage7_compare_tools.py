"""Giai đoạn 7 (lệnh compare-tools): so sánh với TruffleHog và gitleaks."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile

from .config import cfg
from .data_loader import load_labeled_data
from .manifest import write_manifest


# ================================================================================
# GIAI ĐOẠN 7: So sánh với các công cụ quét secret có sẵn (TruffleHog, gitleaks)
# ================================================================================
# Ý TƯỞNG: giai đoạn 3 để lại, trong PLANTED_CACHE_DIR, đúng bản sao từng repo
# đã chèn mẫu (không có .git). labeled.csv ghi sẵn repo/tệp/dòng của từng mẫu.
# Vì vậy chạy hai công cụ trên các bản sao này rồi đối chiếu theo (repo, tệp,
# dòng) cho phép chấm TruffleHog và gitleaks TRÊN ĐÚNG TẬP MẪU đã chấm cho
# phương pháp đề xuất -- cùng mẫu, cùng nhãn, không phải so số liệu từ hai
# nguồn khác nhau.
#
# CÁC ĐIỀU KIỆN CÔNG BẰNG (phải nêu trong báo cáo):
#   - Cả ba công cụ (gitleaks, TruffleHog, detect-secrets) chạy ở cấu hình MẶC ĐỊNH, không viết thêm luật.
#   - TruffleHog chạy với --no-verification: secret chèn vào là mẫu tự sinh,
#     không có hiệu lực thật nên bước xác thực qua API chắc chắn thất bại;
#     bật xác thực sẽ khiến kết quả bằng 0 theo thiết kế chứ không phản ánh
#     chất lượng phát hiện.
#   - Mẫu dương do chính đề tài sinh ra => mô hình đề xuất có thể có lợi thế
#     "cùng phân phối"; ML được chấm bằng dự đoán out-of-fold theo repo để
#     giảm (nhưng không loại bỏ) thiên lệch này.
#   - Chỉ quét thư mục làm việc, không quét lịch sử Git (cả hai công cụ đều
#     có thể quét lịch sử; đây là hạn chế cần nêu).
def _resolve_bin(name):
    return shutil.which(name) or (name if os.path.isfile(name) else None)


_REDACTED_RE = re.compile(r"^(.{3})\*\*\*(.{3}) \(len=(\d+)\)$", re.S)


def _value_matcher(value_redacted):
    """Dựng hàm kiểm tra một dòng có chứa giá trị khớp dạng che bớt hay không.
    Định dạng che bớt xem _redact(): >8 ký tự -> 3 đầu + *** + 3 cuối + (len=N);
    <=8 ký tự -> chỉ còn toàn dấu *, chỉ biết độ dài."""
    m = _REDACTED_RE.match(str(value_redacted))
    if m:
        pre, suf, n = m.group(1), m.group(2), int(m.group(3))
        pat = re.compile(re.escape(pre) + ".{%d}" % max(n - 6, 0) + re.escape(suf))
        return lambda line: pat.search(line) is not None
    n = len(str(value_redacted))
    if n and set(str(value_redacted)) == {"*"}:
        # giá trị ngắn: lấy token đứng ngay sau phép gán/dấu mở ngoặc/dấu nháy và so độ dài
        tok = re.compile(r"[\s:=(\"']+([^\s\"'),;]{%d})[\"'),;\s]" % n)
        return lambda line: tok.search(line + " ") is not None
    return lambda line: False


def resolve_lines_in_file(file_lines, samples):
    """Định vị lại số dòng THẬT của từng mẫu trong bản sao đã chèn.
    samples: list dict có varname, value_redacted, line (số dòng ĐÃ GHI, có thể lệch).
    Số dòng chỉ bị đẩy xuống (do các dòng chèn phía trên) nên chọn ứng viên nhỏ nhất
    >= số dòng đã ghi và chưa được mẫu khác nhận. Trả về list (dòng, trạng thái)
    với trạng thái 'ok' hoặc 'giu-nguyen' (không tìm được nên giữ số đã ghi)."""
    used, out = set(), [None] * len(samples)
    order = sorted(range(len(samples)), key=lambda i: int(samples[i]["line"]))
    for i in order:
        s = samples[i]
        rec = int(s["line"])
        match = _value_matcher(s["value_redacted"])
        var = str(s["varname"]) if str(s["varname"]) not in ("", "nan") else ""
        cands = [k + 1 for k, text in enumerate(file_lines)
                 if (not var or var in text) and match(text) and (k + 1) not in used]
        later = [c for c in cands if c >= rec]
        pick = min(later) if later else (min(cands, key=lambda c: abs(c - rec)) if cands else None)
        if pick is None:
            out[i] = (rec, "giu-nguyen")
        else:
            used.add(pick)
            out[i] = (pick, "ok")
    return out


def _rel(path, scan_dir):
    p = path if os.path.isabs(path) else os.path.join(scan_dir, path)
    return os.path.relpath(p, scan_dir).replace(os.sep, "/")


def run_gitleaks(binary, scan_dir):
    """Trả về (tập {(tệp tương đối, dòng)}, tổng số phát hiện) hoặc (None, 0) nếu lỗi."""
    with tempfile.TemporaryDirectory() as tmp:
        report = os.path.join(tmp, "gl.json")
        # gitleaks >= 8.19 dùng lệnh `dir`; bản cũ dùng `detect --no-git`.
        attempts = [
            [binary, "dir", scan_dir, "--report-format", "json", "--report-path", report,
             "--exit-code", "0", "--no-banner"],
            [binary, "detect", "--no-git", "--source", scan_dir, "--report-format", "json",
             "--report-path", report, "--exit-code", "0", "--no-banner"],
        ]
        for cmd in attempts:
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True,
                                      timeout=cfg.TOOL_TIMEOUT_SECONDS)
            except (OSError, subprocess.TimeoutExpired):
                return None, 0
            if proc.returncode == 0:
                data = []
                if os.path.exists(report):
                    with open(report, encoding="utf-8") as f:
                        txt = f.read().strip()
                    data = json.loads(txt) if txt else []
                hits = {(_rel(d["File"], scan_dir), int(d["StartLine"])) for d in data}
                return hits, len(data)
        return None, 0


def run_trufflehog(binary, scan_dir):
    cmd = [binary, "filesystem", scan_dir, "--json", "--no-verification", "--no-update"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=cfg.TOOL_TIMEOUT_SECONDS)
    except (OSError, subprocess.TimeoutExpired):
        return None, 0
    if proc.returncode not in (0, 183):  # 183 = có phát hiện khi dùng --fail
        return None, 0
    hits, total = set(), 0
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        fs = d.get("SourceMetadata", {}).get("Data", {}).get("Filesystem", {})
        if "file" not in fs:
            continue
        total += 1
        hits.add((_rel(fs["file"], scan_dir), int(fs.get("line", 0))))
    return hits, total


def run_detect_secrets(binary, scan_dir):
    """detect-secrets (Yelp): plugin entropy hex/base64 + từ khóa + nhiều bộ phát hiện định dạng.
    Chạy với thư mục làm việc là scan_dir để tên tệp trong kết quả là đường dẫn tương đối."""
    cmd = [binary, "scan", "--all-files", "."]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=scan_dir,
                              timeout=cfg.TOOL_TIMEOUT_SECONDS)
    except (OSError, subprocess.TimeoutExpired):
        return None, 0
    if proc.returncode != 0:
        return None, 0
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None, 0
    hits, total = set(), 0
    for fname, items in data.get("results", {}).items():
        rel = os.path.normpath(fname).replace(os.sep, "/")
        for it in items:
            total += 1
            hits.add((rel, int(it["line_number"])))
    return hits, total


def _counts(y_true, y_pred):
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    return tp, fp, fn, tn


def _prf(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def _oof_predictions(X, y, groups, feature_cols, seed=42):
    """Dự đoán out-of-fold của ML + quy tắc entropy thuần, cùng cấu hình với
    stage6_error_analysis (StratifiedGroupKFold, 200 cây, ngưỡng 0,5)."""
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.utils.class_weight import compute_class_weight

    n_splits = min(5, len(set(groups)))
    proba = np.zeros(len(y))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train_idx, val_idx in sgkf.split(X, y, groups):
        classes = np.unique(y[train_idx])
        weights = compute_class_weight(class_weight="balanced", classes=classes, y=y[train_idx])
        rf = RandomForestClassifier(n_estimators=200, max_depth=cfg.RF_MAX_DEPTH, min_samples_leaf=cfg.RF_MIN_SAMPLES_LEAF,
                                    class_weight=dict(zip(classes, weights)), random_state=seed)
        rf.fit(X[train_idx], y[train_idx])
        proba[val_idx] = rf.predict_proba(X[val_idx])[:, 1]
    ml_pred = (proba >= 0.5).astype(int)
    entropy_pred = (X[:, feature_cols.index("entropy")] >= cfg.ENTROPY_THRESHOLD_BASE64).astype(int)
    return ml_pred, entropy_pred


def stage7_compare_tools(seed=42):
    if not os.path.exists(cfg.LABELED_CSV):
        print(f"[LỖI] Thiếu {cfg.LABELED_CSV}. Chạy generate-labels trước.")
        return
    df, X, y, groups, feature_cols = load_labeled_data()
    if len(set(groups)) < 2:
        print("[LỖI] Cần ít nhất 2 repo trong labeled.csv để chấm ML out-of-fold.")
        return

    gl_bin = _resolve_bin(cfg.GITLEAKS_BIN)
    th_bin = _resolve_bin(cfg.TRUFFLEHOG_BIN)
    ds_bin = _resolve_bin(cfg.DETECT_SECRETS_BIN)
    tools = {}
    if gl_bin:
        tools["gitleaks"] = (gl_bin, run_gitleaks)
    else:
        print("[CẢNH BÁO] Không tìm thấy gitleaks (đặt GITLEAKS_BIN hoặc thêm vào PATH) -- bỏ qua.")
    if th_bin:
        tools["trufflehog"] = (th_bin, run_trufflehog)
    else:
        print("[CẢNH BÁO] Không tìm thấy trufflehog (đặt TRUFFLEHOG_BIN hoặc thêm vào PATH) -- bỏ qua.")
    if ds_bin:
        tools["detect-secrets"] = (ds_bin, run_detect_secrets)
    else:
        print("[CẢNH BÁO] Không tìm thấy detect-secrets (pip install detect-secrets, hoặc đặt DETECT_SECRETS_BIN) -- bỏ qua.")

    # Chạy từng công cụ trên bản sao đã chèn mẫu của từng repo
    repos = list(dict.fromkeys(df["repo"].tolist()))
    hits = {name: {} for name in tools}      # tool -> repo -> set((tệp, dòng))
    totals = {name: 0 for name in tools}
    missing_dirs = []
    # Chỉ quét các TỆP có chứa mẫu gán nhãn (sao chép sang thư mục tạm, giữ nguyên đường dẫn tương đối).
    # Lý do: bản sao đầy đủ của 36 kho nặng gần 1 GB và làm ba công cụ chạy rất chậm; việc chấm điểm chỉ
    # dùng các dòng có nhãn nên kết quả theo mẫu không đổi. Hệ quả cần nêu: số "cảnh báo ngoài tập mẫu"
    # chỉ đếm trong các tệp có mẫu, không phải toàn kho.
    files_by_repo = {}
    for row in df.itertuples():
        files_by_repo.setdefault(row.repo, set()).add(str(row.file).replace(os.sep, "/"))
    for repo in repos:
        full_dir = os.path.join(cfg.PLANTED_CACHE_DIR, hashlib.sha1(repo.encode()).hexdigest()[:12])
        if not os.path.isdir(full_dir):
            missing_dirs.append(repo)
            continue
        with tempfile.TemporaryDirectory() as scan_dir:
            for rel in files_by_repo.get(repo, ()):
                src = os.path.join(full_dir, rel)
                if os.path.isfile(src):
                    dst = os.path.join(scan_dir, rel)
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copy2(src, dst)
            for name, (binary, runner) in tools.items():
                h, n = runner(binary, scan_dir)
                if h is None:
                    print(f"[CẢNH BÁO] {name} lỗi khi quét {repo} -- repo này bị bỏ qua với công cụ đó.")
                    hits[name][repo] = None
                else:
                    hits[name][repo] = h
                    totals[name] += n
    if missing_dirs:
        print(f"[CẢNH BÁO] Thiếu bản sao đã chèn mẫu của {len(missing_dirs)} repo "
              f"(chạy lại generate-labels): {missing_dirs[:3]}...")

    # Định vị lại số dòng thật của từng mẫu trong bản sao (labeled.csv sinh trước khi
    # sửa lỗi lệch dòng ở repo_planting.py có số dòng sai; bước này sửa được cả hai trường hợp)
    df = df.copy()
    df["resolved_line"] = df["line"].astype(int)
    n_ok = n_keep = 0
    for (repo, fpath), grp in df.groupby(["repo", "file"], sort=False):
        scan_dir = os.path.join(cfg.PLANTED_CACHE_DIR, hashlib.sha1(repo.encode()).hexdigest()[:12])
        full = os.path.join(scan_dir, str(fpath))
        if not os.path.isfile(full):
            n_keep += len(grp)
            continue
        with open(full, encoding="utf-8", errors="ignore") as f:
            file_lines = f.read().split("\n")
        samples = [{"varname": r.varname, "value_redacted": r.value_redacted, "line": r.line}
                   for r in grp.itertuples()]
        for idx, (line_no, status) in zip(grp.index, resolve_lines_in_file(file_lines, samples)):
            df.at[idx, "resolved_line"] = line_no
            n_ok += status == "ok"
            n_keep += status != "ok"
    print(f"Định vị lại số dòng: {n_ok}/{len(df)} mẫu khớp theo nội dung, "
          f"{n_keep} mẫu giữ số dòng đã ghi (không định vị được).")

    # Dự đoán của từng phương pháp trên từng mẫu
    ml_pred, entropy_pred = _oof_predictions(X, y, groups, feature_cols, seed)
    preds = {"Entropy thuần": list(entropy_pred), "ML đề xuất": list(ml_pred)}
    for name in tools:
        col = []
        for row in df.itertuples():
            h = hits[name].get(row.repo)
            if h is None:
                col.append(0)
            else:
                col.append(1 if (str(row.file).replace(os.sep, "/"), int(row.resolved_line)) in h else 0)
        preds[name] = col

    yl = [int(v) for v in y]
    print(f"\n=== So sánh trên {len(yl)} mẫu gán nhãn ({sum(yl)} dương, {len(yl) - sum(yl)} âm) ===")
    print("(ML và entropy thuần: dự đoán out-of-fold; TruffleHog/gitleaks: cấu hình mặc định, "
          "TruffleHog --no-verification)\n")
    print(f"{'Phương pháp':<16}{'TP':>5}{'FP':>5}{'FN':>5}{'TN':>5}{'Precision':>11}{'Recall':>9}{'F1':>8}")
    for name, p in preds.items():
        tp, fp, fn, tn = _counts(yl, p)
        pr, rc, f1 = _prf(tp, fp, fn)
        print(f"{name:<16}{tp:>5}{fp:>5}{fn:>5}{tn:>5}{pr:>11.3f}{rc:>9.3f}{f1:>8.3f}")

    # Tách theo kiểu sinh mẫu: công cụ nào bắt được kiểu secret nào, báo nhầm kiểu nào
    styles = sorted(set(df["gen_style"].astype(str)))
    print("\n--- Tỉ lệ bắt được mẫu DƯƠNG theo kiểu sinh (recall) ---")
    for st in styles:
        idx = [i for i in range(len(yl)) if yl[i] == 1 and str(df["gen_style"].iloc[i]) == st]
        if not idx:
            continue
        cells = "  ".join(f"{name}={sum(preds[name][i] for i in idx)}/{len(idx)}" for name in preds)
        print(f"  {st:<22}{cells}")
    print("\n--- Số lần báo nhầm trên mẫu ÂM theo kiểu (false positive) ---")
    for st in styles:
        idx = [i for i in range(len(yl)) if yl[i] == 0 and str(df["gen_style"].iloc[i]) == st]
        if not idx:
            continue
        cells = "  ".join(f"{name}={sum(preds[name][i] for i in idx)}/{len(idx)}" for name in preds)
        print(f"  {st:<22}{cells}")

    # Cảnh báo ngoài tập mẫu: chỉ có ý nghĩa như thước đo độ ồn trên mã thật
    labeled_keys = {}
    for row in df.itertuples():
        labeled_keys.setdefault(row.repo, set()).add((str(row.file).replace(os.sep, "/"), int(row.resolved_line)))
    print("\n--- Cảnh báo NGOÀI tập mẫu gán nhãn, chỉ trong các tệp có mẫu (không có nhãn, chỉ đếm để đo độ ồn) ---")
    for name in tools:
        extra = 0
        for repo, h in hits[name].items():
            if h:
                extra += len(h - labeled_keys.get(repo, set()))
        print(f"  {name}: {extra} vị trí (tổng phát hiện thô: {totals[name]})")

    # Lưu từng mẫu để đưa vào báo cáo / vẽ hình
    out = df[["repo", "file", "line", "label", "gen_style"]].copy()
    for name, p in preds.items():
        out[name] = p
    out.to_csv(cfg.COMPARE_TOOLS_CSV, index=False)
    print(f"\nĐã lưu dự đoán từng mẫu: {cfg.COMPARE_TOOLS_CSV}")
    write_manifest("compare-tools", {"tools_run": list(tools)})
    print("\nLƯU Ý khi diễn giải: mẫu dương là mẫu tự sinh của đề tài (xem mục hạn chế); công cụ "
          "dùng luật mặc định và không quét lịch sử Git; TruffleHog bị tắt xác thực vì mẫu không có hiệu lực thật.")
