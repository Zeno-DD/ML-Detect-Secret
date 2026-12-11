"""Giai đoạn 9 (lệnh scan): quét một thư mục mã nguồn bằng pipeline ba lớp đã huấn luyện."""

import json
import os
import re

from .config import cfg
from .manifest import write_manifest
from .model_store import load_or_train
from .stage2_extract_candidates import extract_from_file, iter_scannable_files


# ================================================================================
# GIAI ĐOẠN 9: Quét thực tế
# ================================================================================
# Luồng đúng với kiến trúc ba lớp của đề tài:
#   lớp 1  regex định dạng đã biết -> báo trực tiếp (không qua ML)
#   lớp 2  ứng viên theo entropy / tên biến  } -> Random Forest phân xử (lớp 3)
# Chỉ in giá trị đã che bớt (3 ký tự đầu, 3 ký tự cuối) để không làm lộ thêm secret.
# GIỚI HẠN (nêu trong báo cáo): chỉ thấy các phép gán "tên = giá trị" (xem
# extract_from_file), quét thư mục làm việc chứ không quét lịch sử Git, và mô hình
# được huấn luyện trên mẫu dương tự sinh nên điểm xác suất không phải xác suất thật.
def _features(rec, feature_cols):
    m = re.search(r"len=(\d+)", rec["value_redacted"])
    length = float(m.group(1)) if m else float(len(rec["value_redacted"]))
    row = {"entropy": float(rec["entropy"]), "varname_hint": float(bool(rec["varname_hint"])),
           "is_test_file": float(bool(rec["is_test_file"])), "is_comment": float(bool(rec["is_comment"])),
           "is_known_placeholder_hash": float(bool(rec["is_known_placeholder_hash"])), "length": length}
    for c in feature_cols:
        if c not in row:
            row[c] = float(rec[c])      # đặc trưng cấu trúc v2 do extract_from_file tính sẵn
    return [row[c] for c in feature_cols]


def scan_directory(path, threshold=None, retrain=False, quiet=False):
    """Trả về (danh sách phát hiện, thống kê). Mỗi phát hiện là dict."""
    import numpy as np
    threshold = cfg.SCAN_THRESHOLD if threshold is None else threshold
    model, meta, trained_now = load_or_train(retrain=retrain)
    if trained_now and not quiet:
        print(f"[INFO] Đã huấn luyện và lưu mô hình mới: {cfg.MODEL_PATH} "
              f"({meta['n_samples']} mẫu, {meta['n_repos']} repo)")

    stats = {"files": 0, "known_format": 0, "ml_candidates": 0, "ml_flagged": 0}
    known, cands = [], []
    for fpath in iter_scannable_files(path, max_files=0):
        stats["files"] += 1
        for rec in extract_from_file(fpath, path):
            (known if rec["category"] == "known_format" else cands).append(rec)
    stats["known_format"], stats["ml_candidates"] = len(known), len(cands)

    findings = []
    for rec in known:
        note = "trong tệp kiểm thử" if rec["is_test_file"] else ("trong dòng chú thích" if rec["is_comment"] else "")
        findings.append({"layer": "regex", "provider": rec["provider"], "file": rec["file"], "line": rec["line"],
                         "varname": rec["varname"], "value_redacted": rec["value_redacted"],
                         "probability": None, "note": note})
    if cands:
        X = np.array([_features(r, meta["feature_cols"]) for r in cands])
        proba = model.predict_proba(X)[:, 1]
        for rec, p in zip(cands, proba):
            if p >= threshold:
                findings.append({"layer": "ml", "provider": "", "file": rec["file"], "line": rec["line"],
                                 "varname": rec["varname"], "value_redacted": rec["value_redacted"],
                                 "probability": round(float(p), 3), "note": ""})
                stats["ml_flagged"] += 1
    findings.sort(key=lambda d: (d["layer"] != "regex", -(d["probability"] or 1.0)))
    return findings, stats


def stage9_scan(path, threshold=None, json_out=None, retrain=False):
    if not path or not os.path.isdir(path):
        print(f"[LỖI] Cần một thư mục hợp lệ: python3 main.py scan <thư_mục>  (nhận '{path}')")
        return
    findings, stats = scan_directory(path, threshold, retrain)
    thr = cfg.SCAN_THRESHOLD if threshold is None else threshold
    print(f"\n=== Kết quả quét {os.path.abspath(path)} (ngưỡng ML {thr}) ===")
    for d in findings:
        if d["layer"] == "regex":
            extra = f"  [{d['note']}]" if d["note"] else ""
            print(f"  [REGEX {d['provider']}] {d['file']}:{d['line']}  {d['varname']} = {d['value_redacted']}{extra}")
        else:
            print(f"  [ML p={d['probability']:.2f}] {d['file']}:{d['line']}  {d['varname']} = {d['value_redacted']}")
    print(f"\nTệp đã quét: {stats['files']} | khớp định dạng đã biết: {stats['known_format']} | "
          f"ứng viên đưa vào ML: {stats['ml_candidates']} | ML báo là secret: {stats['ml_flagged']}")
    print("LƯU Ý: kết quả cần người xem lại; mô hình huấn luyện trên mẫu dương tự sinh, chưa kiểm chứng "
          "trên secret thật ngoài đời.")
    if json_out:
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump({"target": os.path.abspath(path), "threshold": thr, "stats": stats, "findings": findings},
                      f, ensure_ascii=False, indent=2)
        print(f"Đã lưu: {json_out}")
    write_manifest("scan", {"scan_target": os.path.abspath(path), "threshold": thr, "stats": stats})
