"""Bản ghi lần chạy (run manifest): phiên bản, hạt giống và mã băm dữ liệu để kết quả có thể kiểm lại."""

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time

from .config import cfg


def _sha256(path):
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _tool_version(binary, args):
    exe = shutil.which(binary) or (binary if os.path.isfile(binary) else None)
    if not exe:
        return None
    try:
        out = subprocess.run([exe] + args, capture_output=True, text=True, timeout=30)
        return (out.stdout or out.stderr).strip().splitlines()[0]
    except (OSError, subprocess.TimeoutExpired, IndexError):
        return None


def write_manifest(stage, extra=None):
    """Ghi/ cập nhật data/run_manifest.json. Mỗi lệnh thêm một mục dưới khóa `runs`."""
    import numpy
    import pandas
    import scipy
    import sklearn
    info = {
        "stage": stage,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {"scikit-learn": sklearn.__version__, "numpy": numpy.__version__,
                     "pandas": pandas.__version__, "scipy": scipy.__version__},
        "labeled_csv_sha256": _sha256(cfg.LABELED_CSV),
        "tools": {"gitleaks": _tool_version(cfg.GITLEAKS_BIN, ["version"]),
                  "trufflehog": _tool_version(cfg.TRUFFLEHOG_BIN, ["--version"]),
                  "detect-secrets": _tool_version(cfg.DETECT_SECRETS_BIN, ["--version"])},
    }
    if extra:
        info.update(extra)
    data = {"runs": []}
    if os.path.exists(cfg.RUN_MANIFEST_JSON):
        try:
            with open(cfg.RUN_MANIFEST_JSON, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            data = {"runs": []}
    data.setdefault("runs", []).append(info)
    with open(cfg.RUN_MANIFEST_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return info
