"""Giao diện dòng lệnh."""

import argparse

from .stage1_fetch_repos import stage1_fetch_repos
from .stage2_extract_candidates import stage2_extract_candidates
from .stage3_generate_labels import stage3_generate_labels
from .stage5_train import stage5_train
from .stage5b_paired_ttest import stage5b_paired_ttest
from .stage6_error_analysis import stage6_error_analysis
from .stage7_compare_tools import stage7_compare_tools
from .stage8_strict_eval import stage8_strict_eval
from .stage9_scan import stage9_scan


# ================================================================================
# CLI
# ================================================================================
def main():
    parser = argparse.ArgumentParser(description="Pipeline nhận diện secret bằng học máy")
    parser.add_argument("stage", choices=["fetch-repos", "extract-candidates", "generate-labels",
                                           "train", "paired-ttest", "error-analysis", "compare-tools", "strict-eval", "scan", "all"])
    parser.add_argument("target", nargs="?", help="(scan) thư mục mã nguồn cần quét")
    parser.add_argument("--threshold", type=float, default=None, help="(scan) ngưỡng xác suất ML, mặc định 0,5")
    parser.add_argument("--json", dest="json_out", default=None, help="(scan) ghi kết quả ra file JSON")
    parser.add_argument("--retrain", action="store_true", help="(scan) huấn luyện lại mô hình từ labeled.csv")
    args = parser.parse_args()

    stages = {
        "fetch-repos": stage1_fetch_repos,
        "extract-candidates": stage2_extract_candidates,
        "generate-labels": stage3_generate_labels,
        "train": stage5_train,
        "paired-ttest": stage5b_paired_ttest,
        "error-analysis": stage6_error_analysis,
    }

    # compare-tools (cần công cụ ngoài), strict-eval và scan là bước mở rộng, KHÔNG nằm trong `all` (6 bước gốc).
    if args.stage == "scan":
        stage9_scan(args.target, args.threshold, args.json_out, args.retrain)
    elif args.stage == "compare-tools":
        stage7_compare_tools()
    elif args.stage == "strict-eval":
        stage8_strict_eval()
    elif args.stage == "all":
        for name, fn in stages.items():
            print(f"\n{'='*80}\n{name.upper()}\n{'='*80}")
            fn()
    else:
        stages[args.stage]()
