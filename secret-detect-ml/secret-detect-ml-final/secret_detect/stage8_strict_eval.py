"""Giai đoạn 8 (lệnh strict-eval): đánh giá nghiêm khắc mô hình học máy."""

import os

from .config import cfg
from .data_loader import load_labeled_data
from .manifest import write_manifest


# ================================================================================
# GIAI ĐOẠN 8: Đánh giá nghiêm khắc -- trả lời trước các câu hỏi khó của hội đồng
# ================================================================================
# MỤC ĐÍCH: các giai đoạn 5/5b/6 cho biết ML hơn entropy thuần bao nhiêu. Giai
# đoạn này kiểm tra xem con số đó có ĐÁNG TIN không, bằng sáu câu hỏi:
#   A. Ma trận nhầm lẫn và các thước đo ở ngưỡng 0,5 là gì?
#   B. Những quy tắc đơn giản KHÔNG cần học có đạt gần bằng ML không?
#      (nếu có, "dùng ML" không có giá trị thật.)
#   C. Bỏ từng đặc trưng thì F1 giảm bao nhiêu (ablation)? Random Forest có thật
#      sự cần thiết so với hồi quy logistic không?
#   D. Chênh lệch ML - entropy thuần có bền khi lấy mẫu lại THEO REPO không
#      (bootstrap theo cụm, thay cho t-test chỉ đổi hạt giống)?
#   E. Mô hình có đang học "luật của bộ sinh dữ liệu" thay vì đặc điểm của
#      secret thật không? (kiểm tra các dấu vết nhân tạo trong dữ liệu)
#   F. Kết quả thay đổi thế nào khi đổi ngưỡng phân loại?
#   G. Mô hình sai ở kiểu mẫu nào (bỏ sót kiểu secret nào, báo nhầm kiểu nào)?
#   H. Nếu tỉ lệ secret ngoài đời thấp hơn nhiều 31,6% của bộ dữ liệu, mô hình
#      sẽ tạo ra bao nhiêu cảnh báo sai trên mỗi secret thật (base rate)?
#   I. Mô hình có tổng quát hóa sang một KIỂU secret chưa từng thấy không? (giữ lại từng kiểu)
#   J. Dữ liệu có mẫu trùng lặp không, và loại trùng thì kết quả đổi thế nào?
# Cơ sở: danh mục "10 sai lầm" của Arp và cộng sự (USENIX Security 2022):
#   P6 baseline không phù hợp -> mục B; P3/P5 data snooping, chọn tham số bằng dữ
#   liệu kiểm tra -> ghi chú cuối; P4 tương quan giả -> mục C, E; P7 thước đo không
#   phù hợp (khuyến nghị MCC khi tỉ lệ dương bị thổi phồng do lấy mẫu) -> mục A;
#   P8 ngụy biện tỉ lệ nền -> mục H.
_STANDARD_HASH_LENGTHS = {32, 40, 64}


def _oof_proba(X, y, groups, seed, cols=None, model="rf"):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.utils.class_weight import compute_class_weight

    Xs = X if cols is None else X[:, cols]
    proba = np.zeros(len(y))
    sgkf = StratifiedGroupKFold(n_splits=min(5, len(set(groups))), shuffle=True, random_state=seed)
    for tr, va in sgkf.split(Xs, y, groups):
        classes = np.unique(y[tr])
        w = compute_class_weight(class_weight="balanced", classes=classes, y=y[tr])
        if model == "rf":
            clf = RandomForestClassifier(n_estimators=200, max_depth=cfg.RF_MAX_DEPTH, min_samples_leaf=cfg.RF_MIN_SAMPLES_LEAF,
                                         class_weight=dict(zip(classes, w)), random_state=seed)
        else:
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
        clf.fit(Xs[tr], y[tr])
        proba[va] = clf.predict_proba(Xs[va])[:, 1]
    return proba


def _prf(y, pred):
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return tp, fp, fn, tn, p, r, f1


def _line(name, y, pred):
    tp, fp, fn, tn, p, r, f1 = _prf(y, pred)
    print(f"  {name:<44}TP={tp:<4}FP={fp:<4}FN={fn:<4}TN={tn:<4}P={p:.3f}  R={r:.3f}  F1={f1:.3f}")
    return f1


def stage8_strict_eval(seed=42, n_boot=1000):
    import numpy as np
    from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

    if not os.path.exists(cfg.LABELED_CSV):
        print(f"[LỖI] Thiếu {cfg.LABELED_CSV}. Chạy generate-labels trước.")
        return
    df, X, y, groups, fc = load_labeled_data()
    n_groups = len(set(groups))
    if n_groups < 2:
        print("[LỖI] Cần ít nhất 2 repo.")
        return
    ix = {c: i for i, c in enumerate(fc)}
    thr = cfg.ENTROPY_THRESHOLD_BASE64
    print(f"=== ĐÁNH GIÁ NGHIÊM KHẮC: {len(y)} mẫu, {int(y.sum())} dương ({y.mean():.1%}), {n_groups} repo ===")
    if n_groups < 10:
        print(f"[CẢNH BÁO] Chỉ có {n_groups} repo: các khoảng tin cậy ở mục D gần như vô nghĩa.")

    proba = _oof_proba(X, y, groups, seed)
    pred = (proba >= 0.5).astype(int)
    ent_pred = (X[:, ix["entropy"]] >= thr).astype(int)

    print("\n[A] MÔ HÌNH ĐẦY ĐỦ (dự đoán out-of-fold, StratifiedGroupKFold theo repo, 200 cây, ngưỡng 0,5)")
    _line("Random Forest (6 đặc trưng)", y, pred)
    print(f"  ROC-AUC={roc_auc_score(y, proba):.3f}   PR-AUC={average_precision_score(y, proba):.3f}   "
          f"(mốc PR-AUC ngẫu nhiên = tỉ lệ dương = {y.mean():.3f})")
    print(f"  MCC (ML) = {matthews_corrcoef(y, pred):.3f};  MCC (entropy thuần) = {matthews_corrcoef(y, ent_pred):.3f}   "
          "(MCC được khuyến nghị khi tỉ lệ dương bị thổi phồng do cách lấy mẫu)")

    print("\n[B] QUY TẮC ĐƠN GIẢN KHÔNG CẦN HỌC (nếu một quy tắc gần bằng ML thì ML kém giá trị)")
    hint = X[:, ix["varname_hint"]] == 1
    length = X[:, ix["length"]]
    is_hex = (df["charset"].astype(str) == "hex").values
    nonstd_hex = is_hex & ~np.isin(length, list(_STANDARD_HASH_LENGTHS))
    known = X[:, ix["is_known_placeholder_hash"]] == 1
    rules = {
        f"entropy >= {thr} (baseline của đề tài)": ent_pred,
        "chỉ cần tên biến gợi ý secret": hint.astype(int),
        "entropy >= ngưỡng HOẶC tên biến gợi ý": (ent_pred.astype(bool) | hint).astype(int),
        "tên biến gợi ý VÀ không phải hash đã biết": (hint & ~known).astype(int),
        "chuỗi hex có độ dài KHÔNG chuẩn (khác 32/40/64)": nonstd_hex.astype(int),
        "(tên gợi ý HOẶC hex lạ) VÀ không phải hash đã biết": ((hint | nonstd_hex) & ~known).astype(int),
    }
    best_rule_f1 = max(_line(n, y, p) for n, p in rules.items())
    f1_ml = _prf(y, pred)[6]
    print(f"  -> F1 của ML = {f1_ml:.3f}; quy tắc đơn giản tốt nhất = {best_rule_f1:.3f} "
          f"(chênh {f1_ml - best_rule_f1:+.3f})")

    print("\n[C] ABLATION: bỏ từng đặc trưng / nhóm đặc trưng (cùng cách chia, cùng 200 cây)")
    base_pr = average_precision_score(y, proba)
    print(f"  {'đầy đủ':<44}F1={f1_ml:.3f}  PR-AUC={base_pr:.3f}")
    groups_def = {
        "chỉ đặc trưng hình dạng (entropy, length)": ["entropy", "length"],
        "chỉ đặc trưng ngữ cảnh (4 đặc trưng còn lại)": ["varname_hint", "is_test_file", "is_comment",
                                                         "is_known_placeholder_hash"],
    }
    for c in fc:
        groups_def[f"bỏ {c}"] = [k for k in fc if k != c]
    for name, cols in groups_def.items():
        p = _oof_proba(X, y, groups, seed, cols=[ix[c] for c in cols])
        f1 = _prf(y, (p >= 0.5).astype(int))[6]
        print(f"  {name:<44}F1={f1:.3f} ({f1 - f1_ml:+.3f})  PR-AUC={average_precision_score(y, p):.3f}")
    p_lr = _oof_proba(X, y, groups, seed, model="logreg")
    f1_lr = _prf(y, (p_lr >= 0.5).astype(int))[6]
    print(f"  {'hồi quy logistic (6 đặc trưng)':<44}F1={f1_lr:.3f} ({f1_lr - f1_ml:+.3f})  "
          f"PR-AUC={average_precision_score(y, p_lr):.3f}")

    print(f"\n[D] BOOTSTRAP THEO REPO ({n_boot} lần, lấy mẫu lại cả repo, KHÔNG huấn luyện lại)")
    rng = np.random.default_rng(seed)
    repos = np.array(sorted(set(groups)))
    by_repo = {r: np.where(groups == r)[0] for r in repos}
    diffs, f1s = [], []
    for _ in range(n_boot):
        pick = rng.choice(repos, size=len(repos), replace=True)
        idx = np.concatenate([by_repo[r] for r in pick])
        if len(set(y[idx])) < 2:
            continue
        a = _prf(y[idx], pred[idx])[6]
        b = _prf(y[idx], ent_pred[idx])[6]
        f1s.append(a)
        diffs.append(a - b)
    diffs, f1s = np.array(diffs), np.array(f1s)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(f"  F1(ML) - F1(entropy thuần): trung bình {diffs.mean():+.3f}, KTC 95% [{lo:+.3f}, {hi:+.3f}], "
          f"ML hơn trong {(diffs > 0).mean():.1%} lần lấy mẫu")
    lo2, hi2 = np.percentile(f1s, [2.5, 97.5])
    print(f"  F1(ML): KTC 95% [{lo2:.3f}, {hi2:.3f}]")

    print("\n[E] KIỂM TRA DẤU VẾT NHÂN TẠO TRONG DỮ LIỆU (mô hình có thể đang học luật của bộ sinh mẫu)")
    print(f"  P(tên biến gợi ý | dương) = {hint[y == 1].mean():.3f};  P(tên biến gợi ý | âm) = {hint[y == 0].mean():.3f}"
          f"   (bộ sinh đặt 0,7 cho dương)")
    if is_hex.any():
        pos_hex = is_hex & (y == 1)
        neg_hex = is_hex & (y == 0)
        if pos_hex.any() and neg_hex.any():
            print(f"  Mẫu hex dương có độ dài KHÔNG chuẩn: {nonstd_hex[pos_hex].mean():.1%}  |  "
                  f"mẫu hex âm có độ dài chuẩn 32/40/64: {(~nonstd_hex[neg_hex]).mean():.1%}")
            print("  (secret hex thật ngoài đời thường có độ dài chuẩn 32/40/64; nếu mẫu dương nhân tạo lại "
                  "thường lệch chuẩn thì `length` đang tách nhãn nhờ dấu vết của bộ sinh.)")
    for st in sorted(set(df["gen_style"].astype(str))):
        m = (df["gen_style"].astype(str) == st).values
        L = length[m]
        print(f"  {st:<24} n={int(m.sum()):<4} nhãn={int(y[m].mean() > 0.5)}  độ dài {int(L.min())}-{int(L.max())}  "
              f"entropy TB {X[m, ix['entropy']].mean():.2f}")

    print("\n[F] ĐỔI NGƯỠNG PHÂN LOẠI (ML)")
    for t in (0.3, 0.4, 0.5, 0.6, 0.7):
        _line(f"ngưỡng {t}", y, (proba >= t).astype(int))

    print("\n[G] KẾT QUẢ THEO KIỂU MẪU (ML, ngưỡng 0,5) -- 'real_negative' là phần DUY NHẤT lấy từ mã thật")
    for st in sorted(set(df["gen_style"].astype(str))):
        m = (df["gen_style"].astype(str) == st).values
        flagged = int(pred[m].sum())
        if y[m].mean() > 0.5:
            print(f"  {st:<24} dương: bắt được {flagged}/{int(m.sum())}")
        else:
            print(f"  {st:<24} âm:   báo nhầm {flagged}/{int(m.sum())}")

    print("\n[H] BASE RATE: SỐ CẢNH BÁO SAI TRÊN MỖI SECRET THẬT NẾU TỈ LỆ SECRET NGOÀI ĐỜI THẤP HƠN")
    real_neg = (df["gen_style"].astype(str) == "real_negative").values & (y == 0)
    for label, flagged_mask, base in (("ML đề xuất", pred, None), ("Entropy thuần", ent_pred, None)):
        tpr = flagged_mask[y == 1].mean()
        fpr_all = flagged_mask[y == 0].mean()
        fpr_real = flagged_mask[real_neg].mean() if real_neg.any() else float("nan")
        print(f"  {label}: TPR={tpr:.3f}; FPR trên mọi mẫu âm={fpr_all:.3f}; FPR trên mẫu âm THẬT={fpr_real:.3f}")
        for pi in (0.316, 0.05, 0.01, 0.001):
            fpr = fpr_real if fpr_real == fpr_real else fpr_all
            denom = tpr * pi + fpr * (1 - pi)
            prec = tpr * pi / denom if denom else 0.0
            ratio = fpr * (1 - pi) / (tpr * pi) if tpr * pi else float("inf")
            print(f"     nếu {pi:.1%} ứng viên là secret thật: precision ước tính = {prec:.3f}; "
                  f"khoảng {ratio:.1f} cảnh báo sai cho mỗi secret thật")
    print("  (dùng FPR của mẫu âm thật; ứng viên ngoài đời cũng đã qua bộ lọc regex/entropy nên đây chỉ là ước lượng thô.)")

    print("\nGHI CHÚ SNOOPING: số cây ở `train` được chọn bằng đường cong OOB trên TOÀN BỘ dữ liệu rồi mới "
          "đánh giá GroupKFold trên cùng dữ liệu (dạng 'k-fold cross-validation snooping' trong bảng 8 của Arp "
          "và cộng sự); stage 5b/6/8 cố định 200 cây. Nên nêu rõ, hoặc chọn tham số bằng vòng lồng.")

    print("\n[I] GIỮ LẠI TỪNG KIỂU MẪU RA KHỎI HUẤN LUYỆN (kiểm tra tổng quát hóa sang kiểu chưa từng thấy)")
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.utils.class_weight import compute_class_weight
    styles = df["gen_style"].astype(str).values

    def _fit(mask):
        cl = np.unique(y[mask])
        w = compute_class_weight(class_weight="balanced", classes=cl, y=y[mask])
        rf = RandomForestClassifier(n_estimators=200, max_depth=cfg.RF_MAX_DEPTH, min_samples_leaf=cfg.RF_MIN_SAMPLES_LEAF,
                                    class_weight=dict(zip(cl, w)), random_state=seed)
        return rf.fit(X[mask], y[mask])

    print("  Mẫu DƯƠNG: bắt được bao nhiêu khi kiểu đó vắng mặt lúc huấn luyện (so với khi có mặt, out-of-fold)")
    rec_unseen, fpr_unseen = [], []
    for st in sorted(set(styles[y == 1])):
        te = styles == st
        caught = int((_fit(~te).predict_proba(X[te])[:, 1] >= 0.5).sum())
        seen = int(pred[te].sum())
        rec_unseen.append(caught / int(te.sum()))
        print(f"    {st:<22} vắng mặt: {caught}/{int(te.sum())}   |   có mặt: {seen}/{int(te.sum())}")
    print("  Mẫu ÂM nhân tạo: báo nhầm bao nhiêu khi kiểu đó vắng mặt lúc huấn luyện (so với khi có mặt)")
    for st in sorted(set(styles[y == 0]) - {"real_negative"}):
        te = styles == st
        flagged = int((_fit(~te).predict_proba(X[te])[:, 1] >= 0.5).sum())
        seen = int(pred[te].sum())
        fpr_unseen.append(flagged / int(te.sum()))
        print(f"    {st:<22} vắng mặt: {flagged}/{int(te.sum())}   |   có mặt: {seen}/{int(te.sum())}")
    macro_rec, macro_fpr = float(np.mean(rec_unseen)), float(np.mean(fpr_unseen))
    print(f"  TÓM TẮT [I]: recall trung bình trên kiểu dương lạ = {macro_rec:.3f}; báo nhầm trung bình trên kiểu âm lạ "
          f"= {macro_fpr:.3f}; ĐIỂM CÂN BẰNG KIỂU LẠ = {(macro_rec + 1 - macro_fpr) / 2:.3f} (0,5 là tung đồng xu)")

    print("\n[J] KIỂM TRA MẪU TRÙNG LẶP (giá trị thật bị che nên dùng 'vân tay' thô)")
    fp_a = list(zip(styles, X[:, ix["length"]].astype(int), np.round(X[:, ix["entropy"]], 2)))
    fp_b = list(zip(df["varname"].astype(str), df["value_redacted"].astype(str)))
    from collections import Counter
    for name, fp in (("kiểu + độ dài + entropy", fp_a), ("tên biến + giá trị che bớt", fp_b)):
        cnt = Counter(fp)
        dup = sum(c - 1 for c in cnt.values() if c > 1)
        print(f"  Vân tay [{name}]: {dup}/{len(y)} mẫu ({dup / len(y):.1%}) trùng một mẫu khác")
    seen_fp, keep = set(), []
    for i, f in enumerate(fp_a):
        if f not in seen_fp:
            seen_fp.add(f)
            keep.append(i)
    keep = np.array(keep)
    if len(set(y[keep])) == 2 and len(set(groups[keep])) >= 2:
        p2 = _oof_proba(X[keep], y[keep], groups[keep], seed)
        pr2 = (p2 >= 0.5).astype(int)
        f1_all, mcc_all = _prf(y, pred)[6], matthews_corrcoef(y, pred)
        f1_dd, mcc_dd = _prf(y[keep], pr2)[6], matthews_corrcoef(y[keep], pr2)
        print(f"  Sau khi loại trùng theo vân tay [kiểu + độ dài + entropy]: còn {len(keep)}/{len(y)} mẫu")
        print(f"    F1  : {f1_all:.3f} -> {f1_dd:.3f}   |   MCC: {mcc_all:.3f} -> {mcc_dd:.3f}   (đánh giá lại bằng cùng cách chia theo kho)")

    write_manifest("strict-eval", {"seed": seed, "n_boot": n_boot})
    print("\nCÁCH ĐỌC: nếu [B] có quy tắc gần bằng ML, hoặc [C] cho thấy chỉ một đặc trưng gánh gần hết kết quả, "
          "hoặc [E] cho thấy dấu vết nhân tạo rõ, thì phải nêu thẳng trong báo cáo thay vì trình bày "
          "ROC-AUC như bằng chứng ML phát hiện secret thật.")
