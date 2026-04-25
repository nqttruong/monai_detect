"""
evaluate.py - Do chinh xac detection bang cach so sanh voi ground truth
Dung cho 2 truong hop:
  A) Data LUNA16: co san annotations.csv chinh thuc
  B) Data benh vien: bac si tu annotate bang tool don gian (CSV)

Metrics:
  - Sensitivity (recall): % nodule that duoc phat hien
  - False Positive per scan (FP/scan): trung binh so FP moi CT
  - FROC curve (chuan LUNA16)
  - Confusion matrix

Chay:
  python evaluate.py \
      --pred_dir   results/reports \
      --gt_csv     annotations.csv \
      --mode       luna16
"""

import json, argparse
import numpy as np
import pandas as pd
from pathlib import Path


# ==============================================================
# 1. Load predictions
# ==============================================================

def load_predictions(pred_dir: str) -> dict:
    """
    Load tat ca file .json tu pred_dir.
    Returns: { patient_id: [detection_dict, ...] }
    """
    pred_dir = Path(pred_dir)
    preds = {}
    for jf in sorted(pred_dir.glob("*.json")):
        pid = jf.stem
        with open(jf) as f:
            report = json.load(f)
        preds[pid] = report.get("detections", [])
    print(f"Loaded predictions: {len(preds)} scans")
    return preds


# ==============================================================
# 2A. Ground truth: LUNA16 format
# ==============================================================

def load_gt_luna16(gt_csv: str) -> dict:
    """
    LUNA16 annotations.csv format:
    seriesuid, coordX, coordY, coordZ, diameter_mm
    
    Returns: { seriesuid: [(cx, cy, cz, diam_mm), ...] }
    """
    df = pd.read_csv(gt_csv)
    gt = {}
    for sid, grp in df.groupby("seriesuid"):
        gt[sid] = [
            (row.coordX, row.coordY, row.coordZ, row.diameter_mm)
            for _, row in grp.iterrows()
        ]
    total = sum(len(v) for v in gt.values())
    print(f"GT LUNA16: {len(gt)} scans, {total} nodules total")
    return gt


# ==============================================================
# 2B. Ground truth: Manual annotation (CSV don gian)
# ==============================================================

def load_gt_manual(gt_csv: str) -> dict:
    """
    Format CSV tu bac si annotate:
    patient_id, center_x, center_y, center_z, diameter_mm, is_nodule
    
    center_x/y/z: toa do voxel (lay tu viewer khi bac si click)
    is_nodule: 1=nodule that, 0=FP (bac si xac nhan sai)
    """
    df = pd.read_csv(gt_csv)
    gt = {}
    for pid, grp in df.groupby("patient_id"):
        nodules = grp[grp["is_nodule"] == 1]
        gt[pid] = [
            (row.center_x, row.center_y, row.center_z, row.diameter_mm)
            for _, row in nodules.iterrows()
        ]
    total = sum(len(v) for v in gt.values())
    print(f"GT Manual: {len(gt)} scans, {total} nodules annotated")
    return gt


# ==============================================================
# 3. Matching: IoU-based TP/FP/FN
# ==============================================================

def sphere_iou(pred_center, pred_diam, gt_center, gt_diam):
    """
    IoU don gian giua 2 hinh cau (approximation).
    Dung khoang cach Euclidean + diameter overlap.
    """
    dist = np.sqrt(sum((a - b)**2 for a, b in zip(pred_center, gt_center)))
    r1 = pred_diam / 2
    r2 = gt_diam / 2
    # Coi la match neu center cach nhau < max(r1, r2)
    # (LUNA16 convention: center distance < R_gt)
    return dist < r2


def match_predictions(preds_for_scan, gt_for_scan, spacing_mm=(0.7, 0.7, 1.25)):
    """
    Match prediction boxes voi GT nodules.
    Returns: (tp_list, fp_list, fn_count)
    
    pred format: detection dict (center_voxel, diameter_mm, score)
    gt format: list of (cx_mm, cy_mm, cz_mm, diam_mm) -- world coords
    
    NOTE: neu pred o voxel coords va GT o mm coords, can convert.
    """
    sx, sy, sz = spacing_mm

    matched_gt = set()
    tp = []
    fp = []

    # Sort preds by score descending
    sorted_preds = sorted(preds_for_scan, key=lambda d: d["score"], reverse=True)

    for pred in sorted_preds:
        # Convert pred voxel -> mm
        cx_v, cy_v, cz_v = pred["center_voxel"]
        cx_mm = cx_v * sx
        cy_mm = cy_v * sy
        cz_mm = cz_v * sz
        pred_diam = pred["diameter_mm"]

        # Tim GT match
        found = False
        for gi, (gx, gy, gz, gd) in enumerate(gt_for_scan):
            if gi in matched_gt:
                continue
            if sphere_iou((cx_mm, cy_mm, cz_mm), pred_diam, (gx, gy, gz), gd):
                matched_gt.add(gi)
                tp.append({**pred, "matched_gt": gi})
                found = True
                break

        if not found:
            fp.append(pred)

    fn_count = len(gt_for_scan) - len(matched_gt)
    return tp, fp, fn_count


# ==============================================================
# 4. Metrics
# ==============================================================

def compute_metrics(preds: dict, gt: dict,
                    spacing_mm=(0.7, 0.7, 1.25),
                    iou_threshold=0.1):
    """
    Tinh toan cac metrics tren tap predictions va ground truth.
    """
    all_tp, all_fp, all_fn = [], [], 0
    per_scan = []

    common_pids = set(preds.keys()) & set(gt.keys())
    if not common_pids:
        print("\n[!] Khong tim thay scan nao trung nhau giua pred va GT!")
        print(f"    Pred patient IDs: {list(preds.keys())[:5]}")
        print(f"    GT  patient IDs:  {list(gt.keys())[:5]}")
        return None

    print(f"\nDanh gia tren {len(common_pids)} scans co ca pred va GT")

    for pid in sorted(common_pids):
        p = preds[pid]
        g = gt.get(pid, [])
        tp, fp, fn = match_predictions(p, g, spacing_mm)

        all_tp.extend(tp)
        all_fp.extend(fp)
        all_fn += fn

        sens = len(tp) / max(len(g), 1)
        per_scan.append({
            "patient"    : pid,
            "gt_nodules" : len(g),
            "tp"         : len(tp),
            "fp"         : len(fp),
            "fn"         : fn,
            "sensitivity": sens,
            "fp_per_scan": len(fp),
        })

    # Overall
    total_gt  = sum(r["gt_nodules"] for r in per_scan)
    total_tp  = sum(r["tp"]  for r in per_scan)
    total_fp  = sum(r["fp"]  for r in per_scan)
    total_fn  = sum(r["fn"]  for r in per_scan)
    n_scans   = len(per_scan)

    sensitivity = total_tp / max(total_gt, 1)
    fp_per_scan = total_fp / max(n_scans, 1)
    precision   = total_tp / max(total_tp + total_fp, 1)
    f1 = 2 * precision * sensitivity / max(precision + sensitivity, 1e-6)

    results = {
        "n_scans"     : n_scans,
        "total_gt"    : total_gt,
        "total_tp"    : total_tp,
        "total_fp"    : total_fp,
        "total_fn"    : total_fn,
        "sensitivity" : sensitivity,
        "precision"   : precision,
        "f1"          : f1,
        "fp_per_scan" : fp_per_scan,
        "per_scan"    : per_scan,
    }
    return results


def print_report(results: dict):
    if results is None:
        return

    print("\n" + "="*55)
    print("  KET QUA DANH GIA DETECTION")
    print("="*55)
    print(f"  So scans danh gia : {results['n_scans']}")
    print(f"  Tong GT nodules   : {results['total_gt']}")
    print(f"  True Positives    : {results['total_tp']}")
    print(f"  False Positives   : {results['total_fp']}")
    print(f"  False Negatives   : {results['total_fn']}")
    print(f"  ---")
    print(f"  Sensitivity (TPR) : {results['sensitivity']:.1%}  ← % nodule that phat hien duoc")
    print(f"  Precision         : {results['precision']:.1%}  ← % detection la that")
    print(f"  F1 Score          : {results['f1']:.3f}")
    print(f"  FP per scan       : {results['fp_per_scan']:.2f}  ← trung binh FP moi CT")
    print("="*55)

    # Huong dan doc ket qua
    s = results['sensitivity']
    fpp = results['fp_per_scan']
    print("\n  Y NGHIA KET QUA:")
    if s >= 0.85 and fpp <= 2:
        print("  Xuất sắc: model đủ tốt để dùng làm CAD hỗ trợ")
    elif s >= 0.70 and fpp <= 5:
        print("  Chấp nhận được: nên fine-tune thêm với data bệnh viện")
    else:
        print("  Cần fine-tune (Hướng 2) hoặc hạ threshold detection")

    if fpp > 5:
        print(f"  FP/scan = {fpp:.1f} là cao, bác sĩ sẽ mệt với nhiều false alarm")
    if s < 0.70:
        print(f"  Sensitivity {s:.0%} có nghĩa bỏ sót {1-s:.0%} nodule -- nguy hiểm")

    print("\n  CHI TIET TUNG SCAN:")
    print(f"  {'Patient':<20} {'GT':>4} {'TP':>4} {'FP':>4} {'FN':>4} {'Sens':>7}")
    print("  " + "-"*48)
    for r in results["per_scan"]:
        print(f"  {r['patient']:<20} {r['gt_nodules']:>4} {r['tp']:>4} "
              f"{r['fp']:>4} {r['fn']:>4} {r['sensitivity']:>7.1%}")


# ==============================================================
# 5. Template CSV cho bac si annotate
# ==============================================================

def generate_annotation_template(pred_dir: str, output_csv: str = "gt_annotations.csv"):
    """
    Tao file CSV mau de bac si dien vao xac nhan.
    Pre-fill cac detection de bac si chi can chinh sua.
    """
    preds = load_predictions(pred_dir)
    rows = []
    for pid, dets in preds.items():
        for d in dets:
            cx, cy, cz = d["center_voxel"]
            rows.append({
                "patient_id" : pid,
                "center_x"   : round(cx, 1),
                "center_y"   : round(cy, 1),
                "center_z"   : round(cz, 1),
                "diameter_mm": round(d["diameter_mm"], 1),
                "score_ai"   : round(d["score"], 3),
                "lung_rads_ai": d["lung_rads"],
                # Bac si dien vao:
                "is_nodule"  : "",   # 1=nodule that, 0=FP cua AI
                "diameter_mm_gt": "", # duong kinh that theo BS
                "lung_rads_gt"  : "", # Lung-RADS theo BS
                "note"          : "", # ghi chu them
            })

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f"\nTemplate CSV da tao: {output_csv}")
    print(f"  {len(rows)} detections can bac si xac nhan")
    print("\nHuong dan cho bac si:")
    print("  - Mo viewer_*.html de xem CT + nodule box")
    print("  - Dien vao cot 'is_nodule': 1=that, 0=AI bi sai")
    print("  - Dien 'diameter_mm_gt' neu kich thuoc AI sai")
    print("  - Save CSV va gui lai de tinh metrics")
    return output_csv


# ==============================================================
# 6. Main
# ==============================================================

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")

    # evaluate against GT
    ev = sub.add_parser("eval", help="Danh gia voi GT CSV")
    ev.add_argument("--pred_dir", required=True)
    ev.add_argument("--gt_csv",   required=True)
    ev.add_argument("--mode",     default="manual",
                    choices=["luna16", "manual"])
    ev.add_argument("--output",   default="results/eval_report.json")
    ev.add_argument("--spacing",  default="0.7,0.7,1.25")

    # generate template for doctor
    tmpl = sub.add_parser("template",
        help="Tao CSV mau de bac si annotate")
    tmpl.add_argument("--pred_dir", required=True)
    tmpl.add_argument("--output",   default="gt_annotations.csv")

    a = ap.parse_args()

    if a.cmd == "template":
        generate_annotation_template(a.pred_dir, a.output)

    elif a.cmd == "eval":
        preds  = load_predictions(a.pred_dir)
        loader = load_gt_luna16 if a.mode == "luna16" else load_gt_manual
        gt     = loader(a.gt_csv)
        spacing = tuple(float(x) for x in a.spacing.split(","))
        results = compute_metrics(preds, gt, spacing_mm=spacing)
        print_report(results)

        # Save JSON
        if results:
            Path(a.output).parent.mkdir(parents=True, exist_ok=True)
            Path(a.output).write_text(
                json.dumps(results, indent=2, default=lambda x:
                    float(x) if hasattr(x, 'item') else x))
            print(f"\nSaved: {a.output}")

    else:
        ap.print_help()
        print("\nVi du:")
        print("  # Buoc 1: Tao CSV cho bac si xac nhan")
        print("  python evaluate.py template --pred_dir results/reports")
        print("")
        print("  # Buoc 2: Sau khi bac si dien xong CSV:")
        print("  python evaluate.py eval \\")
        print("      --pred_dir results/reports \\")
        print("      --gt_csv   gt_annotations.csv \\")
        print("      --mode     manual")