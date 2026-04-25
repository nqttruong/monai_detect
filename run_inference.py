"""
BUOC 3: Chay inference phat hien nodule tren CT DICOM that
Chay: python run_inference.py --dicom_dir /path/to/dicom/folder
"""

import os, sys, json, time, argparse, warnings, traceback
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore")

import torch
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))

import numpy as np
import monai.transforms as mt
from monai.bundle import ConfigParser
from monai.transforms import Compose
import SimpleITK as sitk
import pydicom


# ==============================================================
# 1. DICOM -> NIfTI
# ==============================================================

def load_dicom_series(dicom_dir: Path):
    dicom_dir = Path(dicom_dir)
    dcm_files = list(dicom_dir.glob("*.dcm")) or list(dicom_dir.rglob("*.dcm"))
    if not dcm_files:
        raise FileNotFoundError(f"Khong tim thay .dcm trong: {dicom_dir}")
    print(f"   Tim thay {len(dcm_files)} DICOM slices")

    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(str(dicom_dir))
    if not series_ids:
        raise ValueError(f"Khong phat hien DICOM series hop le trong {dicom_dir}")

    dicom_names = reader.GetGDCMSeriesFileNames(str(dicom_dir), series_ids[0])
    reader.SetFileNames(dicom_names)
    image = reader.Execute()

    volume  = sitk.GetArrayFromImage(image)   # (Z, Y, X)
    spacing = image.GetSpacing()              # (X, Y, Z) mm

    ds = pydicom.dcmread(dicom_names[0])
    meta = {
        "PatientID"  : getattr(ds, "PatientID",  "Unknown"),
        "StudyDate"  : getattr(ds, "StudyDate",  "Unknown"),
        "Modality"   : getattr(ds, "Modality",   "CT"),
        "SliceCount" : len(dicom_names),
        "Spacing_mm" : list(spacing),
        "VolumeShape": list(volume.shape),
    }
    print(f"   Volume: {volume.shape}  |  Spacing: {[f'{s:.2f}' for s in spacing]} mm")
    return volume, spacing, meta, image


def dicom_to_nifti(dicom_dir: Path, output_path: Path):
    volume, spacing, meta, sitk_image = load_dicom_series(dicom_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(sitk_image, str(output_path))
    print(f"   Saved NIfTI: {output_path}")
    return output_path, meta


# ==============================================================
# 2. Preprocessing
# ==============================================================

def get_preprocessing(target_spacing=(0.703125, 0.703125, 1.25)):
    def maybe_spacing(image):
        if not hasattr(image, "meta") or "pixdim" not in image.meta:
            return image
        current = image.meta["pixdim"][1:4].tolist()
        if any(abs(c - t) / t > 0.05 for c, t in zip(current, target_spacing)):
            return mt.Spacing(pixdim=target_spacing, mode="bilinear")(image)
        return image

    return Compose([
        mt.LoadImage(image_only=True),
        mt.EnsureChannelFirst(),
        mt.Orientation(axcodes="RAS"),
        mt.Lambda(maybe_spacing),
        mt.ScaleIntensityRange(a_min=-1024, a_max=300, b_min=0.0, b_max=1.0, clip=True),
        mt.ToTensor(),
    ])


# ==============================================================
# 3. Model + Inference
# ==============================================================

class NoduleDetector:
    def __init__(self, bundle_dir="model_weights"):
        self.bundle_path = Path(bundle_dir) / "lung_nodule_ct_detection"
        self._load_model()

    def _load_model(self):
        print("\nLoading pretrained model...")
        config_path = self.bundle_path / "configs" / "inference.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Khong tim thay config: {config_path}\nHay chay download_model.py truoc!")

        parser = ConfigParser()
        parser.read_config(str(config_path))
        parser["device"] = str(DEVICE)

        ckpt_files = list((self.bundle_path / "models").glob("*.pt"))
        if not ckpt_files:
            raise FileNotFoundError("Khong tim thay weights trong models/")
        ckpt_path = ckpt_files[0]

        self.network = parser.get_parsed_content("network")
        state_dict = torch.load(str(ckpt_path), map_location=DEVICE)
        if any(k.startswith("module.") for k in state_dict):
            state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        self.network.load_state_dict(state_dict)

        # FP16: tiet kiem ~50% VRAM, RTX 4070 ho tro tot
        if DEVICE.type == "cuda":
            self.network = self.network.half()
            print("   FP16 enabled (tiet kiem VRAM)")

        self.network.to(DEVICE).eval()

        # Override roi_size de tranh OOM tren GPU 8GB
        # Default bundle co the dung roi_size lon den (512,512,208)
        try:
            self.inferer = parser.get_parsed_content("inferer")
            if hasattr(self.inferer, "roi_size"):
                self.inferer.roi_size = [256, 256, 128]
                print("   Inferer roi_size -> [256, 256, 128]")
        except Exception:
            self.inferer = None

        print(f"   Model loaded: {ckpt_path.name}")
        if DEVICE.type == "cuda":
            print(f"   VRAM sau load: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    @torch.no_grad()
    def predict(self, nifti_path: Path, conf_threshold=0.3):
        print("\n   Preprocessing...")
        img = get_preprocessing()(str(nifti_path))
        img = img.unsqueeze(0)

        # Cast sang FP16 neu model dang half
        if DEVICE.type == "cuda" and next(self.network.parameters()).dtype == torch.float16:
            img = img.half()

        img = img.to(DEVICE)
        print(f"   Tensor: {list(img.shape)}  dtype={img.dtype}")

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
            free = (torch.cuda.get_device_properties(0).total_memory
                    - torch.cuda.memory_allocated()) / 1e9
            print(f"   VRAM free: {free:.2f} GB")

        print("   Running inference...")
        t0 = time.time()
        try:
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                out = self.inferer(inputs=img, network=self.network) if self.inferer else self.network(img)
        except torch.cuda.OutOfMemoryError:
            # Fallback CPU (~5-10 phut nhung khong OOM)
            print("   [!] CUDA OOM -- fallback CPU...")
            torch.cuda.empty_cache()
            self.network = self.network.float().cpu()
            img = img.float().cpu()
            with torch.no_grad():
                out = self.inferer(inputs=img, network=self.network) if self.inferer else self.network(img)
            # Tra model ve GPU cho lan sau
            if DEVICE.type == "cuda":
                self.network = self.network.half().to(DEVICE)

        print(f"   Done in {time.time()-t0:.1f}s")
        if DEVICE.type == "cuda":
            print(f"   VRAM sau inference: {torch.cuda.memory_allocated()/1e9:.2f} GB")

        return self._parse(out, conf_threshold)

    def _parse(self, outputs, thr):
        result = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
        boxes  = result.get("box",   result.get("boxes",  []))
        scores = result.get("score", result.get("scores", []))
        if isinstance(boxes,  torch.Tensor): boxes  = boxes.cpu().numpy()
        if isinstance(scores, torch.Tensor): scores = scores.cpu().numpy()

        detections = []
        for i, (box, score) in enumerate(zip(boxes, scores)):
            if score < thr:
                continue
            x1,y1,z1,x2,y2,z2 = box
            cx,cy,cz = (x1+x2)/2, (y1+y2)/2, (z1+z2)/2
            diam = float(max(x2-x1, y2-y1, z2-z1))
            detections.append({
                "id"          : i + 1,
                "score"       : float(score),
                "center_voxel": [float(cx), float(cy), float(cz)],
                "bbox_voxel"  : [float(v) for v in (x1,y1,z1,x2,y2,z2)],
                "diameter_mm" : diam,
                "lung_rads"   : classify_lung_rads(diam),
            })
        return detections


# ==============================================================
# 4. Lung-RADS 2022
# ==============================================================

def classify_lung_rads(d: float) -> str:
    if d < 6:   return "Lung-RADS 2 (Benign appearance)"
    if d < 8:   return "Lung-RADS 3 (Probably benign)"
    if d < 15:  return "Lung-RADS 4A (Suspicious)"
    return      "Lung-RADS 4B (Very suspicious)"


# ==============================================================
# 5. JPG visualization  -- 3 views per nodule + overview
# ==============================================================

_RADS_COLOR = {"2": (0.2,0.85,0.2), "3": (1.0,0.85,0.0), "4": (1.0,0.35,0.0)}

def _color(lung_rads):
    for k,c in _RADS_COLOR.items():
        if f"RADS {k}" in lung_rads: return c
    return (1.,1.,1.)

def _lung_window(v, wc=-600, ww=1500):
    lo, hi = wc-ww/2, wc+ww/2
    return (np.clip(v, lo, hi) - lo) / (hi - lo)

def _box(ax, x1, y1, x2, y2, color, label=""):
    import matplotlib.patches as patches
    ax.add_patch(patches.Rectangle(
        (x1,y1), x2-x1, y2-y1,
        linewidth=1.8, edgecolor=color, facecolor="none"))
    if label:
        ax.text(x1, max(y1-4,0), label, color=color, fontsize=7,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.65))

def save_nodule_jpgs(nifti_path: Path, detections: list,
                     output_dir: Path, patient_id: str) -> Path:
    """
    Xuat JPG:
      results/jpg/<patient_id>/overview.jpg       -- tat ca nodule tren 1 slice
      results/jpg/<patient_id>/nodule_01.jpg      -- axial / coronal / sagittal
      results/jpg/<patient_id>/nodule_02.jpg ...
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import nibabel as nib

    jpg_dir = output_dir / "jpg" / patient_id
    jpg_dir.mkdir(parents=True, exist_ok=True)

    # Load volume: nibabel -> (X,Y,Z), can chuyen -> (Z,Y,X)
    vol_xyz = nib.load(str(nifti_path)).get_fdata().astype(np.float32)
    vol = np.transpose(vol_xyz, (2, 1, 0))   # (Z, Y, X)
    Z, Y, X = vol.shape

    PAD = 50
    print(f"\n   Xuat JPG ({len(detections)} nodule)...")

    # ---- Overview -------------------------------------------------------
    if detections:
        avg_z = int(np.clip(np.mean([d["center_voxel"][2] for d in detections]), 0, Z-1))
        fig, ax = plt.subplots(figsize=(8,8), facecolor="black")
        ax.imshow(_lung_window(vol[avg_z]), cmap="gray", origin="upper")
        ax.set_title(f"Patient: {patient_id}   z={avg_z}   {len(detections)} nodule(s)",
                     color="white", fontsize=10, pad=6)
        ax.axis("off")
        for d in detections:
            x1,y1,z1,x2,y2,z2 = d["bbox_voxel"]
            if z1 <= avg_z <= z2:
                _box(ax, x1, y1, x2, y2, _color(d["lung_rads"]),
                     f"#{d['id']} {d['diameter_mm']:.1f}mm {d['score']:.0%}")
        plt.tight_layout(pad=0)
        plt.savefig(jpg_dir/"overview.jpg", dpi=150,
                    bbox_inches="tight", facecolor="black", quality=92)
        plt.close()
        print(f"      overview.jpg (z={avg_z})")

    # ---- Per-nodule 3-view ----------------------------------------------
    for d in detections:
        cx = int(np.clip(d["center_voxel"][0], 0, X-1))
        cy = int(np.clip(d["center_voxel"][1], 0, Y-1))
        cz = int(np.clip(d["center_voxel"][2], 0, Z-1))
        x1,y1,z1,x2,y2,z2 = d["bbox_voxel"]
        col = _color(d["lung_rads"])

        title = (f"#{d['id']}  {d['diameter_mm']:.1f} mm  "
                 f"score={d['score']:.2f}   {d['lung_rads']}")
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor="black")
        fig.suptitle(title, color="white", fontsize=9, y=1.02)

        # Axial (z=cz)
        ax = axes[0]
        ylo,yhi = max(0,cy-PAD), min(Y,cy+PAD)
        xlo,xhi = max(0,cx-PAD), min(X,cx+PAD)
        ax.imshow(_lung_window(vol[cz, ylo:yhi, xlo:xhi]), cmap="gray", origin="upper")
        _box(ax, x1-xlo, y1-ylo, x2-xlo, y2-ylo, col)
        ax.axhline(cy-ylo, color=col, lw=0.6, alpha=0.45)
        ax.axvline(cx-xlo, color=col, lw=0.6, alpha=0.45)
        ax.set_title(f"Axial  z={cz}", color="white", fontsize=9); ax.axis("off")

        # Coronal (y=cy)
        ax = axes[1]
        zlo,zhi  = max(0,cz-PAD), min(Z,cz+PAD)
        xlo2,xhi2 = max(0,cx-PAD), min(X,cx+PAD)
        ax.imshow(_lung_window(vol[zlo:zhi, cy, xlo2:xhi2]), cmap="gray", origin="upper")
        _box(ax, x1-xlo2, z1-zlo, x2-xlo2, z2-zlo, col)
        ax.axhline(cz-zlo, color=col, lw=0.6, alpha=0.45)
        ax.axvline(cx-xlo2, color=col, lw=0.6, alpha=0.45)
        ax.set_title(f"Coronal  y={cy}", color="white", fontsize=9); ax.axis("off")

        # Sagittal (x=cx)
        ax = axes[2]
        ylo2,yhi2 = max(0,cy-PAD), min(Y,cy+PAD)
        ax.imshow(_lung_window(vol[zlo:zhi, ylo2:yhi2, cx]), cmap="gray", origin="upper")
        _box(ax, y1-ylo2, z1-zlo, y2-ylo2, z2-zlo, col)
        ax.axhline(cz-zlo, color=col, lw=0.6, alpha=0.45)
        ax.axvline(cy-ylo2, color=col, lw=0.6, alpha=0.45)
        ax.set_title(f"Sagittal  x={cx}", color="white", fontsize=9); ax.axis("off")

        plt.tight_layout(pad=0.4)
        fname = f"nodule_{d['id']:02d}.jpg"
        plt.savefig(jpg_dir/fname, dpi=150,
                    bbox_inches="tight", facecolor="black", quality=92)
        plt.close()
        print(f"      {fname}  (z={cz}, y={cy}, x={cx})")

    print(f"   JPG saved: {jpg_dir}")
    return jpg_dir


# ==============================================================
# 6. Report  (JSON + TXT)
# ==============================================================

def generate_report(meta: dict, detections: list, output_path: Path):
    report = {
        "generated_at" : datetime.now().isoformat(),
        "patient"      : meta,
        "total_nodules": len(detections),
        "detections"   : detections,
        "summary"      : _summary(detections),
    }
    json_path = output_path.with_suffix(".json")
    txt_path  = output_path.with_suffix(".txt")
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    txt_path.write_text(_txt_report(meta, detections))
    print(f"\n   JSON : {json_path}")
    print(f"   Text : {txt_path}")
    return report

def _summary(detections):
    if not detections: return "Khong phat hien nodule nao."
    h = [d for d in detections if "4" in d["lung_rads"]]
    s = f"Phat hien {len(detections)} nodule."
    if h: s += f" {len(h)} nodule can chu y (Lung-RADS 4)."
    return s

def _txt_report(meta, detections):
    lines = [
        "="*60,
        "  BAO CAO PHAT HIEN NODULE PHOI (AUTO - AI ASSISTED)",
        "="*60,
        f"  Ngay tao  : {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"  BN        : {meta.get('PatientID','?')}",
        f"  Ngay chup : {meta.get('StudyDate','?')}",
        f"  Slices    : {meta.get('SliceCount','?')}",
        f"  Volume    : {meta.get('VolumeShape','?')}",
        "",
        f"  Tong nodule: {len(detections)}",
        "",
    ]
    if not detections:
        lines.append("  Khong phat hien nodule dang ngo.")
    else:
        for d in detections:
            lines += [
                f"  Nodule #{d['id']}",
                f"    Confidence : {d['score']:.1%}",
                f"    Duong kinh : {d['diameter_mm']:.1f} mm",
                f"    Vi tri     : {[f'{v:.0f}' for v in d['center_voxel']]}",
                f"    Phan loai  : {d['lung_rads']}",
                "",
            ]
    lines += ["="*60,
              "  KET QUA CHI MANG TINH THAM KHAO.",
              "  CAN BAC SI CHUYEN KHOA XAC NHAN.",
              "="*60]
    return "\n".join(lines)


# ==============================================================
# 7. Main pipeline
# ==============================================================

def find_patient_dirs(root: Path):
    if list(root.glob("*.dcm")): return [root]
    return [d for d in sorted(root.iterdir())
            if d.is_dir() and list(d.rglob("*.dcm"))]


def run_pipeline(dicom_dir, bundle_dir="model_weights",
                 output_dir="results", conf_threshold=0.3):
    dicom_root  = Path(dicom_dir)
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    patient_dirs = find_patient_dirs(dicom_root)
    print(f"\nTim thay {len(patient_dirs)} benh nhan")

    detector = NoduleDetector(bundle_dir=bundle_dir)
    all_results = []

    for i, pdir in enumerate(patient_dirs, 1):
        print(f"\n{'='*60}\n [{i}/{len(patient_dirs)}] {pdir.name}\n{'='*60}")
        try:
            nifti_path = output_root / "nifti" / f"{pdir.name}.nii.gz"
            nifti_path, meta = dicom_to_nifti(pdir, nifti_path)

            detections = detector.predict(nifti_path, conf_threshold)
            print(f"\n   Phat hien {len(detections)} nodule (>= {conf_threshold:.0%})")
            for d in detections:
                print(f"      #{d['id']}: {d['diameter_mm']:.1f}mm | "
                      f"score={d['score']:.2f} | {d['lung_rads']}")

            # Report
            rpath = output_root / "reports" / pdir.name
            rpath.parent.mkdir(parents=True, exist_ok=True)
            generate_report(meta, detections, rpath)

            # JPG
            save_nodule_jpgs(nifti_path, detections, output_root, pdir.name)

            all_results.append({"patient": pdir.name, "status": "success",
                                 "nodules": len(detections)})
        except Exception as e:
            traceback.print_exc()
            all_results.append({"patient": pdir.name, "status": "error", "error": str(e)})

    # Summary
    print(f"\n{'='*60}\n TONG KET\n{'='*60}")
    ok  = [r for r in all_results if r["status"] == "success"]
    err = [r for r in all_results if r["status"] == "error"]
    print(f" Thanh cong: {len(ok)}/{len(all_results)}")
    for r in ok:  print(f"   {r['patient']}: {r['nodules']} nodule(s)")
    for r in err: print(f"   LOI {r['patient']}: {r['error']}")
    print(f"\nKet qua: {output_root.resolve()}")
    (output_root / "summary.json").write_text(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dicom_dir",      required=True)
    ap.add_argument("--bundle_dir",     default="model_weights")
    ap.add_argument("--output_dir",     default="results")
    ap.add_argument("--conf_threshold", type=float, default=0.3)
    a = ap.parse_args()
    run_pipeline(a.dicom_dir, a.bundle_dir, a.output_dir, a.conf_threshold)