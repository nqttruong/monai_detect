"""
run_inference_v2.py - Fix OOM cho GPU 8GB
Thay doi chinh:
  1. Lung ROI crop truoc inference (giam volume ~60%)
  2. Z-chunking: chia volume theo chieu z, chay GPU tung chunk
  3. NMS tren ket qua gop lai
  4. Khong fallback CPU (se bi killed)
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
# 1. DICOM -> volume numpy (HU)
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
        raise ValueError("Khong phat hien DICOM series hop le")

    dicom_names = reader.GetGDCMSeriesFileNames(str(dicom_dir), series_ids[0])
    reader.SetFileNames(dicom_names)
    image = reader.Execute()

    volume  = sitk.GetArrayFromImage(image).astype(np.float32)  # (Z, Y, X) HU
    spacing = image.GetSpacing()                                  # (X, Y, Z) mm

    ds = pydicom.dcmread(dicom_names[0])
    meta = {
        "PatientID"  : getattr(ds, "PatientID",  "Unknown"),
        "StudyDate"  : getattr(ds, "StudyDate",  "Unknown"),
        "Modality"   : getattr(ds, "Modality",   "CT"),
        "SliceCount" : len(dicom_names),
        "Spacing_mm" : list(spacing),
        "VolumeShape": list(volume.shape),
    }
    print(f"   Volume: {volume.shape}  Spacing: {[f'{s:.2f}' for s in spacing]} mm")
    return volume, spacing, meta, image


def dicom_to_nifti(dicom_dir: Path, output_path: Path):
    volume, spacing, meta, sitk_image = load_dicom_series(dicom_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(sitk_image, str(output_path))
    print(f"   Saved NIfTI: {output_path}")
    return volume, spacing, meta, output_path


# ==============================================================
# 2. Lung ROI crop -- giam volume xuong ~60%
# ==============================================================

def crop_lung_roi(volume_hu: np.ndarray, padding: int = 20):
    """
    Tim bounding box phoi -> crop + pad.
    Thu nhieu threshold range de handle cac kieu HU khac nhau.
    """
    from scipy import ndimage

    Z, Y, X = volume_hu.shape
    hu_min, hu_max = volume_hu.min(), volume_hu.max()
    print(f"   HU range: [{hu_min:.0f}, {hu_max:.0f}]")

    # Thu cac range HU khac nhau (CT chuan, CT da normalize, CT co offset)
    lung_mask = None
    for lo, hi in [(-900, -300), (-800, -200), (-1000, -100)]:
        mask = (volume_hu > lo) & (volume_hu < hi)
        if mask.sum() > 10000:  # it nhat 10k voxels
            lung_mask = mask
            print(f"   Lung threshold: HU in [{lo}, {hi}]  ({mask.sum()} voxels)")
            break

    # Neu khong tim duoc phoi qua HU -> thu body crop (loai khong khi ngoai body)
    if lung_mask is None or lung_mask.sum() < 10000:
        print("   [warn] HU lung threshold khong hieu qua, thu body crop...")
        # Body: loai khong khi ngoai co the (HU < -500 o vung ngoai)
        body_mask = volume_hu > -500
        # Giong field-of-view: cat bot 15% mep Y va X
        trim_y = int(Y * 0.15); trim_x = int(X * 0.15)
        lung_mask = np.zeros_like(body_mask)
        lung_mask[:, trim_y:Y-trim_y, trim_x:X-trim_x] =             body_mask[:, trim_y:Y-trim_y, trim_x:X-trim_x]

    # Morphological closing de fill holes
    try:
        lung_mask = ndimage.binary_closing(
            lung_mask, structure=np.ones((3,3,3)), iterations=2)
    except Exception:
        pass

    coords = np.where(lung_mask)
    if len(coords[0]) == 0:
        print("   [warn] Khong crop duoc, dung full volume")
        return volume_hu, (slice(0,Z), slice(0,Y), slice(0,X))

    z0 = max(0, int(coords[0].min()) - padding)
    z1 = min(Z, int(coords[0].max()) + padding)
    y0 = max(0, int(coords[1].min()) - padding)
    y1 = min(Y, int(coords[1].max()) + padding)
    x0 = max(0, int(coords[2].min()) - padding)
    x1 = min(X, int(coords[2].max()) + padding)

    roi  = (slice(z0,z1), slice(y0,y1), slice(x0,x1))
    crop = volume_hu[roi]
    pct  = crop.size / volume_hu.size * 100
    print(f"   Lung ROI: {list(volume_hu.shape)} -> {list(crop.shape)} ({pct:.0f}%)")
    print(f"   ROI: z={z0}:{z1}  y={y0}:{y1}  x={x0}:{x1}")
    return crop, roi


# ==============================================================
# 3. Preprocessing (cho 1 patch)
# ==============================================================

def preprocess_volume(volume_hu: np.ndarray) -> torch.Tensor:
    """
    Normalize HU -> [0,1], tra ve tensor (1,1,Z,Y,X) float16.
    Khong dung monai Spacing vi spacing da dung (SimpleITK doc dung).
    """
    v = np.clip(volume_hu, -1024, 300).astype(np.float32)
    v = (v - (-1024)) / (300 - (-1024))     # -> [0, 1]
    t = torch.from_numpy(v)                  # (Z, Y, X)
    t = t.unsqueeze(0).unsqueeze(0)          # (1, 1, Z, Y, X)
    return t


# ==============================================================
# 4. Model
# ==============================================================

class NoduleDetector:
    def __init__(self, bundle_dir="model_weights", ckpt_override=None):
        self.bundle_path  = Path(bundle_dir) / "lung_nodule_ct_detection"
        self.ckpt_override = ckpt_override
        self._load_model()

    def _load_model(self):
        print("\nLoading pretrained model...")
        config_path = self.bundle_path / "configs" / "inference.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Config khong ton tai: {config_path}")

        # Them bundle scripts vao sys.path de import RetinaNetInferer
        scripts_dir = self.bundle_path / "scripts"
        if scripts_dir.exists() and str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
            print(f"   Added to sys.path: {scripts_dir}")

        parser = ConfigParser()
        parser.read_config(str(config_path))
        parser["device"] = str(DEVICE)

        if self.ckpt_override and Path(self.ckpt_override).exists():
            ckpt_path = Path(self.ckpt_override)
            print(f"   Using override ckpt: {ckpt_path}")
        else:
            ckpt_files = list((self.bundle_path / "models").glob("*.pt"))
            if not ckpt_files:
                raise FileNotFoundError("Khong tim thay weights .pt")
            ckpt_path = ckpt_files[0]

        self.network = parser.get_parsed_content("network")
        sd = torch.load(str(ckpt_path), map_location=DEVICE)
        if any(k.startswith("module.") for k in sd):
            sd = {k.replace("module.", ""): v for k, v in sd.items()}
        self.network.load_state_dict(sd)

        if DEVICE.type == "cuda":
            self.network = self.network.half()
        self.network.to(DEVICE).eval()

        # Thu load inferer tu config (voi sys.path da duoc set)
        self.inferer = None
        try:
            self.inferer = parser.get_parsed_content("inferer")
            print(f"   Inferer loaded: {type(self.inferer).__name__}")
        except Exception:
            # Inferer khong load duoc -> dung MONAI RetinaNetDetector truc tiep
            # Lay detector tu config (bao gom anchor generator + NMS)
            try:
                self.detector = parser.get_parsed_content("detector")
                self.detector.to(DEVICE)
                if DEVICE.type == "cuda":
                    self.detector.network = self.detector.network.half()
                self.detector.eval()          # <- phai goi tren detector, khong phai .network
                self.inferer = "detector"     # sentinel
                print("   Dung RetinaNetDetector direct inference")
            except Exception as e2:
                print(f"   [warn] Chi dung network forward: {e2}")
                self.inferer = None

        print(f"   Weights: {ckpt_path.name}")
        print(f"   VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB")
        # XY resize ratio (512->256), se dung khi forward
        self.xy_scale = 1.0  # set trong forward_chunk

    @torch.no_grad()
    def forward_chunk(self, chunk_tensor: torch.Tensor) -> list:
        """
        Forward 1 chunk (1,1,Zc,Y,X) qua model.
        - Resize XY 512->256 de tiet kiem VRAM (4x it hon)
        - Scale box coords ngược lai sau inference
        Tra ve list (box_in_chunk_space, score).
        """
        # Resize XY neu qua lon (> 320)
        orig_shape = chunk_tensor.shape  # (1,1,Z,Y,X)
        Y, X = orig_shape[-2], orig_shape[-1]
        target_xy = 256
        self.xy_scale = 1.0

        if Y > target_xy or X > target_xy:
            scale = target_xy / max(Y, X)
            new_Y = int(Y * scale)
            new_X = int(X * scale)
            chunk_tensor = torch.nn.functional.interpolate(
                chunk_tensor.float(),
                size=(orig_shape[2], new_Y, new_X),
                mode="trilinear", align_corners=False,
            )
            self.xy_scale = 1.0 / scale  # de scale box coords ngược lai
            print(f"      Resize XY: ({Y},{X}) -> ({new_Y},{new_X})  scale={scale:.3f}")

        if DEVICE.type == "cuda":
            chunk_tensor = chunk_tensor.half()
        chunk_tensor = chunk_tensor.to(DEVICE)

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

        with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
            if self.inferer == "detector":
                # RetinaNetDetector can o eval() mode moi chay inference duoc
                self.detector.eval()
                out = self.detector(chunk_tensor)
            elif self.inferer and self.inferer != "detector":
                out = self.inferer(inputs=chunk_tensor, network=self.network)
            else:
                out = self.network(chunk_tensor)

        # Normalize output: lay phan tu dau (batch=1)
        if isinstance(out, (list, tuple)):
            result = out[0]
        elif isinstance(out, dict):
            result = out
        else:
            print(f"      [warn] Output type la {type(out)}, bo qua chunk nay")
            return []

        # Debug: in tat ca keys va shapes de biet format dung
        if isinstance(result, dict):
            print(f"      Output keys: {list(result.keys())}")
            for k, v in result.items():
                shape = v.shape if hasattr(v, "shape") else len(v) if hasattr(v, "__len__") else v
                print(f"        '{k}': {shape}")

        boxes  = result.get("box",   result.get("boxes",  []))
        scores = result.get("score", result.get("scores", result.get("labels_scores", [])))
        labels = result.get("label", result.get("labels", []))

        # Neu van chua tim duoc, thu het cac key co the
        if len(boxes) == 0 and isinstance(result, dict):
            for k, v in result.items():
                if hasattr(v, "shape") and len(v.shape) == 2 and v.shape[-1] == 6:
                    boxes = v; print(f"      Found boxes at key='{k}'")
                elif hasattr(v, "shape") and len(v.shape) == 1 and "score" in k.lower():
                    scores = v; print(f"      Found scores at key='{k}'")

    
        if isinstance(boxes,  torch.Tensor): boxes  = boxes.cpu().numpy()
        if isinstance(scores, torch.Tensor): scores = scores.cpu().numpy()
        if isinstance(labels, torch.Tensor): labels = labels.cpu().numpy()

        print(f"      Raw dets trong chunk: boxes={len(boxes)} scores={len(scores)}")

        # In raw box values de xac dinh dung format truoc khi fix
        for bi, (box, sc) in enumerate(zip(boxes[:3], scores[:3])):
            print(f"      RAW box[{bi}]: {[f'{v:.1f}' for v in box]}  score={sc:.3f}")

        # MONAI input (1,1,Z_chunk,H,W): box format [dim0,dim1,dim2,...]
        # dim0=Z_chunk(0..chunk_z), dim1=Y_resized(0..256), dim2=X_resized(0..256)
        # => box = [Z_local, Y_256, X_256, Z_local2, Y2_256, X2_256]
        dets = []
        for box, score in zip(boxes, scores):
            z_loc1, y1, x1, z_loc2, y2, x2 = box
            x1 *= self.xy_scale; x2 *= self.xy_scale   # X: 256->512
            y1 *= self.xy_scale; y2 *= self.xy_scale   # Y: 256->512
            # z_loc: chunk-local Z, khong scale
            dets.append(([x1, y1, z_loc1, x2, y2, z_loc2], float(score)))
        return dets


# ==============================================================
# 5. Z-chunking inference
# ==============================================================

def run_chunked_inference(detector: NoduleDetector,
                          volume_hu: np.ndarray,
                          roi_offset,
                          spacing_mm=(0.703125, 0.703125, 1.25),
                          chunk_z: int = 128,
                          overlap_z: int = 20,
                          conf_threshold: float = 0.3) -> list:
    """
    Chia volume theo z, chay inference tung chunk tren GPU.
    Gop ket qua va map toa do ve he original.

    Args:
        volume_hu  : (Z, Y, X) float32 HU (da crop lung ROI)
        roi_offset : slice tuple tu crop_lung_roi
        chunk_z    : so slices moi chunk
        overlap_z  : overlap giua cac chunk (tranh bo sot nodule o ranh)
    """
    Z, Y, X = volume_hu.shape
    z_offset = roi_offset[0].start
    y_offset = roi_offset[1].start
    x_offset = roi_offset[2].start

    all_raw = []  # (box_in_orig, score)

    # Tao danh sach cac chunk [z_start, z_end]
    chunks = []
    z = 0
    while z < Z:
        z_end = min(z + chunk_z, Z)
        chunks.append((z, z_end))
        if z_end == Z:
            break
        z = z_end - overlap_z

    print(f"\n   Z-chunking: {Z} slices -> {len(chunks)} chunks "
          f"(chunk_z={chunk_z}, overlap={overlap_z})")

    for ci, (zs, ze) in enumerate(chunks):
        chunk = volume_hu[zs:ze]           # (Zc, Y, X) HU
        tensor = preprocess_volume(chunk)  # (1,1,Zc,Y,X)

        vram_free = (torch.cuda.get_device_properties(0).total_memory
                     - torch.cuda.memory_allocated()) / 1e9 if DEVICE.type == "cuda" else 0
        print(f"   Chunk [{ci+1}/{len(chunks)}] z={zs}:{ze}  "
              f"shape={list(tensor.shape)}  VRAM_free={vram_free:.1f}GB")

        try:
            raw_dets = detector.forward_chunk(tensor)
        except torch.cuda.OutOfMemoryError:
            print(f"   [!] OOM tren chunk {ci+1} -- bo qua chunk nay")
            torch.cuda.empty_cache()
            continue

        # Map box coords: chunk-local -> original volume
        # forward_chunk tra ve [x, y, z_local, x2, y2, z2_local]
        # x,y: da scale ve 512 (512-space)
        # z_local: vi tri trong chunk (0..chunk_z), chua cong offset
        for box, score in raw_dets:
            x1, y1, z1_local, x2, y2, z2_local = box
            # Z: cong chunk start va ROI offset
            z1_orig = z1_local + zs + z_offset
            z2_orig = z2_local + zs + z_offset
            # X, Y: chi cong ROI offset (da o 512-space)
            x1_orig = x1 + x_offset
            x2_orig = x2 + x_offset
            y1_orig = y1 + y_offset
            y2_orig = y2 + y_offset
            all_raw.append(([x1_orig, y1_orig, z1_orig,
                             x2_orig, y2_orig, z2_orig], float(score)))

    # In raw scores de debug
    if all_raw:
        scores_all = sorted([s for _, s in all_raw], reverse=True)
        print(f"      \
   Raw scores: {[f'{s:.3f}' for s in scores_all]}")
        print(f"   Score range: [{min(scores_all):.3f}, {max(scores_all):.3f}]")
        print(f"   Threshold dang dung: {conf_threshold}")
        above = sum(1 for s in scores_all if s >= conf_threshold)
        print(f"   Vuot nguong: {above}/{len(scores_all)}")

    # Filter theo threshold
    filtered = [(b, s) for b, s in all_raw if s >= conf_threshold]


    # NMS
    if filtered:
        filtered = simple_nms(filtered, iou_threshold=0.15)

    # Filter z-margin: loai ria tren/duoi 5% (xuong suon, thanh nguc)
    z_margin  = max(5, int(Z * 0.05))
    before_z  = len(filtered)
    filtered  = [(b,s) for b,s in filtered
                 if z_margin <= (b[2]+b[5])/2 <= Z - z_margin]
    removed_z = before_z - len(filtered)

    # Filter xy-margin: loai center sat ria (<3%)
    x_lo, x_hi = int(X*0.03), int(X*0.97)
    y_lo, y_hi = int(Y*0.03), int(Y*0.97)
    before_xy  = len(filtered)
    filtered   = [(b,s) for b,s in filtered
                  if x_lo <= (b[0]+b[3])/2 <= x_hi
                  and y_lo <= (b[1]+b[4])/2 <= y_hi]
    removed_xy = before_xy - len(filtered)

    print(f"\n   Raw: {len(all_raw)} -> NMS: {before_z} "
          f"-> z-filter: -{removed_z} -> xy-filter: -{removed_xy} "
          f"-> Con lai: {len(filtered)}")

    sx, sy, sz = spacing_mm  # mm/voxel

    detections = []
    for i, (box, score) in enumerate(filtered):
        x1,y1,z1,x2,y2,z2 = box
        cx,cy,cz = (x1+x2)/2, (y1+y2)/2, (z1+z2)/2
        # Diameter: chuyen tu voxel sang mm bang cach nhan spacing
        diam = float(max(
            abs(x2-x1) * sx,
            abs(y2-y1) * sy,
            abs(z2-z1) * sz,
        ))
        detections.append({
            "id"          : i + 1,
            "score"       : score,
            "center_voxel": [float(cx), float(cy), float(cz)],
            "bbox_voxel"  : [float(v) for v in (x1,y1,z1,x2,y2,z2)],
            "diameter_mm" : round(diam, 1),
            "lung_rads"   : classify_lung_rads(diam),
        })
    return detections


def simple_nms(detections, iou_threshold=0.3):
    """IoU-based NMS don gian."""
    if not detections:
        return []
    detections = sorted(detections, key=lambda x: x[1], reverse=True)
    kept = []
    while detections:
        best = detections.pop(0)
        kept.append(best)
        detections = [d for d in detections if box_iou(best[0], d[0]) < iou_threshold]
    return kept


def box_iou(a, b):
    ax1,ay1,az1,ax2,ay2,az2 = a
    bx1,by1,bz1,bx2,by2,bz2 = b
    ix1,iy1,iz1 = max(ax1,bx1), max(ay1,by1), max(az1,bz1)
    ix2,iy2,iz2 = min(ax2,bx2), min(ay2,by2), min(az2,bz2)
    inter = max(0,ix2-ix1)*max(0,iy2-iy1)*max(0,iz2-iz1)
    va = (ax2-ax1)*(ay2-ay1)*(az2-az1)
    vb = (bx2-bx1)*(by2-by1)*(bz2-bz1)
    return inter / (va + vb - inter + 1e-6)


# ==============================================================
# 6. Lung-RADS 2022
# ==============================================================

def classify_lung_rads(d: float) -> str:
    if d < 6:   return "Lung-RADS 2 (Benign appearance)"
    if d < 8:   return "Lung-RADS 3 (Probably benign)"
    if d < 15:  return "Lung-RADS 4A (Suspicious)"
    return      "Lung-RADS 4B (Very suspicious)"


# ==============================================================
# 7. JPG visualization
# ==============================================================

_RADS_COLOR = {"2":(0.2,0.85,0.2), "3":(1.0,0.85,0.0), "4":(1.0,0.35,0.0)}

def _color(lr): 
    for k,c in _RADS_COLOR.items():
        if f"RADS {k}" in lr: return c
    return (1.,1.,1.)

def _lung_window(v, wc=-600, ww=1500):
    lo, hi = wc-ww/2, wc+ww/2
    return (np.clip(v, lo, hi) - lo) / (hi - lo)

def _box(ax, x1,y1,x2,y2, color, label=""):
    import matplotlib.patches as patches
    ax.add_patch(patches.Rectangle((x1,y1),x2-x1,y2-y1,
        linewidth=1.8, edgecolor=color, facecolor="none"))
    if label:
        ax.text(x1, max(y1-4,0), label, color=color, fontsize=7, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.65))

def save_nodule_jpgs(volume_hu: np.ndarray, detections: list,
                     output_dir: Path, patient_id: str) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    jpg_dir = output_dir / "jpg" / patient_id
    jpg_dir.mkdir(parents=True, exist_ok=True)

    vol = volume_hu   # (Z, Y, X) HU
    Z, Y, X = vol.shape
    PAD = 50
    print(f"\n   Xuat JPG ({len(detections)} nodule)...")

    # Overview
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
                _box(ax,x1,y1,x2,y2,_color(d["lung_rads"]),
                     f"#{d['id']} {d['diameter_mm']:.1f}mm {d['score']:.0%}")
        plt.tight_layout(pad=0)
        plt.savefig(jpg_dir/"overview.jpg", dpi=150, bbox_inches="tight",
                    facecolor="black", pil_kwargs={"quality": 92})
        plt.close()
        print(f"      overview.jpg (z={avg_z})")

    for d in detections:
        cx = int(np.clip(d["center_voxel"][0], 0, X-1))
        cy = int(np.clip(d["center_voxel"][1], 0, Y-1))
        cz = int(np.clip(d["center_voxel"][2], 0, Z-1))
        x1,y1,z1,x2,y2,z2 = d["bbox_voxel"]
        col = _color(d["lung_rads"])
        title = f"#{d['id']}  {d['diameter_mm']:.1f}mm  score={d['score']:.2f}   {d['lung_rads']}"

        fig, axes = plt.subplots(1,3, figsize=(15,5), facecolor="black")
        fig.suptitle(title, color="white", fontsize=9, y=1.02)

        # Axial
        ax = axes[0]
        ylo,yhi = max(0,cy-PAD),min(Y,cy+PAD)
        xlo,xhi = max(0,cx-PAD),min(X,cx+PAD)
        ax.imshow(_lung_window(vol[cz,ylo:yhi,xlo:xhi]), cmap="gray", origin="upper")
        _box(ax, x1-xlo,y1-ylo,x2-xlo,y2-ylo, col)
        ax.axhline(cy-ylo,color=col,lw=0.6,alpha=0.45)
        ax.axvline(cx-xlo,color=col,lw=0.6,alpha=0.45)
        ax.set_title(f"Axial z={cz}", color="white", fontsize=9); ax.axis("off")

        # Coronal
        ax = axes[1]
        zlo,zhi   = max(0,cz-PAD),min(Z,cz+PAD)
        xlo2,xhi2 = max(0,cx-PAD),min(X,cx+PAD)
        ax.imshow(_lung_window(vol[zlo:zhi,cy,xlo2:xhi2]), cmap="gray", origin="upper")
        _box(ax, x1-xlo2,z1-zlo,x2-xlo2,z2-zlo, col)
        ax.axhline(cz-zlo,color=col,lw=0.6,alpha=0.45)
        ax.axvline(cx-xlo2,color=col,lw=0.6,alpha=0.45)
        ax.set_title(f"Coronal y={cy}", color="white", fontsize=9); ax.axis("off")

        # Sagittal
        ax = axes[2]
        ylo2,yhi2 = max(0,cy-PAD),min(Y,cy+PAD)
        ax.imshow(_lung_window(vol[zlo:zhi,ylo2:yhi2,cx]), cmap="gray", origin="upper")
        _box(ax, y1-ylo2,z1-zlo,y2-ylo2,z2-zlo, col)
        ax.axhline(cz-zlo,color=col,lw=0.6,alpha=0.45)
        ax.axvline(cy-ylo2,color=col,lw=0.6,alpha=0.45)
        ax.set_title(f"Sagittal x={cx}", color="white", fontsize=9); ax.axis("off")

        plt.tight_layout(pad=0.4)
        fname = f"nodule_{d['id']:02d}.jpg"
        plt.savefig(jpg_dir/fname, dpi=150, bbox_inches="tight",
                    facecolor="black", pil_kwargs={"quality": 92})
        plt.close()
        print(f"      {fname}  (z={cz}, y={cy}, x={cx})")

    print(f"   JPG: {jpg_dir}")
    return jpg_dir


# ==============================================================
# 8. Report
# ==============================================================

def generate_report(meta, detections, output_path):
    report = {
        "generated_at" : datetime.now().isoformat(),
        "patient"      : meta,
        "total_nodules": len(detections),
        "detections"   : detections,
        "summary"      : _summary(detections),
    }
    jp = output_path.with_suffix(".json")
    tp = output_path.with_suffix(".txt")
    jp.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    tp.write_text(_txt(meta, detections))
    print(f"   JSON: {jp}")
    print(f"   TXT : {tp}")
    return report

def _summary(d):
    if not d: return "Khong phat hien nodule."
    h = [x for x in d if "4" in x["lung_rads"]]
    s = f"Phat hien {len(d)} nodule."
    if h: s += f" {len(h)} can chu y (Lung-RADS 4)."
    return s

def _txt(meta, detections):
    lines = [
        "="*60,
        "  BAO CAO PHAT HIEN NODULE PHOI  (AI-ASSISTED)",
        "="*60,
        f"  BN       : {meta.get('PatientID','?')}",
        f"  Ngay chup: {meta.get('StudyDate','?')}",
        f"  Slices   : {meta.get('SliceCount','?')}",
        f"  Nodule   : {len(detections)}",
        "",
    ]
    for d in detections:
        lines += [
            f"  #{d['id']}  {d['diameter_mm']:.1f}mm  score={d['score']:.1%}",
            f"      {d['lung_rads']}",
            f"      center={[f'{v:.0f}' for v in d['center_voxel']]}",
            "",
        ]
    lines += ["="*60, "  KET QUA CHI MANG TINH THAM KHAO.", "="*60]
    return "\n".join(lines)


# ==============================================================
# 9. Main pipeline
# ==============================================================

def find_patient_dirs(root: Path):
    if list(root.glob("*.dcm")): return [root]
    return [d for d in sorted(root.iterdir())
            if d.is_dir() and list(d.rglob("*.dcm"))]


def run_pipeline(dicom_dir, bundle_dir="model_weights", ckpt_override=None,
                 output_dir="results", conf_threshold=0.3,
                 chunk_z=128, overlap_z=20):

    dicom_root  = Path(dicom_dir)
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    patient_dirs = find_patient_dirs(dicom_root)
    print(f"\nTim thay {len(patient_dirs)} benh nhan")

    detector = NoduleDetector(bundle_dir=bundle_dir, ckpt_override=ckpt_override)
    all_results = []

    for i, pdir in enumerate(patient_dirs, 1):
        print(f"\n{'='*60}\n [{i}/{len(patient_dirs)}] {pdir.name}\n{'='*60}")
        try:
            # 1. DICOM -> volume HU + NIfTI
            nifti_path = output_root / "nifti" / f"{pdir.name}.nii.gz"
            volume_hu, spacing, meta, nifti_path = dicom_to_nifti(pdir, nifti_path)

            # 2. Lung ROI crop
            crop_vol, roi = crop_lung_roi(volume_hu, padding=20)

            # 3. Z-chunked GPU inference
            detections = run_chunked_inference(
                detector, crop_vol, roi,
                spacing_mm=tuple(spacing),
                chunk_z=chunk_z, overlap_z=overlap_z,
                conf_threshold=conf_threshold,
            )

            print(f"\n   Phat hien {len(detections)} nodule (>= {conf_threshold:.0%})")
            for d in detections:
                print(f"      #{d['id']}: {d['diameter_mm']:.1f}mm  "
                      f"score={d['score']:.2f}  {d['lung_rads']}")

            # 4. Report
            rpath = output_root / "reports" / pdir.name
            rpath.parent.mkdir(parents=True, exist_ok=True)
            generate_report(meta, detections, rpath)

            # 5. JPG (dung volume goc de hien thi)
            save_nodule_jpgs(volume_hu, detections, output_root, pdir.name)

            all_results.append({"patient": pdir.name, "status": "success",
                                 "nodules": len(detections)})
        except Exception as e:
            traceback.print_exc()
            all_results.append({"patient": pdir.name, "status": "error", "error": str(e)})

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
    ap.add_argument("--ckpt",           default=None,
                    help="Override model weights (dung sau fine-tune)")
    ap.add_argument("--output_dir",     default="results")
    ap.add_argument("--conf_threshold", type=float, default=0.55)
    ap.add_argument("--chunk_z",        type=int,   default=128,
                    help="So slices moi chunk (mac dinh 128, giam xuong 64 neu OOM)")
    ap.add_argument("--overlap_z",      type=int,   default=20,
                    help="Overlap giua cac chunk (mac dinh 20)")
    a = ap.parse_args()
    run_pipeline(a.dicom_dir, a.bundle_dir, a.ckpt, a.output_dir,
                 a.conf_threshold, a.chunk_z, a.overlap_z)
