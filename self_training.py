"""
self_training.py — Self-training voi pseudo-label
Khong can annotation cua bac si.

Quy trinh:
  Round 1: model.pt inference -> pseudo-labels (score > 0.5)
           -> fine-tune -> round1_model.pt
  Round 2: round1_model.pt inference -> pseudo-labels tot hon
           -> fine-tune -> round2_model.pt
  ...

Chay:
  python self_training.py \
      --dicom_dir  /home/truong/Downloads/data_ct_dcm \
      --ckpt       model_weights/lung_nodule_ct_detection/models/model.pt \
      --bundle_dir model_weights/lung_nodule_ct_detection \
      --output     self_train_out \
      --rounds     3 \
      --pseudo_threshold 0.4
"""

import os, sys, json, time, argparse, warnings, random, gc
from pathlib import Path
import numpy as np
import SimpleITK as sitk
import pydicom
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")


# ==============================================================
# 1. Load detector (dung cho ca inference va training)
# ==============================================================

def load_detector(bundle_dir: str, ckpt_path: str):
    bundle_path = Path(bundle_dir)
    scripts_dir = bundle_path / "scripts"
    if scripts_dir.exists():
        sys.path.insert(0, str(scripts_dir))

    from monai.bundle import ConfigParser

    # Dung train.json de co training components
    train_cfg = bundle_path / "configs" / "train.json"
    parser = ConfigParser()
    parser.read_config(str(train_cfg))
    parser["device"] = str(DEVICE)

    detector = parser.get_parsed_content("detector")

    # Load weights
    sd = torch.load(ckpt_path, map_location=DEVICE)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    if any(k.startswith("module.") for k in sd):
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
    detector.network.load_state_dict(sd)
    detector.to(DEVICE)

    # Setup training components
    try:
        ops = parser.get_parsed_content("detector_ops")
    except Exception:
        import json as _json
        with open(str(train_cfg)) as f:
            raw = _json.load(f)
        for op in raw.get("detector_ops", []):
            if "$@detector." in str(op):
                call = str(op).replace("$@detector.", "").replace("$", "")
                try:
                    eval(f"detector.{call}")
                except Exception:
                    pass

    print(f"  Loaded: {ckpt_path}")
    print(f"  Params: {sum(p.numel() for p in detector.network.parameters())/1e6:.1f}M")
    return detector


# ==============================================================
# 2. DICOM loading
# ==============================================================

def find_dicom_patients(dicom_root: Path):
    """
    Tim tat ca thu muc chua DICOM, ho tro nhieu cau truc:
      root/*.dcm                    -> 1 patient
      root/patient_xxx/*.dcm        -> nhieu patient
      root/patient_xxx/series/*.dcm -> co subfolder series (VD: 0010/)
    Tra ve list cac thu muc CHUA TRUC TIEP file .dcm.
    """
    root = Path(dicom_root)

    # Case 1: root chinh chua dcm
    if list(root.glob("*.dcm")):
        return [root]

    # Tim tat ca thu muc co chua .dcm (bat ky do sau nao)
    dcm_dirs = set()
    for dcm in root.rglob("*.dcm"):
        dcm_dirs.add(dcm.parent)

    if not dcm_dirs:
        return []

    # Nhom theo patient (cap 1 duoi root)
    # VD: root/patient_xxx/0010/*.dcm -> patient dir = root/patient_xxx/0010
    # Tra ve chinh thu muc chua dcm (SimpleITK se doc duoc)
    return sorted(dcm_dirs)


def load_dicom_volume(dicom_dir: Path):
    """Load DICOM series, tu dong tim dung subfolder neu can."""
    dicom_dir = Path(dicom_dir)
    reader = sitk.ImageSeriesReader()

    # Tim thu muc chua dcm truc tiep
    target_dir = dicom_dir
    if not list(dicom_dir.glob("*.dcm")):
        # Tim subfolder chua dcm
        for sub in sorted(dicom_dir.rglob("*.dcm")):
            target_dir = sub.parent
            break

    series_ids = reader.GetGDCMSeriesIDs(str(target_dir))
    if not series_ids:
        raise ValueError(f"Khong tim thay DICOM series trong {target_dir}")

    dicom_names = reader.GetGDCMSeriesFileNames(str(target_dir), series_ids[0])
    reader.SetFileNames(dicom_names)
    image   = reader.Execute()
    volume  = sitk.GetArrayFromImage(image).astype(np.float32)
    spacing = image.GetSpacing()
    return volume, spacing


# ==============================================================
# 3. Inference -> Pseudo-labels
# ==============================================================

def run_inference_for_pseudo(detector, volume_hu, spacing,
                              pseudo_threshold=0.4,
                              chunk_z=96, overlap_z=16):
    """
    Chay inference tren 1 CT volume, tra ve pseudo-labels.
    Chi giu predictions co score > pseudo_threshold.
    """
    Z, Y, X = volume_hu.shape
    sx, sy, sz = spacing[0], spacing[1], spacing[2]

    # Preprocess
    vol_norm = np.clip(volume_hu, -1024, 300)
    vol_norm = (vol_norm - (-1024)) / (300 - (-1024))

    # Resize XY neu qua lon
    target_xy = 256
    xy_scale  = 1.0
    if max(Y, X) > target_xy:
        scale    = target_xy / max(Y, X)
        new_Y    = int(Y * scale)
        new_X    = int(X * scale)
        xy_scale = 1.0 / scale
    else:
        new_Y, new_X = Y, X

    # Z-chunking
    chunks = []
    z = 0
    while z < Z:
        ze = min(z + chunk_z, Z)
        chunks.append((z, ze))
        if ze == Z: break
        z = ze - overlap_z

    all_raw = []
    detector.eval()

    with torch.no_grad():
        for zs, ze in chunks:
            chunk = torch.from_numpy(vol_norm[zs:ze]).unsqueeze(0).unsqueeze(0).float()

            if new_Y != Y or new_X != X:
                chunk = torch.nn.functional.interpolate(
                    chunk, size=(ze-zs, new_Y, new_X),
                    mode="trilinear", align_corners=False)

            chunk = chunk.to(DEVICE)
            torch.cuda.empty_cache()

            try:
                out = detector(chunk)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                continue

            result = out[0] if isinstance(out, list) else out

            # Debug: in keys va shapes lan dau
            if zs == chunks[0][0]:  # chi in o chunk dau tien
                print(f"      [debug] output keys: {list(result.keys())}")
                for k, v in result.items():
                    shape = v.shape if hasattr(v, "shape") else len(v)
                    print(f"        '{k}': {shape}")

            # Lay boxes va scores
            # train.json detector dung: "box", "label_scores", "label"
            # inference.json detector dung: "boxes", "labels_scores", "labels"
            boxes  = result.get("box",   result.get("boxes",  []))
            scores = result.get("label_scores",
                     result.get("labels_scores",
                     result.get("score",
                     result.get("scores", []))))

            if isinstance(boxes,  torch.Tensor): boxes  = boxes.cpu().numpy()
            if isinstance(scores, torch.Tensor): scores = scores.cpu().numpy()

            for box, score in zip(boxes, scores):
                if float(score) < pseudo_threshold:
                    continue
                z1_l, y1, x1, z2_l, y2, x2 = box
                # Scale XY ve goc
                x1 *= xy_scale; x2 *= xy_scale
                y1 *= xy_scale; y2 *= xy_scale
                # Map Z ve original
                z1_orig = z1_l + zs
                z2_orig = z2_l + zs
                # Clamp
                z1_orig = max(0.0, z1_orig)
                z2_orig = min(float(Z), z2_orig)

                all_raw.append({
                    "box"  : [x1, y1, z1_orig, x2, y2, z2_orig],
                    "score": float(score),
                    "diam_mm": float(max(
                        abs(x2-x1)*sx, abs(y2-y1)*sy, abs(z2_l-z1_l)*sz))
                })

            del chunk, out
            gc.collect()

    # NMS
    all_raw = sorted(all_raw, key=lambda d: d["score"], reverse=True)
    kept = []
    while all_raw:
        best = all_raw.pop(0)
        kept.append(best)
        all_raw = [d for d in all_raw
                   if _box_iou(best["box"], d["box"]) < 0.3]

    return kept


def _box_iou(a, b):
    ax1,ay1,az1,ax2,ay2,az2 = a
    bx1,by1,bz1,bx2,by2,bz2 = b
    ix1,iy1,iz1 = max(ax1,bx1), max(ay1,by1), max(az1,bz1)
    ix2,iy2,iz2 = min(ax2,bx2), min(ay2,by2), min(az2,bz2)
    inter = max(0,ix2-ix1)*max(0,iy2-iy1)*max(0,iz2-iz1)
    va = (ax2-ax1)*(ay2-ay1)*(az2-az1)
    vb = (bx2-bx1)*(by2-by1)*(bz2-bz1)
    return inter / (va + vb - inter + 1e-6)


# ==============================================================
# 4. Pseudo-label Dataset
# ==============================================================

class PseudoLabelDataset(Dataset):
    """
    Dataset tu pseudo-labels.
    Moi sample = 1 CT volume + predictions cua model lam GT.
    """
    def __init__(self, pseudo_json: str, crop_size=(96, 160, 160)):
        with open(pseudo_json) as f:
            self.samples = json.load(f)
        # Chi giu samples co it nhat 1 pseudo-label
        self.samples = [s for s in self.samples if len(s["pseudo_labels"]) > 0]
        self.crop_size = crop_size
        print(f"  PseudoDataset: {len(self.samples)} scans co pseudo-labels")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        volume_hu, spacing = load_dicom_volume(Path(s["dicom_dir"]))

        # Normalize
        vol = np.clip(volume_hu, -1024, 300).astype(np.float16)
        vol = (vol - (-1024)) / (300 - (-1024))
        image = torch.from_numpy(vol).unsqueeze(0)  # (1,Z,Y,X)

        # Build boxes tensor
        boxes = []
        for pl in s["pseudo_labels"]:
            x1,y1,z1,x2,y2,z2 = pl["box"]
            # MONAI format: [z1,y1,x1,z2,y2,x2]
            boxes.append([z1, y1, x1, z2, y2, x2])

        boxes = torch.tensor(boxes, dtype=torch.float32) if boxes \
                else torch.zeros((0, 6), dtype=torch.float32)
        labels = torch.zeros(len(boxes), dtype=torch.long)

        return {"image": image, "boxes": boxes, "labels": labels}


def pad_to_size(image, crop_size):
    _, Z, Y, X = image.shape
    cz, cy, cx = crop_size
    pz = max(0, cz-Z); py = max(0, cy-Y); px = max(0, cx-X)
    if pz or py or px:
        image = torch.nn.functional.pad(image, (0,px,0,py,0,pz))
    return image


def random_crop(image, boxes, crop_size):
    image = pad_to_size(image, crop_size)
    _, Z, Y, X = image.shape
    cz, cy, cx = crop_size

    if len(boxes) > 0:
        ni  = random.randint(0, len(boxes)-1)
        z1,y1,x1,z2,y2,x2 = boxes[ni]
        ncz = (z1+z2)/2; ncy = (y1+y2)/2; ncx = (x1+x2)/2
        z0  = int(np.clip(ncz-cz/2+random.randint(-8,8),  0, Z-cz))
        y0  = int(np.clip(ncy-cy/2+random.randint(-16,16), 0, Y-cy))
        x0  = int(np.clip(ncx-cx/2+random.randint(-16,16), 0, X-cx))
    else:
        z0 = random.randint(0, max(0,Z-cz))
        y0 = random.randint(0, max(0,Y-cy))
        x0 = random.randint(0, max(0,X-cx))

    crop_img = image[:, z0:z0+cz, y0:y0+cy, x0:x0+cx]

    if len(boxes) > 0:
        nb = boxes.clone()
        nb[:,0]-=z0; nb[:,3]-=z0
        nb[:,1]-=y0; nb[:,4]-=y0
        nb[:,2]-=x0; nb[:,5]-=x0
        valid = ((nb[:,3]>0)&(nb[:,0]<cz)&
                 (nb[:,4]>0)&(nb[:,1]<cy)&
                 (nb[:,5]>0)&(nb[:,2]<cx))
        nb = nb[valid]
        nb[:,[0,3]] = nb[:,[0,3]].clamp(0,cz)
        nb[:,[1,4]] = nb[:,[1,4]].clamp(0,cy)
        nb[:,[2,5]] = nb[:,[2,5]].clamp(0,cx)
        boxes = nb
    return crop_img, boxes


def flip_augment(image, boxes):
    for dim, bi, bj in [(1,0,3),(2,1,4),(3,2,5)]:
        if random.random() > 0.5:
            image = torch.flip(image, [dim])
            if len(boxes) > 0:
                S = image.shape[dim]
                boxes = boxes.clone()
                tmp = boxes[:,bi].clone()
                boxes[:,bi] = S - boxes[:,bj]
                boxes[:,bj] = S - tmp
    return image, boxes


def collate_fn(batch):
    return {
        "image" : [b["image"]  for b in batch],
        "boxes" : [b["boxes"]  for b in batch],
        "labels": [b["labels"] for b in batch],
    }


# ==============================================================
# 5. Fine-tune 1 round
# ==============================================================

def finetune_one_round(detector, pseudo_json, bundle_dir,
                       output_ckpt, epochs=10, lr=5e-5,
                       crop_size=(96,160,160), batch_size=1):
    """Fine-tune model tren pseudo-labels."""

    ds = PseudoLabelDataset(pseudo_json, crop_size)
    if len(ds) == 0:
        print("  Khong co data de train!")
        return

    dl = DataLoader(ds, batch_size=batch_size, shuffle=True,
                    num_workers=0, collate_fn=collate_fn)

    # Optimizer: LR nho de tranh overfit pseudo-labels
    optimizer = torch.optim.AdamW(
        detector.network.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6)

    best_loss = float("inf")

    for epoch in range(1, epochs+1):
        detector.train()
        total_loss = 0.0
        n_batches  = 0

        for bi, batch in enumerate(dl):
            images = batch["image"]
            boxes  = batch["boxes"]

            # Crop + augment
            cropped = []
            crop_boxes = []
            for i in range(len(images)):
                img, bxs = random_crop(images[i], boxes[i], crop_size)
                img, bxs = flip_augment(img, bxs)
                cropped.append(img)
                crop_boxes.append(bxs)

            imgs = torch.stack(cropped).float().to(DEVICE)
            targets = [{"box"  : bx.to(DEVICE),
                        "label": torch.zeros(len(bx), dtype=torch.long, device=DEVICE)}
                       for bx in crop_boxes]

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=(DEVICE.type=="cuda")):
                losses = detector(imgs, targets)
            loss = sum(losses.values()) if isinstance(losses, dict) else losses
            loss.backward()
            torch.nn.utils.clip_grad_norm_(detector.network.parameters(), 1.0)
            optimizer.step()

            loss_val = loss.item()
            total_loss += loss_val
            n_batches  += 1

            del imgs, targets, losses, loss
            if DEVICE.type == "cuda" and bi % 5 == 0:
                torch.cuda.empty_cache()
            if bi % 20 == 0:
                gc.collect()

            if bi % 20 == 0:
                vram = torch.cuda.memory_allocated()/1e9 if DEVICE.type=="cuda" else 0
                print(f"    [E{epoch} B{bi}/{len(dl)}] "
                      f"loss={loss_val:.4f}  avg={total_loss/n_batches:.4f}  "
                      f"VRAM={vram:.1f}GB")

        avg = total_loss / max(n_batches, 1)
        scheduler.step()
        print(f"  Epoch {epoch}/{epochs}: avg_loss={avg:.4f}")

        if avg < best_loss:
            best_loss = avg
            torch.save(detector.network.state_dict(), output_ckpt)
            print(f"  -> Saved best: {output_ckpt}")

    # Load best weights lai
    sd = torch.load(output_ckpt, map_location=DEVICE)
    detector.network.load_state_dict(sd)
    print(f"  Fine-tune xong. Best loss: {best_loss:.4f}")


# ==============================================================
# 6. Main self-training loop
# ==============================================================

def main():
    ap = argparse.ArgumentParser(description="Self-training voi pseudo-labels")
    ap.add_argument("--dicom_dir",         required=True,
                    help="Thu muc chua cac CT DICOM (subfolder per patient)")
    ap.add_argument("--ckpt",              required=True,
                    help="Checkpoint khoi dau (model.pt hoac finetune best)")
    ap.add_argument("--bundle_dir",        default="model_weights/lung_nodule_ct_detection")
    ap.add_argument("--output",            default="self_train_out")
    ap.add_argument("--rounds",            type=int,   default=3,
                    help="So vong self-training (default 3)")
    ap.add_argument("--pseudo_threshold",  type=float, default=0.4,
                    help="Chi giu predictions score > threshold lam pseudo-label")
    ap.add_argument("--finetune_epochs",   type=int,   default=10,
                    help="So epoch fine-tune moi round")
    ap.add_argument("--lr",                type=float, default=5e-5)
    ap.add_argument("--crop_z",            type=int,   default=96)
    ap.add_argument("--crop_y",            type=int,   default=160)
    ap.add_argument("--crop_x",            type=int,   default=160)
    ap.add_argument("--chunk_z",           type=int,   default=96,
                    help="Z chunk size khi inference")
    ap.add_argument("--max_pseudo_diam",   type=float, default=20.0,
                    help="Chi giu pseudo-label co diameter < gia tri nay (mm), "
                         "loai bo FP lon (vessel, hilar). Default: 20mm")
    a = ap.parse_args()

    crop_size  = (a.crop_z, a.crop_y, a.crop_x)
    output_dir = Path(a.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Tim tat ca patient DICOM
    patients = find_dicom_patients(Path(a.dicom_dir))
    print(f"Tim thay {len(patients)} patients trong {a.dicom_dir}")
    if not patients:
        raise ValueError("Khong tim thay DICOM!")

    current_ckpt = a.ckpt

    for rnd in range(1, a.rounds + 1):
        print(f"\n{'='*60}")
        print(f" ROUND {rnd}/{a.rounds}")
        print(f"  Checkpoint: {current_ckpt}")
        print(f"  Pseudo threshold: {a.pseudo_threshold}")
        print(f"{'='*60}")

        round_dir = output_dir / f"round{rnd}"
        round_dir.mkdir(exist_ok=True)

        # ── Step A: Inference -> Pseudo-labels ──────────────
        print(f"\n[A] Inference tren {len(patients)} patients...")
        detector = load_detector(a.bundle_dir, current_ckpt)

        pseudo_data = []
        total_pseudo = 0

        for pi, patient_dir in enumerate(patients):
            print(f"  [{pi+1}/{len(patients)}] {patient_dir.name}...")
            try:
                volume_hu, spacing = load_dicom_volume(patient_dir)
                preds = run_inference_for_pseudo(
                    detector, volume_hu, spacing,
                    pseudo_threshold=a.pseudo_threshold,
                    chunk_z=a.chunk_z,
                )
                print(f"    -> {len(preds)} pseudo-labels "
                      f"(threshold={a.pseudo_threshold})")
                for p in preds:
                    print(f"       score={p['score']:.2f}  "
                          f"diam={p['diam_mm']:.1f}mm")

                # Loc bo FP lon (vessel, hilar structure)
                preds_filtered = [
                    p for p in preds
                    if p["diam_mm"] <= a.max_pseudo_diam
                ]
                n_removed = len(preds) - len(preds_filtered)
                if n_removed > 0:
                    print(f"    Loc bo {n_removed} pseudo-label > "
                          f"{a.max_pseudo_diam}mm (likely FP)")

                pseudo_data.append({
                    "dicom_dir"    : str(patient_dir),
                    "patient_id"   : patient_dir.name,
                    "pseudo_labels": preds_filtered,
                    "n_labels"     : len(preds_filtered),
                })
                total_pseudo += len(preds_filtered)

            except Exception as e:
                print(f"    LOI: {e}")
                pseudo_data.append({
                    "dicom_dir"    : str(patient_dir),
                    "patient_id"   : patient_dir.name,
                    "pseudo_labels": [],
                    "n_labels"     : 0,
                })

        # Luu pseudo-labels
        pseudo_json = round_dir / "pseudo_labels.json"
        # Convert numpy types sang Python native truoc khi serialize
        def to_native(obj):
            if isinstance(obj, dict):
                return {k: to_native(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [to_native(v) for v in obj]
            elif hasattr(obj, "item"):  # numpy scalar
                return obj.item()
            return obj
        pseudo_json.write_text(json.dumps(to_native(pseudo_data), indent=2))
        print(f"\n  Tong: {total_pseudo} pseudo-labels tu {len(patients)} patients")
        print(f"  Saved: {pseudo_json}")

        if total_pseudo == 0:
            print("  Khong co pseudo-label nao! "
                  "Thu giam --pseudo_threshold xuong 0.2")
            break

        # ── Step B: Fine-tune tren pseudo-labels ────────────
        print(f"\n[B] Fine-tune {a.finetune_epochs} epochs "
              f"tren {total_pseudo} pseudo-labels...")

        output_ckpt = round_dir / "model.pt"
        finetune_one_round(
            detector    = detector,
            pseudo_json = str(pseudo_json),
            bundle_dir  = a.bundle_dir,
            output_ckpt = str(output_ckpt),
            epochs      = a.finetune_epochs,
            lr          = a.lr,
            crop_size   = crop_size,
        )

        # ── Step C: Update checkpoint cho round tiep ────────
        current_ckpt = str(output_ckpt)
        print(f"\n  Round {rnd} xong!")
        print(f"  Model moi: {output_ckpt}")

        # Giam threshold dan de lay them pseudo-labels o round sau
        # (model da tot hon -> co the tin tuong threshold thap hon)
        if rnd < a.rounds:
            a.pseudo_threshold = max(0.2, a.pseudo_threshold - 0.05)
            print(f"  Giam threshold -> {a.pseudo_threshold:.2f} cho round {rnd+1}")

    # ── Final ────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f" SELF-TRAINING XONG!")
    print(f" Final model: {current_ckpt}")
    print(f"{'='*60}")
    print(f"\nDung model de inference:")
    print(f"  python run_inference_v2.py \\")
    print(f"      --dicom_dir /path/to/ct \\")
    print(f"      --ckpt {current_ckpt} \\")
    print(f"      --conf_threshold 0.1")


if __name__ == "__main__":
    main()