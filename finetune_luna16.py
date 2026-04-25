"""
finetune_luna16.py — Fine-tune RetinaNet3D tren LUNA16
Tu checkpoint pretrain cua MONAI (model.pt)

Dung:
  python finetune_luna16.py \
      --luna_dir  /media/truong/01DBB45ECE0C4E00/dl/data_luna \
      --ckpt      model_weights/lung_nodule_ct_detection/models/model.pt \
      --output    finetune_out \
      --epochs    50 \
      --subsets   0 1 2 3 4 5 6 7    (dung 8/10 subsets de train, 2 de val)

Chien luoc:
  - Load pretrained weights
  - Freeze backbone 10 epoch dau (chi train detection head)
  - Unfreeze toan bo tu epoch 11
  - Learning rate: 1e-4 (head) -> 1e-5 (full)
  - Batch size: 2 (vua du cho 8GB VRAM voi chunk 192x192x80)
"""

import os, sys, json, time, argparse, warnings, random, gc
from pathlib import Path
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore")

# ── MONAI ────────────────────────────────────────────────────
import monai
import monai.transforms as mt
from monai.bundle import ConfigParser
from monai.data import DataLoader as MonaiDataLoader

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")


# ==============================================================
# 1. LUNA16 Dataset
# ==============================================================

class Luna16Dataset(Dataset):
    """
    Load LUNA16 .mhd files + annotations.csv
    Output: {"image": tensor(1,Z,Y,X), "boxes": tensor(N,6), "labels": tensor(N,)}
    """

    def __init__(self, luna_dir: str, subset_ids: list,
                 annotations_csv: str, candidates_csv: str = None,
                 transforms=None, max_nodules_per_scan: int = 20):

        self.luna_dir   = Path(luna_dir)
        self.transforms = transforms

        # Load annotations
        ann = pd.read_csv(annotations_csv)
        self.ann = ann

        # Tim tat ca .mhd files trong cac subset
        self.samples = []
        for sid in subset_ids:
            subset_dir = self.luna_dir / f"subset{sid}"
            if not subset_dir.exists():
                print(f"  [warn] subset{sid} khong ton tai, bo qua")
                continue
            # Handle cau truc long nhau: subset0/subset0/*.mhd
            mhd_files = list(subset_dir.glob("*.mhd"))
            if not mhd_files:
                mhd_files = list(subset_dir.glob("**/*.mhd"))
            for mhd in sorted(mhd_files):
                series_uid = mhd.stem
                # Lay nodules cho scan nay
                nodules = ann[ann["seriesuid"] == series_uid]
                self.samples.append({
                    "mhd_path"  : mhd,
                    "series_uid": series_uid,
                    "nodules"   : nodules[["coordX","coordY","coordZ",
                                           "diameter_mm"]].values.tolist(),
                })

        print(f"  Dataset: {len(self.samples)} scans tu subsets {subset_ids}")
        total_nods = sum(len(s["nodules"]) for s in self.samples)
        print(f"  Total nodules: {total_nods}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        mhd_path = sample["mhd_path"]

        # Load volume
        sitk_img = sitk.ReadImage(str(mhd_path))
        volume   = sitk.GetArrayFromImage(sitk_img).astype(np.float32)  # (Z,Y,X) HU
        spacing  = sitk_img.GetSpacing()   # (X,Y,Z) mm
        origin   = sitk_img.GetOrigin()    # (X,Y,Z) mm
        direction = sitk_img.GetDirection()

        # Normalize HU
        volume = np.clip(volume, -1024, 300)
        volume = (volume - (-1024)) / (300 - (-1024))
        # Dung float16 de giam RAM: moi CT tu ~300MB -> ~150MB
        volume = volume.astype(np.float16)

        # Convert annotations world coords (mm) -> voxel coords
        boxes  = []
        labels = []
        for (wx, wy, wz, diam_mm) in sample["nodules"]:
            # World -> voxel: vox = (world - origin) / spacing
            vx = (wx - origin[0]) / spacing[0]
            vy = (wy - origin[1]) / spacing[1]
            vz = (wz - origin[2]) / spacing[2]

            # Radius in voxels (per axis)
            rx = diam_mm / 2 / spacing[0]
            ry = diam_mm / 2 / spacing[1]
            rz = diam_mm / 2 / spacing[2]

            Z, Y, X = volume.shape
            # Box format MONAI: [Z_min, Y_min, X_min, Z_max, Y_max, X_max]
            z1 = max(0, vz - rz); z2 = min(Z, vz + rz)
            y1 = max(0, vy - ry); y2 = min(Y, vy + ry)
            x1 = max(0, vx - rx); x2 = min(X, vx + rx)

            if z2 > z1 and y2 > y1 and x2 > x1:
                boxes.append([z1, y1, x1, z2, y2, x2])
                labels.append(0)  # class 0 = nodule

        boxes  = torch.tensor(boxes,  dtype=torch.float32) if boxes else torch.zeros((0,6))
        labels = torch.tensor(labels, dtype=torch.long)    if labels else torch.zeros((0,), dtype=torch.long)

        # Tensor: (1, Z, Y, X)
        image = torch.from_numpy(volume).unsqueeze(0)

        return {
            "image"     : image,
            "boxes"     : boxes,
            "labels"    : labels,
            "series_uid": sample["series_uid"],
            "spacing"   : torch.tensor(list(spacing), dtype=torch.float32),
        }


# ==============================================================
# 2. Transforms / Augmentation
# ==============================================================

def pad_to_size(image, crop_size):
    """Pad image ve dung crop_size neu nho hon."""
    _, Z, Y, X = image.shape
    cz, cy, cx = crop_size
    pz = max(0, cz - Z)
    py = max(0, cy - Y)
    px = max(0, cx - X)
    if pz > 0 or py > 0 or px > 0:
        image = torch.nn.functional.pad(image, (0, px, 0, py, 0, pz))
    return image


def random_crop_around_nodule(image, boxes, crop_size=(128, 192, 192)):
    """
    Crop ngau nhien quanh 1 nodule de dam bao nodule luon nam trong crop.
    image: (1, Z, Y, X)
    boxes: (N, 6) format [z1,y1,x1,z2,y2,x2]
    """
    # Pad truoc neu volume nho hon crop size
    image = pad_to_size(image, crop_size)

    _, Z, Y, X = image.shape
    cz, cy, cx = crop_size

    if len(boxes) == 0 or Z < cz or Y < cy or X < cx:
        # Crop o goc neu khong co nodule hoac volume qua nho
        z0 = random.randint(0, max(0, Z - cz))
        y0 = random.randint(0, max(0, Y - cy))
        x0 = random.randint(0, max(0, X - cx))
    else:
        # Chon 1 nodule ngau nhien lam center
        ni = random.randint(0, len(boxes) - 1)
        z1,y1,x1,z2,y2,x2 = boxes[ni]
        nc_z = (z1 + z2) / 2
        nc_y = (y1 + y2) / 2
        nc_x = (x1 + x2) / 2

        # Jitter quanh center
        z0 = int(np.clip(nc_z - cz/2 + random.randint(-10,10), 0, Z-cz))
        y0 = int(np.clip(nc_y - cy/2 + random.randint(-20,20), 0, Y-cy))
        x0 = int(np.clip(nc_x - cx/2 + random.randint(-20,20), 0, X-cx))

    # Crop image
    crop_img = image[:, z0:z0+cz, y0:y0+cy, x0:x0+cx]

    # Adjust box coords
    if len(boxes) > 0:
        new_boxes = boxes.clone()
        new_boxes[:, 0] -= z0; new_boxes[:, 3] -= z0
        new_boxes[:, 1] -= y0; new_boxes[:, 4] -= y0
        new_boxes[:, 2] -= x0; new_boxes[:, 5] -= x0

        # Loai box nam ngoai crop
        valid = (
            (new_boxes[:, 3] > 0) & (new_boxes[:, 0] < cz) &
            (new_boxes[:, 4] > 0) & (new_boxes[:, 1] < cy) &
            (new_boxes[:, 5] > 0) & (new_boxes[:, 2] < cx)
        )
        new_boxes = new_boxes[valid]
        # Clamp
        new_boxes[:, [0,3]] = new_boxes[:, [0,3]].clamp(0, cz)
        new_boxes[:, [1,4]] = new_boxes[:, [1,4]].clamp(0, cy)
        new_boxes[:, [2,5]] = new_boxes[:, [2,5]].clamp(0, cx)
    else:
        new_boxes = boxes

    return crop_img, new_boxes


def augment(image, boxes):
    """Augmentation don gian: flip ngau nhien."""
    # Flip Z
    if random.random() > 0.5:
        image = torch.flip(image, [1])
        if len(boxes) > 0:
            Z = image.shape[1]
            boxes = boxes.clone()
            z1 = boxes[:, 0].clone()
            boxes[:, 0] = Z - boxes[:, 3]
            boxes[:, 3] = Z - z1

    # Flip Y
    if random.random() > 0.5:
        image = torch.flip(image, [2])
        if len(boxes) > 0:
            Y = image.shape[2]
            boxes = boxes.clone()
            y1 = boxes[:, 1].clone()
            boxes[:, 1] = Y - boxes[:, 4]
            boxes[:, 4] = Y - y1

    # Flip X
    if random.random() > 0.5:
        image = torch.flip(image, [3])
        if len(boxes) > 0:
            X = image.shape[3]
            boxes = boxes.clone()
            x1 = boxes[:, 2].clone()
            boxes[:, 2] = X - boxes[:, 5]
            boxes[:, 5] = X - x1

    return image, boxes


def collate_fn(batch):
    """Custom collate: giu images dang list (khac nhau Z size), crop trong train loop."""
    images = [b["image"]  for b in batch]   # list of (1,Z,Y,X) - khac nhau Z
    boxes  = [b["boxes"]  for b in batch]
    labels = [b["labels"] for b in batch]
    return {"image": images, "boxes": boxes, "labels": labels}


# ==============================================================
# 3. Load pretrained model
# ==============================================================

def load_pretrained(bundle_dir: str, ckpt_path: str):
    """
    Load detector tu train.json (co du Matcher, BoxCoder, Sampler)
    roi load pretrained weights vao.
    """
    bundle_path = Path(bundle_dir)
    scripts_dir = bundle_path / "scripts"
    if scripts_dir.exists():
        sys.path.insert(0, str(scripts_dir))

    # Dung train.json thay vi inference.json -- da co san training components
    train_config = bundle_path / "configs" / "train.json"
    print(f"  Config: {train_config}")

    parser = ConfigParser()
    parser.read_config(str(train_config))
    parser["device"] = str(DEVICE)

    # Lay detector tu train config (co Matcher + BoxCoder + Sampler)
    detector = parser.get_parsed_content("detector")

    # Load pretrained weights
    sd = torch.load(ckpt_path, map_location=DEVICE)
    if any(k.startswith("module.") for k in sd):
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
    detector.network.load_state_dict(sd)
    detector.to(DEVICE)

    # Chay detector_ops tu train.json: set_atss_matcher, set_hard_negative_sampler...
    # Day la cach bundle chinh thuc setup training components
    try:
        ops = parser.get_parsed_content("detector_ops")
        print(f"  detector_ops executed: {len(ops)} ops")
    except Exception as e:
        # Neu khong lay duoc qua config, parse va chay thu cong
        import json
        with open(str(train_config)) as f:
            raw = json.load(f)
        ops_raw = raw.get("detector_ops", [])
        print(f"  Running {len(ops_raw)} detector_ops manually...")
        for op_str in ops_raw:
            # Format: "$@detector.set_xxx(args)"
            # Lay phan sau "$@detector."
            if "$@detector." in str(op_str):
                call = str(op_str).replace("$@detector.", "").replace("$", "")
                try:
                    eval(f"detector.{call}")
                    print(f"    OK: detector.{call[:60]}")
                except Exception as e2:
                    print(f"    WARN: {e2}")

    n_params = sum(p.numel() for p in detector.network.parameters())
    print(f"  Parameters: {n_params/1e6:.1f}M")
    return detector


# ==============================================================
# 4. Training loop
# ==============================================================

def freeze_backbone(detector):
    """Freeze backbone (feature_extractor), chi train detection heads."""
    for name, param in detector.network.named_parameters():
        if "feature_extractor" in name:
            param.requires_grad = False
    frozen = sum(p.numel() for p in detector.network.parameters() if not p.requires_grad)
    total  = sum(p.numel() for p in detector.network.parameters())
    print(f"  Frozen: {frozen/1e6:.1f}M / {total/1e6:.1f}M params")


def unfreeze_all(detector):
    """Unfreeze tat ca de train full model."""
    for param in detector.network.parameters():
        param.requires_grad = True
    print("  All params unfrozen")


def train_one_epoch(detector, dataloader, optimizer, epoch, crop_size):
    detector.train()
    total_loss = 0.0
    n_batches  = 0

    for bi, batch in enumerate(dataloader):
        images = batch["image"]   # list of (1,Z,Y,X) - khac nhau size
        boxes  = batch["boxes"]   # list of (N_i, 6)
        labels = batch["labels"]  # list of (N_i,)

        # Crop ve fixed size + augment, roi moi stack
        cropped_imgs  = []
        cropped_boxes = []
        cropped_lbls  = []
        for i in range(len(images)):
            img, bxs = random_crop_around_nodule(images[i], boxes[i], crop_size)
            img, bxs = augment(img, bxs)
            cropped_imgs.append(img)
            cropped_boxes.append(bxs)
            cropped_lbls.append(torch.zeros(len(bxs), dtype=torch.long))

        # Gio tat ca da cung size crop_size -> stack duoc
        images = torch.stack(cropped_imgs).float().to(DEVICE)  # float16->float32 cho model

        # Build targets cho detector
        targets = []
        for bx, lb in zip(cropped_boxes, cropped_lbls):
            targets.append({
                "box"  : bx.to(DEVICE),    # MONAI dung "box", khong phai "boxes"
                "label": lb.to(DEVICE),    # MONAI dung "label", khong phai "labels"
            })

        # Forward + loss
        optimizer.zero_grad()
        with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
            losses = detector(images, targets)

        if isinstance(losses, dict):
            loss = sum(losses.values())
        else:
            loss = losses

        loss.backward()
        torch.nn.utils.clip_grad_norm_(detector.network.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches  += 1

        loss_val = loss.item()  # luu truoc khi del

        # Giai phong RAM/VRAM sau moi batch
        del images, targets, losses, loss
        if DEVICE.type == "cuda" and bi % 5 == 0:
            torch.cuda.empty_cache()
        if bi % 20 == 0:
            gc.collect()

        if bi % 10 == 0:
            vram = torch.cuda.memory_allocated()/1e9 if DEVICE.type=="cuda" else 0
            print(f"  [E{epoch} B{bi}/{len(dataloader)}] "
                  f"loss={loss_val:.4f}  avg={total_loss/n_batches:.4f}  "
                  f"VRAM={vram:.1f}GB")

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def validate(detector, dataloader, crop_size, conf_threshold=0.3):
    """Tinh validation loss + so nodule detect duoc."""
    detector.eval()
    total_loss = 0.0
    n_batches  = 0
    total_det  = 0

    for batch in dataloader:
        images = batch["image"]   # list of tensors
        boxes  = batch["boxes"]

        cropped_imgs  = []
        cropped_boxes = []
        for i in range(len(images)):
            img, bxs = random_crop_around_nodule(images[i], boxes[i], crop_size)
            cropped_imgs.append(img)
            cropped_boxes.append(bxs)

        images = torch.stack(cropped_imgs).to(DEVICE)
        targets = [{"box"  : bx.to(DEVICE),
                    "label": torch.zeros(len(bx), dtype=torch.long, device=DEVICE)}
                   for bx in cropped_boxes]

        # Val loss
        detector.train()
        with torch.amp.autocast("cuda", enabled=(DEVICE.type=="cuda")):
            losses = detector(images, targets)
        loss = sum(losses.values()) if isinstance(losses, dict) else losses
        total_loss += loss.item()
        n_batches  += 1

        # Detection count
        detector.eval()
        with torch.amp.autocast("cuda", enabled=(DEVICE.type=="cuda")):
            preds = detector(images)
        for p in (preds if isinstance(preds, list) else [preds]):
            scores = p.get("labels_scores", p.get("scores", []))
            if hasattr(scores, "__len__"):
                total_det += sum(1 for s in scores
                                 if (s.item() if hasattr(s,"item") else s) >= conf_threshold)

    return total_loss / max(n_batches, 1), total_det


# ==============================================================
# 5. Main
# ==============================================================

def main():
    ap = argparse.ArgumentParser(description="Fine-tune LUNA16 RetinaNet3D")
    ap.add_argument("--luna_dir",   required=True,  help="Thu muc LUNA16 (co subset0..subsetN)")
    ap.add_argument("--ckpt",       required=True,  help="Pretrained model.pt")
    ap.add_argument("--bundle_dir", default="model_weights/lung_nodule_ct_detection")
    ap.add_argument("--output",     default="finetune_out")
    ap.add_argument("--epochs",     type=int, default=50)
    ap.add_argument("--lr",         type=float, default=1e-4)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--freeze_epochs", type=int, default=10,
                    help="So epoch freeze backbone (default 10)")
    ap.add_argument("--train_subsets", nargs="+", type=int,
                    default=[0,1,2,3,4,5,6,7],
                    help="Cac subset dung de train")
    ap.add_argument("--val_subsets",   nargs="+", type=int,
                    default=[8, 9],
                    help="Cac subset dung de validate")
    ap.add_argument("--crop_z",   type=int, default=128)
    ap.add_argument("--crop_y",   type=int, default=192)
    ap.add_argument("--crop_x",   type=int, default=192)
    ap.add_argument("--num_workers", type=int, default=0,
                    help="DataLoader workers (0=main process, an toan nhat cho RAM)")
    ap.add_argument("--resume", default=None,
                    help="Resume tu checkpoint: finetune_out/ckpt_epoch010.pt")
    a = ap.parse_args()

    crop_size  = (a.crop_z, a.crop_y, a.crop_x)
    output_dir = Path(a.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    ann_csv = Path(a.luna_dir) / "annotations.csv"
    if not ann_csv.exists():
        raise FileNotFoundError(f"Khong tim thay {ann_csv}")

    print("\n=== Fine-tune RetinaNet3D tren LUNA16 ===")
    print(f"Epochs         : {a.epochs}")
    print(f"Freeze epochs  : {a.freeze_epochs}")
    print(f"LR             : {a.lr}")
    print(f"Batch size     : {a.batch_size}")
    print(f"Crop size      : {crop_size}")
    print(f"Train subsets  : {a.train_subsets}")
    print(f"Val subsets    : {a.val_subsets}")
    print(f"Output         : {output_dir}")

    # ── Datasets ────────────────────────────────────────────
    print("\n[1/4] Load datasets...")
    train_ds = Luna16Dataset(a.luna_dir, a.train_subsets, ann_csv)
    val_ds   = Luna16Dataset(a.luna_dir, a.val_subsets,   ann_csv)

    train_dl = DataLoader(train_ds, batch_size=a.batch_size,
                          shuffle=True, num_workers=a.num_workers,
                          collate_fn=collate_fn, pin_memory=False)
    val_dl   = DataLoader(val_ds,   batch_size=1,
                          shuffle=False, num_workers=0,
                          collate_fn=collate_fn, pin_memory=False)

    # ── Model ───────────────────────────────────────────────
    print("\n[2/4] Load pretrained model...")
    detector = load_pretrained(a.bundle_dir, a.ckpt)

    # ── Optimizer: 2 param groups ──────────────────────────
    # Head: LR cao hon, backbone: LR thap hon
    head_params = [p for n,p in detector.network.named_parameters()
                   if "classification_head" in n or "regression_head" in n]
    backbone_params = [p for n,p in detector.network.named_parameters()
                       if "feature_extractor" in n]

    optimizer = torch.optim.AdamW([
        {"params": head_params,     "lr": a.lr},
        {"params": backbone_params, "lr": a.lr * 0.1},  # 10x nho hon
    ], weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=a.epochs, eta_min=1e-6)

    # ── Resume ──────────────────────────────────────────────
    start_epoch  = 1
    best_val_loss = float("inf")
    history = []

    if a.resume and Path(a.resume).exists():
        print(f"\nResuming tu: {a.resume}")
        ckpt = torch.load(a.resume, map_location=DEVICE)

        # Load weights
        if "state_dict" in ckpt:
            detector.network.load_state_dict(ckpt["state_dict"])
            start_epoch  = ckpt.get("epoch", 0) + 1
            best_val_loss = ckpt.get("val_loss", float("inf"))
            if "optimizer" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer"])
        else:
            # File chi chua state_dict (latest/best model)
            detector.network.load_state_dict(ckpt)
            # Doc epoch tu ten file: ckpt_epoch010.pt -> 10
            import re
            m = re.search(r"epoch(\d+)", Path(a.resume).stem)
            start_epoch = int(m.group(1)) + 1 if m else 1

        # Advance scheduler den dung epoch
        for _ in range(start_epoch - 1):
            scheduler.step()

        print(f"  Resumed tu epoch {start_epoch-1}, tiep tuc tu epoch {start_epoch}")
        print(f"  Best val loss so far: {best_val_loss:.4f}")

        # Load history neu co
        hist_file = output_dir / "history.json"
        if hist_file.exists():
            history = json.loads(hist_file.read_text())
            print(f"  History: {len(history)} epochs da train")
    else:
        print("\n[3/4] Training tu dau...")

    # ── Training ────────────────────────────────────────────
    for epoch in range(start_epoch, a.epochs + 1):
        t0 = time.time()

        # Phase: freeze/unfreeze backbone
        if epoch == 1:
            print(f"\n  [Phase 1] Freeze backbone ({a.freeze_epochs} epochs):")
            freeze_backbone(detector)
        elif epoch == a.freeze_epochs + 1:
            print(f"\n  [Phase 2] Unfreeze all (full fine-tune):")
            unfreeze_all(detector)
            # Giam LR khi unfreeze
            for pg in optimizer.param_groups:
                pg["lr"] *= 0.1

        print(f"\nEpoch {epoch}/{a.epochs}  "
              f"LR={optimizer.param_groups[0]['lr']:.1e}")

        train_loss = train_one_epoch(
            detector, train_dl, optimizer, epoch, crop_size)
        val_loss, n_det = validate(detector, val_dl, crop_size)
        scheduler.step()

        elapsed = time.time() - t0
        print(f"  -> train_loss={train_loss:.4f}  "
              f"val_loss={val_loss:.4f}  "
              f"val_dets={n_det}  "
              f"time={elapsed:.0f}s")

        # Save checkpoint
        ckpt_data = {
            "epoch"     : epoch,
            "state_dict": detector.network.state_dict(),
            "optimizer" : optimizer.state_dict(),
            "val_loss"  : val_loss,
            "train_loss": train_loss,
        }

        # Luu checkpoint day du (co optimizer state de resume duoc)
        ckpt_path = output_dir / f"ckpt_epoch{epoch:03d}.pt"
        torch.save(ckpt_data, ckpt_path)  # luu ca dict, khong chi state_dict

        # Luu best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(ckpt_data["state_dict"], output_dir / "best_model.pt")
            print(f"  ✓ Best model saved (val_loss={val_loss:.4f})")

        # Luu latest (ghi de, tiet kiem disk)
        torch.save(ckpt_data["state_dict"], output_dir / "latest_model.pt")

        history.append({
            "epoch": epoch, "train_loss": train_loss,
            "val_loss": val_loss, "val_dets": n_det,
        })

        # Save history
        (output_dir / "history.json").write_text(
            json.dumps(history, indent=2))

    # ── Done ────────────────────────────────────────────────
    print("\n[4/4] Fine-tune xong!")
    print(f"  Best model : {output_dir}/best_model.pt")
    print(f"  History    : {output_dir}/history.json")
    print(f"\nDung model moi de inference:")
    print(f"  python run_inference_v2.py \\")
    print(f"      --dicom_dir /path/to/dicom \\")
    print(f"      --ckpt {output_dir}/best_model.pt")


if __name__ == "__main__":
    main()