"""
BƯỚC 2: Download pretrained model từ MONAI Model Zoo
Chạy: python download_model.py
"""

import os
import json
from pathlib import Path

BUNDLE_DIR = Path("./model_weights")
BUNDLE_NAME = "lung_nodule_ct_detection"


def download_model():
    print("=" * 50)
    print(" Download Pretrained Lung Nodule Model")
    print("=" * 50)

    from monai.bundle import download

    print(f"\n📥 Downloading '{BUNDLE_NAME}' từ MONAI Model Zoo...")
    print("   (Model train trên 888 CT scans từ LUNA16, ~200MB)\n")

    download(name=BUNDLE_NAME, bundle_dir=str(BUNDLE_DIR))

    # Kiểm tra các file đã download
    bundle_path = BUNDLE_DIR / BUNDLE_NAME
    print(f"\n✅ Download xong! Cấu trúc bundle:")
    for f in sorted(bundle_path.rglob("*")):
        if f.is_file():
            size = f.stat().st_size / 1e6
            print(f"   {f.relative_to(BUNDLE_DIR)}  ({size:.1f} MB)")

    # Đọc metadata
    metadata_path = bundle_path / "configs" / "metadata.json"
    if metadata_path.exists():
        with open(metadata_path) as fp:
            meta = json.load(fp)
        print(f"\n📋 Thông tin model:")
        print(f"   Name        : {meta.get('name', 'N/A')}")
        print(f"   Description : {meta.get('description', 'N/A')}")
        print(f"   Train data  : {meta.get('training_data', 'LUNA16')}")

    print(f"\n✅ Xong! Chạy bước tiếp:")
    print(f"   python run_inference.py --dicom_dir data/dicom_test")


if __name__ == "__main__":
    download_model()
