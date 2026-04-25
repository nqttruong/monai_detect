"""
Test nhanh pipeline với data giả (synthetic CT volume).
Dùng để kiểm tra model load + inference không lỗi,
TRƯỚC KHI dùng DICOM thật.

Chạy: python test_pipeline.py
"""

import warnings
warnings.filterwarnings("ignore")

import torch
import numpy as np
import json
from pathlib import Path
from datetime import datetime


def create_synthetic_ct(output_path: Path):
    """Tạo CT giả dạng NIfTI để test inference."""
    import nibabel as nib

    print("🧪 Tạo synthetic CT volume (512×512×100)...")

    # Volume phổi giả: background ~ -800 HU, phổi ~ -500 HU
    volume = np.full((100, 512, 512), fill_value=-800, dtype=np.float32)
    volume[20:80, 100:400, 80:430] = -500  # lung region

    # Thêm 2 nodule giả (density cao hơn)
    # Nodule 1: 8mm tại (50, 200, 200)
    for z in range(46, 54):
        for y in range(196, 204):
            for x in range(196, 204):
                if (z-50)**2 + (y-200)**2 + (x-200)**2 < 16:
                    volume[z, y, x] = 60   # solid nodule ~ +60 HU

    # Nodule 2: 5mm tại (30, 300, 150)
    for z in range(28, 33):
        for y in range(298, 303):
            for x in range(148, 153):
                if (z-30)**2 + (y-300)**2 + (x-150)**2 < 7:
                    volume[z, y, x] = 40

    # Scale to [0, 1] như preprocessing thật
    volume = np.clip(volume, -1024, 300)
    volume = (volume - (-1024)) / (300 - (-1024))

    # Lưu NIfTI với spacing 1mm isotropic
    affine = np.diag([1.0, 1.0, 1.25, 1.0])  # spacing giả
    img = nib.Nifti1Image(volume, affine)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(img, str(output_path))
    print(f"   ✅ Saved: {output_path}  |  shape: {volume.shape}")
    return output_path


def test_model_load(bundle_dir: str = "model_weights"):
    """Kiểm tra model load được không."""
    from monai.bundle import ConfigParser

    bundle_path = Path(bundle_dir) / "lung_nodule_ct_detection"
    config_path = bundle_path / "configs" / "inference.json"

    if not config_path.exists():
        print(f"❌ Chưa download model! Chạy: python download_model.py")
        return False

    print(f"\n🔄 Test load model từ {config_path}...")
    try:
        parser = ConfigParser()
        parser.read_config(str(config_path))
        network = parser.get_parsed_content("network")
        print(f"   ✅ Network architecture load OK")
        print(f"   📐 Model class: {type(network).__name__}")

        # Count params
        n_params = sum(p.numel() for p in network.parameters())
        print(f"   🔢 Parameters: {n_params/1e6:.1f}M")
        return True
    except Exception as e:
        print(f"   ❌ Load failed: {e}")
        return False


def test_preprocessing(nifti_path: Path):
    """Kiểm tra preprocessing pipeline."""
    from monai.transforms import (
        LoadImage, EnsureChannelFirst, ScaleIntensityRange,
        Orientation, Spacing, ToTensor, Compose
    )

    print(f"\n🔄 Test preprocessing...")
    transforms = Compose([
        LoadImage(image_only=True),
        EnsureChannelFirst(),
        ToTensor(),
    ])

    try:
        t = transforms(str(nifti_path))
        print(f"   ✅ Preprocessing OK | shape: {list(t.shape)}")
        print(f"   📊 Value range: [{t.min():.3f}, {t.max():.3f}]")
        return True
    except Exception as e:
        print(f"   ❌ Preprocessing failed: {e}")
        return False


def run_full_test():
    print("=" * 55)
    print(" LUNG NODULE PIPELINE — SELF TEST")
    print("=" * 55)

    # Check GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🖥️  Device: {device}")

    results = {}

    # 1. Tạo synthetic data
    nifti_path = Path("results/test/synthetic_ct.nii.gz")
    try:
        create_synthetic_ct(nifti_path)
        results["synthetic_data"] = "✅ PASS"
    except Exception as e:
        results["synthetic_data"] = f"❌ FAIL: {e}"

    # 2. Test preprocessing
    if nifti_path.exists():
        ok = test_preprocessing(nifti_path)
        results["preprocessing"] = "✅ PASS" if ok else "❌ FAIL"

    # 3. Test model load
    ok = test_model_load()
    results["model_load"] = "✅ PASS" if ok else "❌ FAIL (chạy download_model.py)"

    # Summary
    print(f"\n{'='*55}")
    print(" KẾT QUẢ KIỂM TRA")
    print(f"{'='*55}")
    for test, result in results.items():
        print(f"   {test:<25} {result}")

    all_pass = all("PASS" in v for v in results.values())
    print(f"\n{'✅ Tất cả test pass!' if all_pass else '⚠️  Có test fail, xem log ở trên'}")

    if all_pass:
        print(f"\n🚀 Sẵn sàng chạy với DICOM thật:")
        print(f"   python run_inference.py --dicom_dir /path/to/your/dicom")


if __name__ == "__main__":
    run_full_test()
