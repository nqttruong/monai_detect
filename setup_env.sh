#!/bin/bash
# ============================================================
# BƯỚC 1: Cài đặt môi trường cho Lung Nodule Detection
# Chạy: bash setup_env.sh
# ============================================================

set -e  # dừng nếu có lỗi

echo "======================================"
echo " Lung Nodule Detection - Setup Env"
echo "======================================"

# Tạo conda env riêng (tránh xung đột với project khác)
conda create -n lung_nodule python=3.10 -y
conda activate lung_nodule

echo "[1/4] Cài PyTorch với CUDA..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

echo "[2/4] Cài MONAI và dependencies..."
pip install \
    "monai[all]==1.3.0" \
    pydicom \
    SimpleITK \
    nibabel \
    scipy \
    scikit-image \
    matplotlib \
    pandas \
    tqdm \
    fire

echo "[3/4] Kiểm tra cài đặt..."
python -c "
import torch, monai
print(f'✅ PyTorch  : {torch.__version__}')
print(f'✅ MONAI    : {monai.__version__}')
print(f'✅ CUDA     : {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'   GPU      : {torch.cuda.get_device_name(0)}')
    print(f'   VRAM     : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
"

echo "[4/4] Tạo thư mục..."
mkdir -p model_weights results data/dicom_test

echo ""
echo "✅ Xong! Chạy bước tiếp:"
echo "   python download_model.py"
