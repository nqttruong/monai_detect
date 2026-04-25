# Lung Nodule Detection — Hướng 1: Pretrained Model

## Cấu trúc project
```
lung_nodule_detection/
├── setup_env.sh          # Bước 1: Cài môi trường
├── download_model.py     # Bước 2: Download pretrained model
├── run_inference.py      # Bước 3: Chạy inference trên DICOM thật
├── test_pipeline.py      # Test nhanh trước khi dùng data thật
├── model_weights/        # Model sẽ download về đây
│   └── lung_nodule_ct_detection/
│       ├── configs/inference.json
│       └── models/model.pt
├── results/              # Kết quả inference
│   ├── nifti/           # File NIfTI convert từ DICOM
│   └── reports/         # Báo cáo .json + .txt
└── data/
    └── dicom_test/      # Thư mục đặt DICOM test
```

---

## Chạy từng bước

### Bước 1 — Cài môi trường
```bash
bash setup_env.sh
conda activate lung_nodule
```

### Bước 2 — Download model (~200MB)
```bash
python download_model.py
```
Model `lung_nodule_ct_detection` từ MONAI Model Zoo, train trên 888 CT scans từ LUNA16.

### Bước 3 — Test trước khi dùng data thật
```bash
python test_pipeline.py
```
Tạo CT giả và chạy qua toàn bộ pipeline. Nếu pass hết → dùng DICOM thật.

### Bước 4 — Chạy inference với DICOM thật
```bash
# 1 bệnh nhân (DICOM trực tiếp trong folder)
python run_inference.py --dicom_dir data/dicom_test/patient_001

# Nhiều bệnh nhân (mỗi subfolder = 1 BN)
python run_inference.py --dicom_dir data/dicom_test

# Tùy chỉnh ngưỡng confidence (mặc định 0.3)
python run_inference.py --dicom_dir data/dicom_test --conf_threshold 0.5
```

---

## Cấu trúc DICOM đầu vào

```
# Cách 1 — 1 bệnh nhân
data/dicom_test/
├── slice_001.dcm
├── slice_002.dcm
└── ...

# Cách 2 — Nhiều bệnh nhân
data/dicom_test/
├── patient_001/
│   ├── slice_001.dcm
│   └── ...
├── patient_002/
│   └── ...
```

---

## Output

### JSON report (`results/reports/patient_001.json`)
```json
{
  "generated_at": "2025-01-15T14:30:00",
  "patient": { "PatientID": "001", "StudyDate": "20240101" },
  "total_nodules": 2,
  "detections": [
    {
      "id": 1,
      "score": 0.87,
      "diameter_mm": 8.2,
      "lung_rads": "Lung-RADS 3 (Probably benign)",
      "center_voxel": [234, 180, 45]
    }
  ],
  "summary": "Phát hiện 2 nodule."
}
```

### Text report (`results/reports/patient_001.txt`)
```
================================================================
  BÁO CÁO PHÁT HIỆN NODULE PHỔI (AUTO - AI ASSISTED)
================================================================
  Bệnh nhân  : 001
  Ngày chụp  : 20240101
  ...
```

---

## Xử lý sự cố thường gặp

| Lỗi | Nguyên nhân | Giải pháp |
|-----|-------------|-----------|
| `CUDA out of memory` | GPU không đủ VRAM | Thêm `--conf_threshold 0.5` hoặc dùng CPU |
| `No DICOM series found` | Không tìm thấy .dcm | Kiểm tra đường dẫn và format file |
| `Model not found` | Chưa download | Chạy `python download_model.py` |
| Phát hiện quá nhiều FP | Threshold thấp | Tăng `--conf_threshold 0.5` |
| Bỏ sót nhiều nodule | Threshold cao | Giảm `--conf_threshold 0.2` |

---

## Kết quả không đủ tốt → Hướng 2

Nếu sau khi test với data thật mà kết quả chưa đủ tốt (nhiều false positive hoặc bỏ sót), chuyển sang **Hướng 2: Fine-tune** với DICOM từ bệnh viện của bạn.

- Cần 50–200 CT scans có annotation từ bác sĩ
- Fine-tune 50 epoch, ~1–3 ngày
- Kết quả thường cải thiện đáng kể


# Chay trong tmux (khong bi ngat khi dong terminal)
tmux new -s finetune
# ... chay lenh tren ...
# De tach ra: Ctrl+B, D
# Quay lai xem: tmux attach -t finetune


# Sau khi finetune_luna16.py xong
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python self_training.py \
    --dicom_dir        /home/truong/Downloads/data_ct_dcm \
    --ckpt             finetune_out/best_model.pt \
    --bundle_dir       model_weights/lung_nodule_ct_detection \
    --output           self_train_out \
    --rounds           3 \
    --pseudo_threshold 0.4 \
    --finetune_epochs  10