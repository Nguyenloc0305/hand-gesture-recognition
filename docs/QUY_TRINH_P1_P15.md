# Hand Gesture Recognition

Dự án hiện đã hoàn thành P1 (Dataset Audit) và P2 (Data Integrity & Split). Dataset gốc chỉ được đọc;
không có ảnh nào bị di chuyển, chỉnh sửa, resize hay augmentation.

## Cài đặt

Yêu cầu Python 3.9 trở lên:

```bash
python -m pip install -r requirements.txt
```

## P1 — Dataset Audit

```bash
python inspect_dataset.py
```

Kết quả gồm thống kê, ảnh mẫu, biểu đồ phân bố và báo cáo trong `outputs/`.

## P2 — Integrity, duplicate và split

Chạy đúng thứ tự:

```bash
python build_manifest.py
python prepare_dataset.py
python validate_split.py
```

1. `build_manifest.py` kiểm tra cấu trúc `dataset/`, đọc ảnh, tính MD5/SHA256/pHash và tạo các báo cáo duplicate/sequence.
2. `prepare_dataset.py` giữ các connected component exact/near-duplicate trong cùng split, sau đó tạo `data_split.csv` theo mục tiêu 70/15/15 với seed 42.
3. `validate_split.py` kiểm tra sample, class, đường dẫn, leakage, tỷ lệ và reproducibility. Kết quả mong đợi cuối cùng là `P2 PASS`.

`train`, `complex`, `uniform` trong filename chỉ được giữ ở cột `original_group`; chúng không phải train/val/test split.
Sequence từ numeric index chỉ là dấu hiệu tương quan có thể có vì dataset không cung cấp subject ID hoặc video ID.

P2 không triển khai preprocessing, DataLoader, CNN, training, webcam, MediaPipe hoặc điều khiển máy tính.

## P3 — DataLoader và preprocessing

```bash
python test_dataloader.py
```

Script đọc trực tiếp frozen split từ P2, tạo train/validation/test DataLoader, kiểm tra toàn bộ 5.434 ảnh,
batch shape, dtype, label, NaN/Inf và class counts. Script cũng tạo:

- `outputs/dataloader_samples.png`
- `outputs/augmentation_samples.png`
- `outputs/dataloader_report.txt`

Preprocessing giữ aspect ratio, padding về 224×224 và dùng ImageNet normalization. Train có augmentation
bảo thủ; validation/test deterministic. Horizontal flip mặc định tắt và không có vertical flip.

P3 chưa xây dựng hoặc huấn luyện model.

## P4 — Model Architecture

```bash
python test_model.py
```

P4 tạo MobileNetV2 pretrained ImageNet làm model mặc định và ResNet18 làm model đối chứng, thay classifier
thành 6 raw logits, rồi kiểm tra feature extraction, partial unfreeze, full fine-tuning, forward pass,
parameter counts và device compatibility bằng batch thật từ P3.

Kết quả được lưu tại `outputs/model_config.json` và `outputs/model_report.txt`.

P4 **không huấn luyện model**: chưa có loss, optimizer, scheduler, epoch, metric hay checkpoint.

## P5 — Training

Baseline mặc định là MobileNetV2 pretrained ở chế độ Feature Extraction, CrossEntropyLoss không trọng số,
AdamW (`lr=1e-3`), tối đa 20 epoch và early stopping theo validation Macro F1:

```bash
python train.py
```

Các experiment tùy chọn (không tự chạy):

```bash
python train.py --weighted-loss --run-name weighted_loss
python train.py --unfreeze-last-n 1 --lr 1e-4 --run-name partial_finetune
python train.py --resume models/last_model.pth
```

Run baseline mặc định ghi `best_model.pth`/`last_model.pth` vào `models/` và history, config, report,
loss/accuracy/F1 curves vào `outputs/`. Run name tùy chỉnh dùng `models/<run-name>/` và
`outputs/runs/<run-name>/` để không ghi đè baseline.

Model selection chỉ dùng **validation Macro F1**. Test set 813 ảnh được giữ kín cho P6; P5 không iterate
test loader, không báo test metric và không tạo test confusion matrix.

## P6 — Final Test Evaluation

```bash
python evaluate.py
```

P6 load `models/best_model.pth` và chạy inference đúng một lần trên 813 ảnh frozen test với transform eval
từ P3. Script không train, không optimizer và không sửa checkpoint. Kết quả gồm final metrics, per-class
metrics, classification report, raw/normalized confusion matrix, prediction từng ảnh, confidence và
misclassification analysis trong `outputs/`.

Test set chỉ dùng cho final evaluation. Không dùng kết quả P6 để tune lại model rồi gọi đó là untouched test.

## P7 — Controlled Model Improvement

P7 chạy tuần tự hai experiment chỉ dùng train + validation; không chạy lại test set:

```bash
python experiment_p7.py --experiment weighted
python experiment_p7.py --experiment finetune
python experiment_p7.py --compare
```

- E1 chỉ đổi baseline sang weighted CrossEntropyLoss.
- E2 giữ loss không trọng số, khởi tạo từ P5 best checkpoint và unfreeze logical block cuối với LR `1e-4`.
- Model được chọn bằng validation Macro F1; ngưỡng gần tương đương `0.002` chỉ là engineering heuristic.

Kết quả nằm trong `outputs/p7/` và `models/p7/`. Baseline P5 và artifact P6 không bị ghi đè.

## P8 — MediaPipe Hand ROI (offline)

P8 chỉ đọc ảnh thuộc frozen `train` và `val`; test và webcam không được sử dụng. Chạy theo thứ tự:

```bash
python inspect_mediapipe_roi.py
python prepare_roi_manifest.py --visual-quality pass --quality-notes "manual review notes"
python train_roi.py
python evaluate_roi_validation.py
```

`prepare_roi_manifest.py` chỉ được đánh dấu `pass` sau khi xem
`outputs/p8/mediapipe_roi_samples.png`; script không chạy lại MediaPipe. ROI dùng bbox precomputed,
padding `0.20`, `ResizeWithPadding(224)` và augmentation P3. Kết quả classifier trên detected subset
luôn được báo cùng detection coverage và effective correct rate trên toàn validation.

Checkpoint ROI nằm tại `models/p8/best_roi_model.pth`; báo cáo và comparison nằm trong `outputs/p8/`.

## P9 — Hybrid real-time webcam inference

P9 load một lần ROI model P8 và full-frame fallback P7, dùng MediaPipe video tracking, threshold riêng,
moving-average smoothing và hand-presence grace gate. Không train và không đọc test set.

```bash
# Display-only demo; real OS actions are never enabled here.
python webcam_demo.py

# Safe control dry-run (also the default without a flag).
python control_app.py --dry-run
python control_app.py

# Explicit opt-in to the editable safe key mapping in src/gesture_controller.py.
python control_app.py --enable-actions

# External camera and deployment parameters.
python webcam_demo.py --camera 1 --roi-threshold 0.80 --fallback-threshold 0.85
python webcam_demo.py --smoothing-window 7 --stable-frames 5 --cooldown 1.5
```

Mặc định camera không mirror vì P3 không dùng horizontal flip. Phím `q` thoát và `r` reset smoother/controller.
`control_app.py` chỉ import `pyautogui` khi có `--enable-actions`; mọi chế độ khác chỉ display hoặc dry-run.
Mapping demo: A=previous slide, B=volume down, C=no action, Five=volume up, Point=next slide,
V=play/pause. Camera frames được xử lý local và không tự động lưu hoặc upload.

Runtime config/report/action log nằm trong `outputs/p9/`.

## P10 — CNN + 15 geometric feature fusion

P10 giữ nguyên P1–P9 và đóng băng P9 thành BEFORE trong `outputs/comparison/`. Hệ AFTER
giữ P8 ROI MobileNetV2 ở chế độ frozen, ghép 6 raw CNN logits với 15 đặc trưng hình học
từ chính 21 MediaPipe landmarks, rồi dùng fusion head 21→64→6. Scaler chỉ fit trên
3.504 detected training samples; so sánh model chỉ dùng cùng 754 detected validation samples P8.
Test split không được P10 đọc hoặc dùng để tuning.

Chạy baseline P9 đã đóng băng:

```bash
python demo_before.py
```

Chạy P10 fusion (MediaPipe thành công → fusion; thất bại → P7 full-frame fallback):

```bash
python demo_after.py
```

Cả hai demo chỉ display/dry-run, không bật `pyautogui` action. Có thể kiểm tra checkpoint,
mapping, scaler và dummy forward mà không mở camera:

```bash
python demo_before.py --smoke-test
python demo_after.py --smoke-test
```

Không cần rename, copy, sửa path hay chỉnh config thủ công. Sau live run, báo cáo mới
và `outputs/comparison/before_vs_after.csv` được cập nhật tự động. Gesture count
trong live report là runtime statistics, không phải accuracy khi không có ground-truth.

## P11 — Controlled BEFORE/AFTER live test

P11 đánh giá BEFORE và AFTER trên chính cùng frame webcam và có ground truth. Mỗi frame
chỉ chạy MediaPipe một lần; bbox, landmarks và quyết định hand-detected được chia sẻ cho
cả hai nhánh. BEFORE và AFTER có smoother, hand-grace và runtime state riêng, được reset
trước TEST phase của mỗi class. P11 không train, không tune threshold và không đọc test split.

Chạy protocol mặc định:

```bash
python live_compare.py
```

Nhấn `SPACE` để bắt đầu. Với mỗi gesture A, B, C, Five, Point, V, màn hình hiển thị
3 giây PREPARE rồi ghi 10 giây TEST. Nhấn `Q` để abort an toàn; session partial vẫn
được lưu nhưng không được gắn nhãn P11 PASS. Nhấn `S` để lưu screenshot hiện tại.

Tùy chọn camera/thời gian:

```bash
python live_compare.py --camera 0 --prepare-seconds 3 --test-seconds 10
```

Kiểm tra checkpoint, mapping, scaler và dummy forward mà không mở camera:

```bash
python live_compare.py --smoke-test
```

Kết quả session nằm trong `outputs/p11/`. P11 chỉ PASS khi cả sáu class đều hoàn tất
và có ít nhất một TEST frame. Video không được lưu mặc định; `--save-video` chỉ
lưu video đã annotate.

## P12 — Optimized 15 geometric features

P12 giữ nguyên P10/P11 và thay duy nhất representation hình học trong một controlled comparison:

- E0: P8 ROI CNN only.
- E1: P10 OLD 15 features.
- E2: NEW 15 features gồm 5 extension ratio, 5 multi-joint flexion, 1 thumb-index aperture và 4 angular spread.

P8 CNN logits được precompute/reuse giống nhau cho E1 và E2; chỉ E2 fusion head được train. Scaler V2
fit trên detected training samples, model selection chỉ dùng detected validation samples. Test split và
P11 webcam frames không được đọc cho training, scaler, epoch selection hoặc threshold tuning.

Chạy lại extraction/training E2:

```bash
python train_fusion_v2.py
```

Recompute fair E0/E1/E2 validation comparison:

```bash
python evaluate_fusion_v2.py
```

Kiểm tra invariance của đúng 15 features V2:

```bash
python test_geometric_features_v2.py
```

Chạy optimized demo với threshold P10 giữ nguyên:

```bash
python demo_optimized.py
```

Static startup không mở camera:

```bash
python demo_optimized.py --smoke-test
```

Kết quả offline hiện tại cho thấy E2 và E1 có cùng prediction trên 754 detected validation frames.
Điều này không chứng minh NEW features cải thiện live accuracy; cần một controlled live phase riêng sau
khi P12 được kiểm tra, và P12 không tự triển khai phase đó.

## P13 — OLD 15 vs NEW 15 same-frame live test

P13 là controlled live evaluation có ground truth, không training và không đọc dataset test split. Mỗi
camera frame chỉ chạy MediaPipe một lần, dùng một bbox/ROI và một P8 ROI CNN forward. Chính cùng tensor
6 CNN logits được ghép lần lượt với OLD 15 và NEW 15; hai nhánh chỉ khác feature representation, scaler
và fusion head. Mỗi nhánh có smoother, stable counter và hand-grace state riêng.

Chạy session mặc định:

```bash
python live_compare_features.py
```

Nhấn `SPACE` để bắt đầu, sau đó trình diễn A, B, C, Five, Point và V. Mỗi class có 3 giây PREPARE và
10 giây TEST. `Q` lưu session partial và thoát an toàn; `S` lưu screenshot đã annotate. Dùng `--debug`
để hiển thị thêm raw prediction trước confidence/smoothing.

```bash
python live_compare_features.py --camera 0 --prepare-seconds 3 --test-seconds 10 --debug
```

Static validation không mở camera:

```bash
python live_compare_features.py --smoke-test
```

Kết quả thật được tạo trong `outputs/p13/`, gồm all-frame, detected-only raw/final, per-class recall,
paired frame analysis, enhanced confusion matrices và timing từng component. P13 chỉ PASS sau khi đủ
cả sáu class; session partial không được gắn nhãn PASS. P13 frame CSV là evaluation-only và không được
dùng làm training data.
# P14 — Automatic Best-15 feature selection

P14 combines the frozen P10 OLD15 and P12 NEW15 vectors into a 30-feature pool. It ranks features with TRAIN-only ANOVA, mutual information, ExtraTrees importance, and priority-pair separation, then selects exactly 15 through five-fold TRAIN-only greedy forward selection. Official validation is used only to train/choose the final fusion checkpoint and compare E0–E3. Test and P13 live data are not used.

Run the completed artifacts with:

```powershell
python test_feature_pool.py
python test_feature_selection.py
python verify_p14.py
python demo_auto15.py --smoke-test
python demo_auto15.py
```

The last command is the optional webcam demo; it is never launched automatically by the P14 pipeline.

## P15 — Live calibration and domain adaptation

P15 requires a new, labeled webcam calibration session. Collection is automatic, limited to about five accepted samples per second by default, resumable, and stores raw frames, hand ROIs, landmarks, and the frozen P14 30-feature pool. `Q` safely flushes and exits; `D` removes only the most recently accepted sample. P11/P13 and the original test split are never training inputs.

Run each stage in order:

```powershell
python collect_live_calibration.py
python audit_live_calibration.py
python prepare_live_calibration.py
python train_calibrated_fusion.py
python evaluate_calibrated_fusion.py
python test_calibration_pipeline.py
python demo_calibrated.py --smoke-test
python demo_calibrated.py
```

The collector targets A=150, B=150, C=250, Five=300, Point=200, and V=300. The final webcam command remains manual and thresholds stay unchanged.
