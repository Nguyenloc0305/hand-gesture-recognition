# Nhận diện ký hiệu tay qua webcam

Nhận 6 cử chỉ tay (A, B, C, Five, Point, V) từ webcam bằng PyTorch và MediaPipe, có thể dùng để điều khiển trình chiếu, âm lượng và phát nhạc. Đồ án môn học, làm nhóm 2 người.

## Cách hoạt động

1. MediaPipe tìm bàn tay và 21 điểm mốc.
2. MobileNetV2 phân loại vùng ảnh bàn tay, cho 6 giá trị logit.
3. 15 đặc trưng hình học (góc và khoảng cách ngón tay) được ghép với 6 logit rồi đưa qua một mạng nhỏ 21 → 64 → 6.
4. Nếu không tìm thấy bàn tay, hệ thống dùng mô hình dự phòng trên toàn khung hình.

## Kết quả

| Đánh giá | Số ảnh/khung | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Bản đầu (MobileNetV2, toàn ảnh) trên tập test | 813 | 0,919 | 0,910 |
| Bản ghép đặc trưng trên webcam, trước hiệu chỉnh | 285 | 0,804 | 0,812 |
| Bản ghép đặc trưng trên webcam, sau hiệu chỉnh | 285 | 0,989 | 0,988 |

**Đọc các con số này thế nào:**

- Ba dòng trên dùng dữ liệu khác nhau nên không so trực tiếp với nhau, trừ hai dòng webcam.
- Ảnh webcam để hiệu chỉnh và để đánh giá đến từ cùng người dùng, cùng máy quay. Con số 0,989 là mức thích nghi với môi trường đó, chưa chứng minh chạy tốt với người khác.
- Mô hình sau hiệu chỉnh chưa được đánh giá trên tập test gốc.
- Ở bản đầu, cử chỉ V yếu nhất (F1 0,685), hay nhầm với Point.

![Ma trận nhầm lẫn sau hiệu chỉnh](outputs/p15/p15_on_calibration_val_confusion.png)

## Chạy thử

Đã kiểm tra với Python 3.11. Các mô hình cần cho demo có sẵn trong `models/`.

```bash
python -m pip install -r requirements.txt
python demo_calibrated.py --smoke-test   # kiểm tra, không mở camera
python demo_calibrated.py                # mở webcam, phím q để thoát
```

Điều khiển máy tính (dùng mô hình của giai đoạn P9) mặc định chỉ chạy thử, không bấm phím thật:

```bash
python control_app.py --dry-run
python control_app.py --enable-actions   # bật bấm phím thật
```

| Cử chỉ | Hành động |
|---|---|
| A / Point | Lùi / tới một slide |
| B / Five | Giảm / tăng âm lượng |
| V | Phát hoặc tạm dừng |
| C | Không làm gì |

## Nội dung repo

- `src/`: tiền xử lý, mô hình, đặc trưng hình học, suy luận và bộ điều khiển.
- `outputs/`: chỉ số, báo cáo và biểu đồ của từng giai đoạn.
- `docs/QUY_TRINH_P1_P15.md`: nhật ký đầy đủ 15 giai đoạn và lệnh chạy lại.

Bộ dữ liệu 5.434 ảnh và ảnh webcam **không** có trong repo. Để huấn luyện lại, đặt ảnh vào `dataset/<A|B|C|Five|Point|V>/`. Một số file được nhắc trong nhật ký cũng không được đưa lên vì lý do này.
