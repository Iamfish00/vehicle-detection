# Phát hiện phương tiện và giám sát giao thông

Ứng dụng Python phát hiện phương tiện trong ảnh, video và luồng camera. Chương trình vẽ khung, đếm theo loại xe trong từng khung hình và xuất video kèm bảng CSV để phân tích lại.

**YOLOv8 · OpenCV · PyTorch**   /   [Chạy thử](#chạy-thử) · [Kết quả đo](#kết-quả-đo) · [Đánh giá lại](#đánh-giá-lại) · [Huấn luyện](#huấn-luyện)

## Chạy thử

Chạy các lệnh từ thư mục gốc của repo. Lần đầu sử dụng, Ultralytics cần kết nối mạng để tải trọng số nếu chưa có trên máy.

```bash
git clone https://github.com/Iamfish00/vehicle-detection.git
cd vehicle-detection
python -m venv .venv
```

Kích hoạt môi trường bằng `.venv\Scripts\Activate.ps1` trên PowerShell hoặc `source .venv/bin/activate` trên macOS và Linux.

```bash
python -m pip install -r requirements.txt
python vehicle_classification/detect.py --source 0 --model yolov8n.pt
```

| Nguồn | Ví dụ |
| --- | --- |
| Ảnh | `python vehicle_classification/detect.py --source street.jpg` |
| Video | `python vehicle_classification/detect.py --source road.mp4 --show` |
| Thư mục video | `python vehicle_classification/detect.py --source test_files --output runs/batch` |
| Camera IP | `python vehicle_classification/detect.py --source rtsp://HOST/stream --show` |
| Mô hình tùy chỉnh | `python vehicle_classification/detect.py --source road.mp4 --model best.pt --scope all` |

Mặc định, chương trình dùng YOLOv8s với ngưỡng tin cậy 0,35 và 5 lớp đường bộ gồm xe đạp, ô tô, xe máy, xe buýt và xe tải. Dùng `--scope transport` để thêm tàu hỏa, tàu thuyền và máy bay. Với mô hình có tên lớp riêng, `--scope all` giữ mọi lớp của mô hình.

### Đọc kết quả

- **Ảnh và video** được lưu vào `runs/vehicles/`, mỗi nguồn một thư mục. Ví dụ, video `road.mp4` tạo tệp `road.mp4/annotated.mp4` và `road.mp4/counts.csv`. Dùng `--overwrite` để ghi lại hoặc `--no-save` để chỉ xem.
- **Camera** hiển thị trực tiếp. Dùng `--record --show` để ghi hình và CSV. Phím `P` tạm dừng, `S` lưu ảnh và `Q` thoát. Phím số đổi camera khi xem trực tiếp mà không ghi.
- **CSV** có một dòng cho mỗi frame, gồm số thứ tự, tổng số phương tiện, mức mật độ và số lượng theo lớp. Một xe hiện trong 10 frame tạo 10 lượt phát hiện. Hệ thống chưa gán ID để đếm xe duy nhất.
- **Mật độ** dùng quy tắc theo số xe quan sát được. Mức thấp ≤ 5, trung bình 6–10, cao ≥ 11. Các ngưỡng này phụ thuộc góc quay và chưa được hiệu chuẩn để kết luận ùn tắc.

## Kết quả đo

So sánh hai mô hình huấn luyện sẵn trên cùng **400 ảnh** thuộc [COCO val2017](https://cocodataset.org/#download). YOLOv8s phát hiện đúng thêm **25 hộp** ở ngưỡng 0,35 và tăng **11,62 điểm phần trăm mAP@50**. YOLOv8n xử lý nhanh hơn khoảng **2,61 lần** trên CPU thử nghiệm.

| Mô hình | mAP@50 | mAP@50–95 | Precision | Recall | F1 | Ảnh/giây |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n | 52,31% | 36,90% | 76,67% | 41,82% | 54,12% | **6,03** |
| YOLOv8s | **63,93%** | **46,45%** | **79,10%** | **50,91%** | **61,95%** | 2,31 |

| Mô hình | Phát hiện đúng | Báo nhầm | Bỏ sót | Trung vị | P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n | 115 | 35 | 160 | 156,73 ms | 238,16 ms |
| YOLOv8s | 140 | 37 | 135 | 401,70 ms | 662,94 ms |

**Giới hạn.** Mẫu gồm 400 ảnh validation có sẵn tại thời điểm thử nghiệm. Trong đó 66 ảnh chứa 275 hộp mục tiêu ngoài vùng crowd, gồm 171 ô tô, 41 xe tải, 30 xe buýt, 20 xe máy và 13 xe đạp. 334 ảnh còn lại vẫn tham gia đánh giá báo nhầm. Kết quả chỉ mô tả mẫu này. Cần đo riêng trên camera giao thông Việt Nam trước khi triển khai.

### Cách đo

- Dùng trọng số YOLOv8n và YOLOv8s từ [Ultralytics Assets v8.3.0](https://github.com/ultralytics/assets/releases/tag/v8.3.0). Kích thước suy luận `imgsz=640`, mỗi lượt một ảnh, NMS IoU 0,7.
- Dùng `pycocotools` để tính AP cho 5 lớp theo giao thức COCO bbox. Giữ dự đoán từ ngưỡng 0,001 để quét đường cong precision–recall. Tính precision, recall và F1 gộp với độ tin cậy ≥ 0,35 tại IoU 0,50, bỏ qua các kết quả được COCO đánh dấu ignore.
- Máy đo dùng Intel Core i7-10610U, PyTorch CPU 4 luồng. Sau 5 lượt khởi động, thời gian đo chỉ bao gồm `model.predict`. Đọc ảnh, vẽ và ghi video nằm ngoài phép đo. FPS trên cửa sổ chạy thử còn tính cả bước vẽ khung.
- Với khung 4K 3840 × 2160, 3 kênh uint8 và 5 loại xe cùng xuất hiện, bảng thống kê chỉ sao chép 170 hàng đầu. [Kiểm thử ROI](tests/test_detection.py) đo bộ đệm phụ **1,96 MB** thay vì **24,88 MB** khi sao chép toàn khung, giảm **92,1%**. Tỷ lệ này chỉ áp dụng cho bộ đệm bảng thống kê.

## Đánh giá lại

Tải ảnh validation và tệp `instances_val2017.json` từ [COCO 2017](https://cocodataset.org/#download). Thư mục ảnh cần chứa các tên tệp gốc trong [danh sách 400 ID](benchmarks/coco400.txt). Lệnh bên dưới kiểm tra đủ đầu vào và lưu kết quả riêng vào `runs/coco400.json`.

```bash
python -m pip install pycocotools==2.0.11 pytest
python benchmarks/evaluate.py --images data/val2017 --annotations data/annotations/instances_val2017.json
python -m pytest -q
```

[Xem kết quả gốc và SHA-256 trọng số](benchmarks/results.json) · [Mã đánh giá](benchmarks/evaluate.py) · [Kiểm thử cách tính chỉ số](tests/test_metrics.py)

## Huấn luyện

**YOLOv8 trên BDD100K.** Chuẩn bị ảnh trong `data/bdd/images/100k/train` và `data/bdd/images/100k/val`. Đặt hai tệp `bdd100k_labels_images_train.json` và `bdd100k_labels_images_val.json` trong `data/labels`. Bộ chuyển đổi tạo nhãn YOLO và tệp YAML cho 4 lớp bus, car, motorcycle, truck.

```bash
python vehicle_classification/convert_bdd100k_to_yolo.py --root data/bdd --annotations data/labels
python vehicle_classification/train_bdd100k.py --data data/bdd/bdd100k_data.yaml --epochs 20 --batch 8
```

**Phân loại ảnh bằng ResNet-18.** Chuẩn bị ảnh phương tiện đã cắt theo từng thư mục lớp. Chương trình chia dữ liệu 80/20 với seed 42, lưu trọng số có độ chính xác validation tốt nhất và danh sách lớp. Đây là tác vụ độc lập với phép đo YOLO ở trên.

```bash
python vehicle_classification/train_classification.py --data vehicle-10 --epochs 20
```

## Cấu trúc mã nguồn

| Thành phần | Vai trò |
| --- | --- |
| [detect.py](vehicle_classification/detect.py) | Đọc nguồn, lọc lớp, vẽ thông tin và xuất CSV |
| [convert_bdd100k_to_yolo.py](vehicle_classification/convert_bdd100k_to_yolo.py) | Chuyển đổi nhãn, cắt hộp tại biên ảnh và loại hộp không hợp lệ |
| [train_bdd100k.py](vehicle_classification/train_bdd100k.py) | Huấn luyện YOLO và tiếp tục từ checkpoint |
| [train_classification.py](vehicle_classification/train_classification.py) | Phân loại ảnh với ResNet-18 |
| [benchmarks/](benchmarks/) | Danh sách ảnh, mã đánh giá và kết quả tổng hợp |

Các lệnh `detect_video_v2.py` và `run_newmodel_webcam.py` vẫn gọi được qua bộ xử lý chung. Dùng `python vehicle_classification/detect.py --help` để xem các tham số hiện tại.
