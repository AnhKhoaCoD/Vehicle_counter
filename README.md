# 🚗 Vehicle Counter — YOLOv8 + ByteTrack

Nhận diện và đếm **Car** & **Truck** từ video có sẵn bằng YOLOv8 + ByteTrack.

---

## 📦 Cài đặt

```bash
# 1. Tạo virtual environment (khuyên dùng)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

# 2. Cài thư viện
pip install -r requirements.txt
```

> Lần đầu chạy, script sẽ tự tải `yolov8n.pt` (~6MB) về máy.

---

## 🚀 Chạy

```bash
# Cơ bản
python count_vehicles.py --input video.mp4 --output output.mp4

# Tùy chỉnh vị trí đường đếm (0.0 = trên cùng, 1.0 = dưới cùng)
python count_vehicles.py --input video.mp4 --output output.mp4 --line 0.45

# Hiển thị realtime (cần màn hình, không dùng khi SSH)
python count_vehicles.py --input video.mp4 --output output.mp4 --show

# Dùng model to hơn cho độ chính xác cao hơn
python count_vehicles.py --input video.mp4 --output output.mp4 --model yolov8m.pt
```

---

## 📋 Tham số

| Tham số   | Mặc định      | Mô tả                                          |
|-----------|---------------|------------------------------------------------|
| `--input` | *(bắt buộc)*  | Đường dẫn video đầu vào                        |
| `--output`| *(bắt buộc)*  | Đường dẫn video đầu ra                         |
| `--model` | `yolov8n.pt`  | Model YOLO (`n`=nhanh, `s/m/l/x`=chính xác)    |
| `--conf`  | `0.4`         | Ngưỡng confidence (0.0–1.0)                    |
| `--line`  | `0.5`         | Vị trí đường đếm theo chiều cao video          |
| `--show`  | `False`       | Hiển thị cửa sổ realtime                       |

---

## 🎯 Output

Video đầu ra có:
- **Bounding box** màu cam (Car) / xanh dương (Truck)
- **Track ID** và tên loại xe trên mỗi bounding box
- **Counting line** màu đỏ ngang giữa màn hình
- **Bảng thống kê** góc trên trái: số lượng từng loại + tổng

Terminal in kết quả tổng khi xử lý xong:
```
========================================
  KẾT QUẢ ĐẾM XE
========================================
  Car       : 47
  Truck     : 12
  TOTAL     : 59
========================================
```

---

## 🔧 Thêm loại xe khác

Mở `count_vehicles.py`, tìm phần `VEHICLE_CLASSES` và thêm vào:

```python
VEHICLE_CLASSES = {
    2: "Car",
    3: "Motorcycle",   # ← thêm
    5: "Bus",          # ← thêm
    7: "Truck",
}
```

COCO class IDs phổ biến: `2`=car, `3`=motorcycle, `5`=bus, `7`=truck

---

## 🎥 Test video mẫu

Tải video traffic từ:
- https://www.pexels.com/search/videos/traffic/
- https://mixkit.co/free-stock-video/traffic/

---

## 📁 Cấu trúc project

```
vehicle-counter/
├── count_vehicles.py   ← Script chính
├── requirements.txt    ← Thư viện cần cài
└── README.md
```
