"""
Vehicle Traffic Counter
=======================
Đếm lưu lượng xe trên đường từ video đầu vào.
Sử dụng: python vehicle_counter.py --input video.mp4 --output output.mp4

Yêu cầu:
    pip install opencv-python ultralytics numpy
"""

import cv2
import numpy as np
import argparse
from ultralytics import YOLO

# ─── Cấu hình ────────────────────────────────────────────────────────────────

# Các lớp xe cần đếm (theo COCO dataset)
VEHICLE_CLASSES = {
    2:  "Car",
    3:  "Motorcycle",
    5:  "Bus",
    7:  "Truck",
}

# Màu bounding box (dùng chung 1 màu trắng)
BOX_COLOR = (0, 255, 0)

# ─── Tracker đơn giản bằng centroid ──────────────────────────────────────────

class CentroidTracker:
    def __init__(self, max_disappeared=30, max_distance=80):
        self.next_id = 0
        self.objects = {}
        self.disappeared = {}
        self.class_map = {}
        self.counted_ids = set()

        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def register(self, centroid, class_id):
        self.objects[self.next_id] = centroid
        self.disappeared[self.next_id] = 0
        self.class_map[self.next_id] = class_id
        self.next_id += 1

    def deregister(self, obj_id):
        del self.objects[obj_id]
        del self.disappeared[obj_id]
        del self.class_map[obj_id]

    def update(self, detections):
        if len(detections) == 0:
            for obj_id in list(self.disappeared.keys()):
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    self.deregister(obj_id)
            return self._result()

        input_centroids = np.array([[d[0], d[1]] for d in detections])
        input_classes   = [d[2] for d in detections]

        if len(self.objects) == 0:
            for i in range(len(input_centroids)):
                self.register(input_centroids[i], input_classes[i])
            return self._result()

        obj_ids       = list(self.objects.keys())
        obj_centroids = np.array(list(self.objects.values()))

        D = np.linalg.norm(obj_centroids[:, np.newaxis] - input_centroids, axis=2)

        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        used_rows, used_cols = set(), set()

        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue
            if D[row, col] > self.max_distance:
                continue

            obj_id = obj_ids[row]
            self.objects[obj_id]     = input_centroids[col]
            self.class_map[obj_id]   = input_classes[col]
            self.disappeared[obj_id] = 0
            used_rows.add(row)
            used_cols.add(col)

        unused_rows = set(range(D.shape[0])) - used_rows
        unused_cols = set(range(D.shape[1])) - used_cols

        for row in unused_rows:
            obj_id = obj_ids[row]
            self.disappeared[obj_id] += 1
            if self.disappeared[obj_id] > self.max_disappeared:
                self.deregister(obj_id)

        for col in unused_cols:
            self.register(input_centroids[col], input_classes[col])

        return self._result()

    def _result(self):
        return {oid: (self.objects[oid], self.class_map[oid])
                for oid in self.objects}


# ─── Hàm vẽ HUD thông tin ────────────────────────────────────────────────────

def draw_hud(frame, total, fps):
    """Vẽ tổng số xe và FPS lên góc trái trên."""
    overlay = frame.copy()

    panel_w, panel_h = 220, 80
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h),
                  (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    cv2.putText(frame, f"FPS: {fps:.1f}", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    cv2.putText(frame, f"TOTAL: {total}", (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)


# ─── Chương trình chính ───────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Vehicle Traffic Counter")
    parser.add_argument("--input",      required=True,        help="Đường dẫn video đầu vào")
    parser.add_argument("--output",     default="output.mp4", help="Đường dẫn video đầu ra")
    parser.add_argument("--model",      default="yolov8n.pt", help="Model YOLOv8 (n/s/m/l/x)")
    parser.add_argument("--conf",       type=float, default=0.4,  help="Ngưỡng confidence (0-1)")
    parser.add_argument("--line-ratio", type=float, default=0.5,  help="Vị trí đường đếm (0-1)")
    parser.add_argument("--no-display", action="store_true",  help="Không hiện cửa sổ preview")
    args = parser.parse_args()

    # Mở video
    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise FileNotFoundError(f"Không mở được video: {args.input}")

    W  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    FPS_SRC = cap.get(cv2.CAP_PROP_FPS) or 30
    TOTAL_FRAMES = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    COUNT_LINE_Y = int(H * args.line_ratio)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(args.output, fourcc, FPS_SRC, (W, H))

    print(f"[INFO] Đang tải model {args.model} ...")
    model = YOLO(args.model)

    tracker = CentroidTracker(max_disappeared=25, max_distance=80)
    total_count = 0

    frame_idx   = 0
    fps_display = 0.0
    tick = cv2.getTickCount()

    print(f"[INFO] Bắt đầu xử lý: {TOTAL_FRAMES} frames | {W}x{H} @ {FPS_SRC:.1f} fps")
    print(f"[INFO] Đường đếm tại y = {COUNT_LINE_Y}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        # ── Detect ──────────────────────────────────────────────────────────
        results = model(frame, conf=args.conf, verbose=False)[0]

        detections = []

        for box in results.boxes:
            cls_id = int(box.cls[0])
            if cls_id not in VEHICLE_CLASSES:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            detections.append((cx, cy, cls_id, x1, y1, x2, y2))

        # ── Track ───────────────────────────────────────────────────────────
        track_input = [(d[0], d[1], d[2]) for d in detections]
        tracked = tracker.update(track_input)

        # ── Đếm xe qua đường ────────────────────────────────────────────────
        for obj_id, (centroid, cls_id) in tracked.items():
            cx, cy = int(centroid[0]), int(centroid[1])
            if cy >= COUNT_LINE_Y and obj_id not in tracker.counted_ids:
                tracker.counted_ids.add(obj_id)
                total_count += 1

        # ── Vẽ bounding box (không hiện loại xe, chỉ hiện ID) ───────────────
        for det in detections:
            cx, cy, cls_id, x1, y1, x2, y2 = det

            obj_id_label = "?"
            for oid, (c, _) in tracked.items():
                if abs(int(c[0]) - cx) < 5 and abs(int(c[1]) - cy) < 5:
                    obj_id_label = str(oid)
                    break

            cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, 2)
            tag = f"#{obj_id_label}"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), BOX_COLOR, -1)
            cv2.putText(frame, tag, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            cv2.circle(frame, (cx, cy), 4, BOX_COLOR, -1)

        # ── Vẽ đường đếm ────────────────────────────────────────────────────
        cv2.line(frame, (0, COUNT_LINE_Y), (W, COUNT_LINE_Y), (0, 255, 255), 2)
        cv2.putText(frame, "COUNTING LINE", (10, COUNT_LINE_Y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)

        # ── HUD ─────────────────────────────────────────────────────────────
        if frame_idx % 30 == 0:
            tock = cv2.getTickCount()
            fps_display = 30 / ((tock - tick) / cv2.getTickFrequency())
            tick = tock

        draw_hud(frame, total_count, fps_display)

        if frame_idx % 100 == 0:
            pct = frame_idx / TOTAL_FRAMES * 100 if TOTAL_FRAMES else 0
            print(f"  Frame {frame_idx}/{TOTAL_FRAMES} ({pct:.1f}%) | Tổng xe: {total_count}")

        out.write(frame)

        if not args.no_display:
            cv2.imshow("Vehicle Counter (Q để thoát)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[INFO] Người dùng dừng sớm.")
                break

    # ── Kết thúc ────────────────────────────────────────────────────────────
    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print("\n" + "=" * 35)
    print("  KẾT QUẢ ĐẾM XE")
    print("=" * 35)
    print(f"  TỔNG SỐ XE : {total_count} xe")
    print("=" * 35)
    print(f"\n[INFO] Video đã lưu tại: {args.output}")


if __name__ == "__main__":
    main()q