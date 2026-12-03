import argparse
import os
import time
import cv2
import numpy as np
import psycopg
from dotenv import load_dotenv

load_dotenv()

# COCO class IDs for supported vehicle categories
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

COLOR_NAMES = ("Red", "White", "Black", "Blue", "Silver", "Grey", "Other")


def classify_vehicle_color(frame, bbox):
    """Classify the dominant body colour of a vehicle crop using HSV thresholds."""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = bbox

    # Focus on the central body area to reduce road and windshield noise
    box_w = x2 - x1
    box_h = y2 - y1
    crop_x1 = max(0, int(x1 + box_w * 0.20))
    crop_x2 = min(width, int(x2 - box_w * 0.20))
    crop_y1 = max(0, int(y1 + box_h * 0.35))
    crop_y2 = min(height, int(y2 - box_h * 0.20))

    crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
    if crop.size == 0 or crop.shape[0] < 2 or crop.shape[1] < 2:
        return "Other"

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    low_sat = sat < 45
    dark_val = val < 45

    masks = {
        "Black": (low_sat & (val < 55)) | (~low_sat & dark_val),
        "Grey": low_sat & (val >= 55) & (val < 135),
        "Silver": low_sat & (val >= 135) & (val < 200),
        "White": low_sat & (val >= 200),
        "Red": (~low_sat & ~dark_val) & ((hue <= 10) | (hue >= 165)),
        "Blue": (~low_sat & ~dark_val) & (hue >= 95) & (hue <= 135),
    }

    counts = {name: int(np.count_nonzero(mask)) for name, mask in masks.items()}
    total_pixels = crop.shape[0] * crop.shape[1]
    counts["Other"] = max(0, total_pixels - sum(counts.values()))

    # Prefer vivid chromatic paint (Red/Blue) if it covers a clear share of the body
    for vivid in ("Red", "Blue"):
        if counts[vivid] >= total_pixels * 0.22:
            return vivid

    return max(COLOR_NAMES, key=lambda name: counts[name])


class LineCrossingCounter:
    """Tracks vehicle positions across frames and counts each ID once on line crossing."""

    def __init__(self, line_position=0.75, orientation="horizontal"):
        if not 0.0 < line_position < 1.0:
            raise ValueError("line_position must be between 0 and 1")
        if orientation not in ("horizontal", "vertical"):
            raise ValueError("orientation must be 'horizontal' or 'vertical'")

        self.line_position = line_position
        self.orientation = orientation
        self.previous_positions = {}
        self.counted_ids = set()
        self.entry_count = 0
        self.exit_count = 0

    def get_line_coord(self, frame_shape):
        height, width = frame_shape[:2]
        axis_size = height if self.orientation == "horizontal" else width
        return int(axis_size * self.line_position)

    def update(self, track_id, bbox, frame_shape):
        """Return 'Entry', 'Exit', or None if the vehicle did not cross or was already counted."""
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        curr_pos = cy if self.orientation == "horizontal" else cx
        line_coord = self.get_line_coord(frame_shape)

        prev_pos = self.previous_positions.get(track_id)
        self.previous_positions[track_id] = curr_pos

        if track_id in self.counted_ids or prev_pos is None:
            return None

        direction = None
        if prev_pos < line_coord <= curr_pos:
            direction = "Entry"
            self.entry_count += 1
        elif prev_pos > line_coord >= curr_pos:
            direction = "Exit"
            self.exit_count += 1

        if direction is not None:
            self.counted_ids.add(track_id)

        return direction


def save_vehicle_event(conn, vehicle_id, vehicle_type, color, direction):
    """Insert a single line-crossing event into PostgreSQL."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO vehicle_events (vehicle_id, vehicle_type, color, direction)
            VALUES (%s, %s, %s, %s)
            """,
            (int(vehicle_id), vehicle_type, color, direction),
        )
    conn.commit()


def open_video_source(source):
    """Open an RTSP stream or local MP4 video file."""
    if str(source).lower().startswith("rtsp://"):
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
        return cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    return cv2.VideoCapture(source)


def draw_overlay(frame, counter, detections):
    """Draw counting line, vehicle boxes, and Entry/Exit counters on the frame."""
    height, width = frame.shape[:2]
    line_coord = counter.get_line_coord(frame.shape)

    if counter.orientation == "horizontal":
        cv2.line(frame, (0, line_coord), (width, line_coord), (0, 255, 255), 2)
    else:
        cv2.line(frame, (line_coord, 0), (line_coord, height), (0, 255, 255), 2)

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        box_color = (0, 200, 0) if det["track_id"] not in counter.counted_ids else (255, 180, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

        label = f"#{det['track_id']} {det['vehicle_type']} {det['color']} {det['confidence']:.2f}"
        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            box_color,
            2,
        )

    summary = f"Total: {len(counter.counted_ids)} | Entry: {counter.entry_count} | Exit: {counter.exit_count}"
    cv2.putText(frame, summary, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)


def resize_for_display(frame, max_width=450, max_height=800):
    height, width = frame.shape[:2]
    scale = min(max_width / width, max_height / height)
    if scale >= 1.0:
        return frame
    return cv2.resize(frame, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)


def run_pipeline(
    source,
    model_path,
    database_url=None,
    line_position=0.75,
    line_orientation="horizontal",
    display=True,
    dry_run=False,
    max_frames=None,
):
    """Run real-time YOLO11n + ByteTrack vehicle detection, colour classification, and counting."""
    from ultralytics import YOLO

    model = YOLO(model_path)
    counter = LineCrossingCounter(line_position=line_position, orientation=line_orientation)
    is_rtsp = str(source).lower().startswith("rtsp://")

    cap = open_video_source(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {source}")

    conn = None
    if not dry_run:
        if not database_url:
            raise RuntimeError("DATABASE_URL is required unless --dry-run is enabled")
        conn = psycopg.connect(database_url)

    events = []
    frame_count = 0

    try:
        print(f"Vehicle Analytics Pipeline started on: {source}")
        while True:
            ret, frame = cap.read()
            if not ret:
                if is_rtsp:
                    print("RTSP stream interrupted, reconnecting...")
                    cap.release()
                    time.sleep(1.0)
                    cap = open_video_source(source)
                    if cap.isOpened():
                        continue
                break

            frame_count += 1
            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=list(VEHICLE_CLASSES.keys()),
                imgsz=640,
                verbose=False,
            )

            detections = []
            for result in results:
                boxes = result.boxes
                if boxes is None or boxes.id is None:
                    continue

                for box in boxes:
                    if box.id is None:
                        continue
                    class_id = int(box.cls[0])
                    if class_id not in VEHICLE_CLASSES:
                        continue

                    track_id = int(box.id[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    bbox = (x1, y1, x2, y2)
                    vehicle_type = VEHICLE_CLASSES[class_id]
                    confidence = float(box.conf[0])
                    color = classify_vehicle_color(frame, bbox)

                    direction = counter.update(track_id, bbox, frame.shape)
                    if direction is not None:
                        event = {
                            "vehicle_id": track_id,
                            "vehicle_type": vehicle_type,
                            "color": color,
                            "direction": direction,
                        }
                        events.append(event)
                        print(f"Crossing event: {event}")
                        if conn is not None:
                            save_vehicle_event(conn, track_id, vehicle_type, color, direction)

                    detections.append(
                        {
                            "track_id": track_id,
                            "vehicle_type": vehicle_type,
                            "color": color,
                            "confidence": confidence,
                            "bbox": bbox,
                        }
                    )

            if display:
                draw_overlay(frame, counter, detections)
                cv2.imshow("Real-Time Vehicle Analytics", resize_for_display(frame))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if max_frames is not None and frame_count >= max_frames:
                break
    finally:
        cap.release()
        if display:
            cv2.destroyAllWindows()
        if conn is not None:
            conn.close()

    print(
        f"Pipeline finished. Frames={frame_count}, Total={len(counter.counted_ids)}, "
        f"Entry={counter.entry_count}, Exit={counter.exit_count}"
    )
    return events


def parse_args():
    parser = argparse.ArgumentParser(description="Real-Time Vehicle Analytics Pipeline")
    parser.add_argument("--source", default=os.getenv("VIDEO_SOURCE", "videos/traffic.mp4"))
    parser.add_argument("--model", default=os.getenv("MODEL_PATH", "yolo11n.pt"))
    parser.add_argument("--line-position", type=float, default=float(os.getenv("LINE_POSITION", "0.75")))
    parser.add_argument(
        "--line-orientation",
        choices=("horizontal", "vertical"),
        default=os.getenv("LINE_ORIENTATION", "horizontal"),
    )
    parser.add_argument("--no-display", action="store_true", help="Run without OpenCV preview window")
    parser.add_argument("--dry-run", action="store_true", help="Skip PostgreSQL writes")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N frames")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(
        source=args.source,
        model_path=args.model,
        database_url=os.getenv("DATABASE_URL"),
        line_position=args.line_position,
        line_orientation=args.line_orientation,
        display=not args.no_display,
        dry_run=args.dry_run,
        max_frames=args.max_frames,
    )
