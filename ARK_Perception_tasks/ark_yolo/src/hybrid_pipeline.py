import time
import cv2
import numpy as np
from ultralytics import YOLO

MODEL_PATH = "models/best_int8.tflite"   # 3.02 MiB INT8 LiteRT model
FALLBACK_PT = "runs/detect/runs/train/baseline_yolo11n/weights/best.pt"

CONF_THRESH = 0.20          # Minimum confidence to accept a detected character
DIFF_THRESH = 18.0          # Avg brightness change inside ROI -> digit likely changed
TEMPLATE_MIN_SCORE = 0.80   # Below this -> camera bumped or blocked -> RECOVERY
LOCK_CHECK_EVERY = 30       # Periodic safety re-check (once every 30 frames)


def load_model():
    try:
        return YOLO(MODEL_PATH, task="detect")
    except Exception as e:
        print(f"[INFO] Falling back to {FALLBACK_PT} ({e})")
        return YOLO(FALLBACK_PT)


def run_yolo_and_read(model, frame):
    """Run YOLO once, sort boxes left-to-right, return reading + padded display ROI."""
    results = model.predict(source=frame, conf=CONF_THRESH, verbose=False)
    boxes = results[0].boxes
    names = results[0].names

    if len(boxes) == 0:
        return "", None, []

    detections = []
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        detections.append((x1, y1, x2, y2, conf, names[cls_id]))

    # Sort left-to-right by x1 so characters form the real meter reading
    detections.sort(key=lambda d: d[0])
    reading = "".join(d[5] for d in detections)

    # Wrap all detected characters into one padded "display" rectangle (ROI)
    h, w = frame.shape[:2]
    pad = 12
    rx1 = max(0, min(d[0] for d in detections) - pad)
    ry1 = max(0, min(d[1] for d in detections) - pad)
    rx2 = min(w, max(d[2] for d in detections) + pad)
    ry2 = min(h, max(d[3] for d in detections) + pad)

    return reading, (rx1, ry1, rx2, ry2), detections


def main(source=0):
    model = load_model()
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    state = "LOCKING"
    reading = ""
    roi = None              # (x1, y1, x2, y2) locked meter rectangle
    ref_roi_gray = None     # Previous ROI pixels (detects digit changes)
    ref_template = None     # Reference snapshot (detects camera bumps)
    frame_count = 0
    yolo_calls = 0

    prev_t = time.perf_counter()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if state in ("LOCKING", "RECOVERY"):
            yolo_calls += 1
            new_reading, new_roi, _ = run_yolo_and_read(model, frame)
            if new_roi is not None:
                reading = new_reading
                roi = new_roi
                x1, y1, x2, y2 = roi
                ref_roi_gray = gray[y1:y2, x1:x2].copy()
                ref_template = ref_roi_gray.copy()
                state = "TRACKING"
            else:
                state = "RECOVERY"

        elif state == "TRACKING":
            x1, y1, x2, y2 = roi
            curr_roi = gray[y1:y2, x1:x2]

            # 1) Failsafe: check if camera was bumped or meter blocked
            pad = 24
            sx1, sy1 = max(0, x1 - pad), max(0, y1 - pad)
            sx2, sy2 = min(gray.shape[1], x2 + pad), min(gray.shape[0], y2 + pad)
            search_patch = gray[sy1:sy2, sx1:sx2]
            match_score = cv2.matchTemplate(
                search_patch, ref_template, cv2.TM_CCOEFF_NORMED
            ).max()

            if match_score < TEMPLATE_MIN_SCORE:
                state = "RECOVERY"
            else:
                # 2) Compute asymmetry: tiny pixel diff instead of full CNN
                pixel_delta = float(cv2.absdiff(curr_roi, ref_roi_gray).mean())
                if pixel_delta > DIFF_THRESH or frame_count % LOCK_CHECK_EVERY == 0:
                    yolo_calls += 1
                    new_reading, _, _ = run_yolo_and_read(model, frame)
                    if new_reading:
                        reading = new_reading
                    ref_roi_gray = curr_roi.copy()

        # Draw live HUD
        now = time.perf_counter()
        fps = 1.0 / max(now - prev_t, 1e-6)
        prev_t = now

        color = (0, 220, 0) if state == "TRACKING" else (0, 140, 255)
        if roi is not None:
            x1, y1, x2, y2 = roi
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        cv2.putText(frame, f"State: {state} | FPS: {fps:.1f}", (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(frame, f"Reading: {reading or '--'} | YOLO calls: {yolo_calls}/{frame_count}",
                    (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("ARK Hybrid Smart Meter Reader", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main(source=0)