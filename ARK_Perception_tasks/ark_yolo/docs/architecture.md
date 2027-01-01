# Phase 3: Hybrid Edge Pipeline Architecture

## The Hardware Bottleneck
Running full YOLO inference on every frame hits 30+ FPS on a laptop GPU (RTX 5050), but drops to **1–2 FPS** on a Raspberry Pi CPU. Because the camera is mounted on a fixed bracket facing a stationary smart meter, re-detecting the entire frame 30 times every second is wasted work.

## Option A (Implemented): 3-State Hybrid Pipeline
Implemented in `src/hybrid_pipeline.py` using the 15-class model (`models/best_int8.tflite`):

1. **`LOCKING`:** Runs YOLO once, filters detections above `CONF_THRESH = 0.20`, sorts boxes left-to-right by `x1` to form the reading string, and wraps them into one padded **ROI** (`(rx1, ry1, rx2, ry2)`). Saves two grayscale snapshots: `ref_roi_gray` (for digit-change checks) and `ref_template` (for bump checks).
2. **`TRACKING` (fast OpenCV checks — skips YOLO):**
   - **Bump Failsafe:** Runs normalized cross-correlation (`cv2.matchTemplate` with `TM_CCOEFF_NORMED`) over a slightly padded search window around the ROI (`pad = 24`). If the max score drops below `0.80` (camera bumped or blocked), it switches to `RECOVERY`.
   - **Compute Asymmetry:** Computes `cv2.absdiff(curr_roi, ref_roi_gray).mean()`. If pixel change stays `<= 18.0`, YOLO is skipped completely and the cached reading is kept. YOLO only re-runs when pixels change significantly—or every `30` frames as a safety heartbeat.
3. **`RECOVERY`:** Triggered when lock is lost, re-running full-frame YOLO until the meter is re-acquired, then returns to `TRACKING`.

## Observed Results
- **Training (`baseline_yolo11n`, 50 epochs):** `mAP50 ≈ 0.99+`, `mAP50-95 ≈ 0.78`, `precision ≈ 0.94`, `recall ≈ 0.97+`, `val/cls_loss` down to `~0.8`.
- **INT8 Export (Google Colab / LiteRT):** `10.19 MiB` (FP32) → **`3.02 MiB` (INT8, `3.4×` smaller)**, calibrated across `357` quantization parameters / `574` tensors.
- **Validation Check (`frame_0004.jpg`):** Detected `0` (`0.67`), `.` (`0.59`), and `9` (`0.77`) cleanly while ignoring the unlit digit.
- **Confusion Matrix Note:** All `38` labeled ground-truth digits in `val/` landed on the diagonal (zero digit-to-digit errors), while `A`, `V`, `U`, and `-` had zero labeled `val/` samples. High counts in the `background` column point to unlabeled digits or low-threshold background detections in `val/`.
- **Hybrid Speed (laptop webcam test):** `~20 FPS` in `RECOVERY` (YOLO every frame) → **`62–92 FPS`** in `TRACKING` (OpenCV only), with instant flip to `RECOVERY` when the display moved.
- **Domain Shift Note:** Testing on a glowing red phone-clock screen with reflections caused missed detections compared to the crisp white/green hardware LEDs in the training set.

## Option B (Proposed Upgrade): 3-Class Relabeling + 7-Segment Decoding
While Option A works well for steady or slowly changing readings, rapidly changing digits would keep re-triggering YOLO via `absdiff` and hurt FPS on a Raspberry Pi.

The planned upgrade is relabeling the dataset into **3 classes (`0: display`, `1: segment`, `2: dot`)**:
- Run YOLO **only once** at startup/recovery to lock onto the display, each 7-segment character region, and decimal dots.
- On every frame afterward, run **zero YOLO**—just threshold or color-mask the tiny `20 × 20` pixel patches for the 7 bars (`a`–`g`) and decode the lit bitmask into `0`–`9` via a lookup table.
- Reuse the exact same `cv2.matchTemplate` failsafe to detect bumps and trigger re-acquisition.
