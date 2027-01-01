# Task 2.2 — Smart Meter Reading on the Edge

Automated 7-segment smart-meter reading pipeline using **YOLO11n**, **static INT8 LiteRT quantization**, and a **3-state hybrid OpenCV + YOLO architecture** designed for Raspberry Pi deployment.

## Folder Structure
```text
ark_yolo/
├── dataset/
│   └── data.yaml                 # 15-class config (images/labels git-ignored)
├── src/
│   ├── step1_inspect_and_crop.py # Initial inference & left-to-right sorting
│   ├── train.py                  # Fine-tune yolo11n (50 epochs, RTX 5050)
│   ├── export_int8.py            # Static INT8 TFLite export (run on Linux/Colab)
│   └── hybrid_pipeline.py        # 3-state LOCKING / TRACKING / RECOVERY pipeline
├── models/
│   └── best_int8.tflite          # Exported INT8 LiteRT model (3.02 MiB)
└── docs/
    ├── baseline_results.png
    ├── baseline_confusion_matrix.png
    ├── phase0_notes.md
    └── architecture.md
