import os
from ultralytics import YOLO

# run on linux/colab since tflite export doesn't work on windows
weights_path = "runs/detect/runs/train/baseline_yolo11n/weights/best.pt"
model = YOLO(weights_path)

out_file = model.export(
    format="tflite",
    int8=True,
    imgsz=640,
    data="dataset/data.yaml"
)

pt_size = os.path.getsize(weights_path) / (1024 * 1024)
tflite_size = os.path.getsize(out_file) / (1024 * 1024)
saved_pct = ((pt_size - tflite_size) / pt_size) * 100

print("Exported:", out_file)
print("PT size:", round(pt_size, 2), "MB")
print("TFLite size:", round(tflite_size, 2), "MB")
print("Size reduced by:", round(saved_pct, 1), "%")