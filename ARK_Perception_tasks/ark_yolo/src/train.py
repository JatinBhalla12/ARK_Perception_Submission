from ultralytics import YOLO

def main():
    # Load pretrained YOLO11 Nano
    model = YOLO("models/yolo11n.pt")

    # Fine-tune on the 15-class smart meter dataset
    model.train(
        data="dataset/data.yaml",
        epochs=50,
        imgsz=640,
        batch=16,          
        device=0,           # GPU 0
        workers=4,          
        project="runs/train",
        name="baseline_yolo11n",
    )

if __name__ == "__main__":
    main()