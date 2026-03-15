from ultralytics import YOLO

def main():

    model = YOLO("yolov8n-cls.pt")

    model.train(
        data="dataset",
        epochs=30,
        imgsz=224,
        batch=16,
        name="pcb_classifier"
    )

    print("\nTraining finished")
    print("Best model saved in runs/classify/pcb_classifier/weights/best.pt")

if __name__ == "__main__":
    main()