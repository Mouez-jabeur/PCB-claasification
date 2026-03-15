from ultralytics import YOLO
from pathlib import Path

MODEL_PATH = "runs/classify/pcb_classifier/weights/best.pt"
TEST_DIR = "test_images"

def main():

    model = YOLO(MODEL_PATH)

    results = model.predict(TEST_DIR)

    for r in results:

        img = Path(r.path).name
        label = r.names[r.probs.top1]
        confidence = float(r.probs.top1conf)

        print(f"\nImage: {img}")
        print(f"Prediction: {label}")
        print(f"Confidence: {confidence:.2f}")

if __name__ == "__main__":
    main()