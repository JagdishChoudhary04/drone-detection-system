from ultralytics import YOLO
import os

def train():
    # Load model from previous run
    model_path = r"d:\Web Dev\Yolo Project\drone_bird_detection_experiment\weights\best.pt"
    if os.path.exists(model_path):
        print(f"Loading trained weights from {model_path}...")
        model = YOLO(model_path)
    else:
        print("Pretrained weights not found, starting fresh...")
        model = YOLO('yolov8n.pt')

    # Train the model
    print("Starting training for 1 more epoch...")
    results = model.train(
        data=r"d:\Web Dev\Yolo Project\dataset_combined\dataset.yaml",
        epochs=1,
        imgsz=640,
        patience=5,
        batch=-1,
        project=r"d:\Web Dev\Yolo Project",
        name='drone_bird_detection_experiment',
        exist_ok=True, # Overwrite again
        plots=True,
        save=True
    )
    
    # Export the model
    print("Exporting model to ONNX...")
    model.export(format='onnx')

    print("Training Complete. Results saved to drone_bird_detection_experiment")

if __name__ == '__main__':
    train()
