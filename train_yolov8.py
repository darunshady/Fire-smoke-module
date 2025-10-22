from ultralytics import YOLO

# Path to your data.yaml and model
DATA_YAML = r'd:/Eit cv/data.yaml'
MODEL = 'yolov8n.pt'  # or yolov8s.pt for a slightly larger model

if __name__ == '__main__':
    model = YOLO(MODEL)
    model.train(
        data=DATA_YAML,
        epochs=150,  # Longer training for 2-class fire/smoke only model
        imgsz=640,
        project=r'd:/Eit cv/yolo_runs',
        name='fire_smoke_only_v3',  # New name for fire/smoke-only training
        device=0,  # Use GPU 0 (CUDA device)
        workers=0,  # Fix Windows multiprocessing issue
        verbose=True,
        patience=50,  # Early stopping if no improvement after 50 epochs
    )
