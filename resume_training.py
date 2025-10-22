from ultralytics import YOLO

# Resume training from the last checkpoint
model = YOLO(r"d:/Eit cv/yolo_runs/fire_smoke_only_v3/weights/last.pt")

# Continue training (it will automatically resume from the last epoch)
model.train(
    resume=True,  # Resume from last checkpoint
    device=0,      # Use GPU
    workers=0      # Windows fix
)
