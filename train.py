from ultralytics import YOLO

model = YOLO('yolov8n.pt')

results = model.train(
    data='dataset/data.yaml',
    epochs=50,
    imgsz=640,
    batch=16,
    lr0=0.01,
    project='runs/detect',
    name='train',
    exist_ok=True,
)

print('Training completed. Results saved in:', results.path)
