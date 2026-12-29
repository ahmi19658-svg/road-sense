from ultralytics import YOLO
from common import ROOT, DATA

AUG = dict(hsv_v=0.5, hsv_s=0.7, perspective=0.0005, degrees=3, flipud=0.0, fliplr=0.5)

def train(weights, data, name, **kw):
    model = YOLO(weights)
    model.train(data=str(DATA / data), imgsz=640, batch=16, project=str(ROOT / "runs"),
                name=name, exist_ok=True, seed=42, optimizer="AdamW", **AUG, **kw)
    return str(ROOT / "runs" / name / "weights/best.pt")

if __name__ == "__main__":
    # The 80-class COCO head is replaced automatically by a 4-class head.
    india = train("yolo11s.pt", "india.yaml", "yolo_india", epochs=80, patience=15, lr0=0.001)
    # Layers 0-10 are the backbone: freeze first, then unfreeze at a lower rate.
    frozen = train(india, "local.yaml", "yolo_local_frozen", epochs=10, freeze=11, lr0=0.0005)
    train(frozen, "local.yaml", "yolo_local", epochs=40, patience=12, lr0=0.0001)
