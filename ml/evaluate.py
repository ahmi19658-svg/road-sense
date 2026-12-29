"""Same metric code for every model, on the unseen local streets."""
import csv, time, torch
from torchvision.io import read_image, ImageReadMode
from torchvision.ops import box_iou
from torchmetrics.detection import MeanAveragePrecision
from ultralytics import YOLO
from common import ROOT, DATA, CLASSES, read_boxes, images
from train_ssd import build, DEVICE

def yolo(path):
    m = YOLO(path)
    def predict(f):
        r = m.predict(str(f), conf=0.001, imgsz=640, verbose=False, device=DEVICE)[0].boxes
        return {"boxes": r.xyxy.cpu(), "scores": r.conf.cpu(), "labels": r.cls.long().cpu()}
    return predict

def ssd(path):
    m = build()
    m.load_state_dict(torch.load(path, map_location="cpu"))
    m.score_thresh = 0.001
    m.to(DEVICE).eval()
    def predict(f):
        img = read_image(str(f), ImageReadMode.RGB).float().to(DEVICE) / 255
        with torch.no_grad():
            p = m([img])[0]
        return {"boxes": p["boxes"].cpu(), "scores": p["scores"].cpu(), "labels": p["labels"].cpu() - 1}
    return predict

def evaluate(name, predict):
    metric, counts, seconds = MeanAveragePrecision(), [[0, 0, 0] for _ in CLASSES], []
    files = images(DATA / "local_test/images")
    predict(files[0])  # warm-up
    for f in files:
        _, h, w = read_image(str(f)).shape
        rows = read_boxes(f, w, h)
        gt = {"boxes": torch.tensor([r[1:] for r in rows], dtype=torch.float32).reshape(-1, 4),
              "labels": torch.tensor([r[0] for r in rows], dtype=torch.long)}
        start = time.perf_counter()
        p = predict(f)
        seconds.append(time.perf_counter() - start)
        metric.update([p], [gt])
        for c in range(len(CLASSES)):  # TP, FP, FN at confidence 0.25, IoU 0.5
            keep = (p["labels"] == c) & (p["scores"] >= 0.25)
            pb = p["boxes"][keep][p["scores"][keep].argsort(descending=True)]
            gb = gt["boxes"][gt["labels"] == c]
            used = set()
            for box in pb:
                ious = box_iou(box[None], gb)[0].tolist()
                best = max(((v, j) for j, v in enumerate(ious) if j not in used), default=(0, None))
                if best[0] >= 0.5:
                    used.add(best[1])
            counts[c][0] += len(used)
            counts[c][1] += len(pb) - len(used)
            counts[c][2] += len(gb) - len(used)
    res = metric.compute()
    row = {"model": name, "mAP50": res["map_50"].item(), "mAP50_95": res["map"].item(),
           "ms_per_image": 1000 * sum(seconds) / len(seconds)}
    for c, (tp, fp, fn) in zip(CLASSES, counts):
        P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        row.update({f"{c}_P": P, f"{c}_R": R, f"{c}_F1": 2*P*R / max(P + R, 1e-9)})
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}

if __name__ == "__main__":
    runs = ROOT / "runs"
    models = {"yolo_india_only": yolo(runs / "yolo_india/weights/best.pt"),
              "yolo_finetuned": yolo(runs / "yolo_local/weights/best.pt"),
              "ssd_india_only": ssd(runs / "ssd_india.pt"),
              "ssd_finetuned": ssd(runs / "ssd_local.pt")}
    rows = [evaluate(n, p) for n, p in models.items()]
    with open(runs / "results.csv", "w", newline="") as f:
        out = csv.DictWriter(f, rows[0].keys())
        out.writeheader()
        out.writerows(rows)
    for r in rows:
        print(r)
