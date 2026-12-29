import io, json, os
from pathlib import Path
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError
from ultralytics import YOLO
from agent import assess, db

ROOT = Path(__file__).resolve().parents[1]
model = YOLO(os.getenv("WEIGHTS", str(ROOT / "runs/yolo_local/weights/best.pt")))
app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:3000"],
                   allow_methods=["*"], allow_headers=["*"])

@app.post("/analyze")
def analyze(photo: UploadFile = File(...), lat: float = Form(..., ge=-90, le=90),
            lon: float = Form(..., ge=-180, le=180)):
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(photo.file.read()))).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "Upload a JPG or PNG photo")

    def detect():
        r = model.predict(img, conf=0.15, imgsz=640, verbose=False)[0]
        return [{"type": r.names[int(b.cls)], "confidence": round(float(b.conf), 2),
                 "box": [round(v, 4) for v in b.xyxyn[0].tolist()],
                 "area": float(b.xywhn[0][2] * b.xywhn[0][3])} for b in r.boxes]

    result = assess(detect, lat, lon)  # the photo itself is never saved
    if result["status"] == "draft":
        with db() as c:
            result["id"] = c.execute("INSERT INTO reports(lat,lon,data) VALUES(?,?,?)",
                                     (lat, lon, json.dumps(result))).lastrowid
    return result

@app.post("/reports/{rid}/approve")
def approve(rid: int):
    with db() as c:
        if not c.execute("UPDATE reports SET approved=1 WHERE id=?", (rid,)).rowcount:
            raise HTTPException(404, "Report not found")
    return {"ok": True}

@app.get("/reports")
def reports():
    rows = db().execute("SELECT * FROM reports WHERE approved=1").fetchall()
    out = [{**json.loads(r["data"]), "id": r["id"], "lat": r["lat"], "lon": r["lon"]} for r in rows]
    return sorted(out, key=lambda r: -r["priority"])
