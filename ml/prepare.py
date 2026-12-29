"""Input:
 data/raw/India/train/{images, annotations/xmls}
 data/local/images, data/local/labels (YOLO format), files named STREET__number.jpg
"""
import random, shutil, xml.etree.ElementTree as ET
import cv2, numpy as np, yaml
from common import DATA, CLASSES, images

CODES = {"D00": 0, "D10": 1, "D20": 2, "D40": 3}
random.seed(42)

def save(img, lines, split, name):
    for kind in ("images", "labels"):
        (DATA / split / kind).mkdir(parents=True, exist_ok=True)
    shutil.copy(img, DATA / split / "images" / name)
    (DATA / split / "labels" / name).with_suffix(".txt").write_text("\n".join(lines))

def voc_to_yolo(xml):
    r = ET.parse(xml).getroot()
    im = cv2.imread(str(xml.parents[2] / "images" / (xml.stem + ".jpg")))
    h, w = im.shape[:2]
    lines = []
    for o in r.findall("object"):
        c = CODES.get(o.findtext("name"))
        if c is None:
            continue
        b = o.find("bndbox")
        x1, y1, x2, y2 = [float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        if x2 > x1 and y2 > y1:
            lines.append(f"{c} {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}")
    return lines

def add_shadow(path):
    im = cv2.imread(str(path))
    h, w = im.shape[:2]
    pts = np.array([[random.randint(0, w), 0], [random.randint(0, w), 0],
                    [random.randint(0, w), h], [random.randint(0, w), h]])
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(pts), 1)
    im[mask == 1] = (im[mask == 1] * random.uniform(0.45, 0.7)).astype(np.uint8)
    cv2.imwrite(str(path), im)

def prepare_india():
    xmls = sorted((DATA / "raw/India/train/annotations/xmls").glob("*.xml"))
    assert xmls, "India XML files not found"
    random.shuffle(xmls)
    n = len(xmls)
    for i, x in enumerate(xmls):
        split = "india_train" if i < 0.8*n else "india_val" if i < 0.9*n else "india_test"
        img = x.parents[2] / "images" / (x.stem + ".jpg")
        lines = voc_to_yolo(x)
        save(img, lines, split, img.name)
        if split == "india_train" and random.random() < 0.2:
            save(img, lines, split, "shadow_" + img.name)
            add_shadow(DATA / split / "images" / ("shadow_" + img.name))

def prepare_local():
    files = images(DATA / "local/images")
    streets = sorted({f.name.split("__")[0] for f in files})
    assert len(streets) >= 5, "Need photos from at least 5 streets (STREET__001.jpg)"
    random.shuffle(streets)
    k = max(1, round(0.2*len(streets)))
    v = max(1, round(0.15*len(streets)))
    for f in files:
        s = f.name.split("__")[0]
        split = "local_test" if s in streets[:k] else "local_val" if s in streets[k:k+v] else "local_train"
        label = DATA / "local/labels" / (f.stem + ".txt")
        assert label.exists(), f"Missing label {label} (empty file if no damage)"
        save(f, label.read_text().split("\n"), split, f.name)

if __name__ == "__main__":
    for d in DATA.glob("*_*"):
        shutil.rmtree(d)
    prepare_india()
    prepare_local()
    for name in ("india", "local"):
        cfg = {"path": str(DATA), "names": dict(enumerate(CLASSES)),
               **{s: f"{name}_{s}/images" for s in ("train", "val", "test")}}
        (DATA / f"{name}.yaml").write_text(yaml.safe_dump(cfg))
    print({d.name: len(images(d / "images")) for d in DATA.glob("*_*")})
