"""Baseline: SSDLite320 MobileNetV3, same splits and same India -> local schedule."""
from functools import partial
import random, torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.io import read_image, ImageReadMode
from torchvision.models.detection import ssdlite320_mobilenet_v3_large, _utils
from torchvision.models.detection.ssdlite import SSDLiteClassificationHead
from torchvision.transforms import ColorJitter
from torchmetrics.detection import MeanAveragePrecision
from common import ROOT, DATA, read_boxes, images

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class Boxes(Dataset):
    def __init__(self, split, augment=False):
        self.files, self.augment = images(DATA / split / "images"), augment
    def __len__(self):
        return len(self.files)
    def __getitem__(self, i):
        img = read_image(str(self.files[i]), ImageReadMode.RGB).float() / 255
        _, h, w = img.shape
        rows = read_boxes(self.files[i], w, h)
        boxes = torch.tensor([r[1:] for r in rows], dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor([r[0] + 1 for r in rows], dtype=torch.int64)  # 0 = background
        if self.augment:
            img = ColorJitter(0.5, 0.3, 0.3)(img)
            if random.random() < 0.5:
                img = img.flip(-1)
                boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
        return img, {"boxes": boxes, "labels": labels}

def build():
    m = ssdlite320_mobilenet_v3_large(weights="DEFAULT")
    channels = _utils.retrieve_out_channels(m.backbone, (320, 320))
    m.head.classification_head = SSDLiteClassificationHead(
        channels, m.anchor_generator.num_anchors_per_location(), 5,
        partial(nn.BatchNorm2d, eps=0.001, momentum=0.03))
    return m

def loader(split, train=False):
    return DataLoader(Boxes(split, train), batch_size=16, shuffle=train, num_workers=2,
                      drop_last=train and len(images(DATA / split / "images")) > 16,
                      collate_fn=lambda b: tuple(zip(*b)))

def fit(m, name, epochs, lr, freeze=False):
    for p in m.backbone.parameters():
        p.requires_grad = not freeze
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, path = -1.0, ROOT / "runs" / f"{name}.pt"
    for epoch in range(epochs):
        m.train()
        if freeze:
            m.backbone.eval()
        for imgs, targets in loader(f"{name}_train", True):
            loss = sum(m([i.to(DEVICE) for i in imgs],
                         [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]).values())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 10)
            opt.step()
        sched.step()
        m.eval()
        metric = MeanAveragePrecision()
        with torch.no_grad():
            for imgs, targets in loader(f"{name}_val"):
                preds = m([i.to(DEVICE) for i in imgs])
                metric.update([{k: v.cpu() for k, v in p.items()} for p in preds], list(targets))
        score = metric.compute()["map_50"].item()
        print(name, epoch + 1, "val mAP50", round(score, 4))
        if score > best:
            best = score
            torch.save(m.state_dict(), path)
    m.load_state_dict(torch.load(path))

if __name__ == "__main__":
    torch.manual_seed(42)
    (ROOT / "runs").mkdir(exist_ok=True)
    model = build().to(DEVICE)
    fit(model, "india", 60, 1e-3)
    torch.save(model.state_dict(), ROOT / "runs/ssd_india.pt")
    fit(model, "local", 10, 5e-4, freeze=True)
    fit(model, "local", 40, 1e-4)
    torch.save(model.state_dict(), ROOT / "runs/ssd_local.pt")
