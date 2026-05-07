from nd2reader import ND2Reader
import cv2
import numpy as np
import os
from glob import glob
from datetime import datetime

INPUT = r"C:\anay\scripts\ND2Processor\input"
OUTPUT = r"C:\anay\scripts\ND2Processor\output"
os.makedirs(OUTPUT, exist_ok=True)

FONT = cv2.FONT_HERSHEY_SIMPLEX

CONFIG = {
    "DAPI": {"p_low": 90, "p_high": 99.9, "gamma": 1.4, "sat": 0.01},
    "FITC": {"p_low": 99, "p_high": 99.9, "gamma": 0.9, "sat": 1.0},
    "TRITC": {"p_low": 99, "p_high": 100, "gamma": 0.9, "sat": 1.0},
    "BRIGHTFIELD": {"clahe_clip": 2.0}
}

def ch_type(name):
    n = name.lower()
    if "dapi" in n or "405" in n: return "DAPI"
    if "fitc" in n or "gfp" in n or "488" in n: return "FITC"
    if "tritc" in n or "rfp" in n or "561" in n: return "TRITC"
    if "bf" in n or "bright" in n: return "BRIGHTFIELD"
    return "GRAY"

def normalize(img, p_low, p_high):
    p1, p2 = np.percentile(img, (p_low, p_high))
    if p2 - p1 < 1e-6:
        return np.zeros_like(img, dtype=np.float32)
    img = (img - p1) / (p2 - p1)
    return np.clip(img, 0, 1)

def dapi(img):
    cfg = CONFIG["DAPI"]
    img = normalize(img.astype(np.float32), cfg["p_low"], cfg["p_high"])
    img = np.power(img, cfg["gamma"])
    out = np.zeros((*img.shape, 3), np.float32)
    out[..., 0] = img
    out[..., 1] = img * 0.05
    return (out * 255).astype(np.uint8)

def fluorescence(img, key):
    cfg = CONFIG[key]
    img = normalize(img.astype(np.float32), cfg["p_low"], cfg["p_high"])
    img = np.power(img, cfg["gamma"])
    sat = cfg["sat"]

    out = np.zeros((*img.shape, 3), np.float32)

    if key == "FITC":
        out[..., 1] = img * sat
        out[..., 0] = img * 0.05
        out[..., 2] = img * 0.05

    if key == "TRITC":
        out[..., 2] = img * sat
        out[..., 1] = img * 0.2

    return (out * 255).astype(np.uint8)

def brightfield(img):
    cfg = CONFIG["BRIGHTFIELD"]
    img = img.astype(np.float32)
    img = (img - img.min()) / (img.max() - img.min() + 1e-6)
    img = (img * 255).astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=cfg["clahe_clip"], tileGridSize=(8,8))
    img = clahe.apply(img)

    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

def scale_bar(img, px_um, size=20):
    h, w = img.shape[:2]
    px = int(size / px_um)
    x, y = w - px - 30, h - 30

    cv2.rectangle(img, (x, y), (x + px, y + 6), (255,255,255), -1)
    cv2.putText(img, f"{size} um", (x, y - 8), FONT, 0.5, (255,255,255), 1, cv2.LINE_AA)
    return img

def label(img, text):
    cv2.putText(img, text, (10,25), FONT, 0.7, (255,255,255), 2, cv2.LINE_AA)
    return img

def timestamp(img, text):
    cv2.putText(img, text, (10, img.shape[0]-10), FONT, 0.5, (255,255,255), 1, cv2.LINE_AA)
    return img

def process(file):
    name = os.path.splitext(os.path.basename(file))[0]
    out_dir = os.path.join(OUTPUT, name)
    os.makedirs(out_dir, exist_ok=True)

    proc_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with ND2Reader(file) as imgset:
        channels = imgset.metadata.get("channels", [])
        px = imgset.metadata.get("pixel_microns", 1.0)

        imgset.iter_axes = 't' if 't' in imgset.sizes else 'v'
        imgset.bundle_axes = 'cyx'

        for t, frame in enumerate(imgset):
            for c in range(frame.shape[0]):
                raw = frame[c]
                name_ch = channels[c] if channels else f"ch{c}"
                typ = ch_type(name_ch)

                if typ == "DAPI":
                    out = dapi(raw)
                elif typ in ["FITC", "TRITC"]:
                    out = fluorescence(raw, typ)
                elif typ == "BRIGHTFIELD":
                    out = brightfield(raw)
                else:
                    out = cv2.cvtColor((normalize(raw,1,99)*255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

                if px:
                    out = scale_bar(out, px)

                out = label(out, name_ch)
                out = timestamp(out, f"Processed: {proc_time}")

                cv2.imwrite(
                    os.path.join(out_dir, f"{name}_t{t:03d}_{name_ch}.jpg"),
                    out,
                    [cv2.IMWRITE_JPEG_QUALITY, 95]
                )

for f in glob(os.path.join(INPUT, "*.nd2")):
    process(f)