"""V3: train YOLO11n on the synthetic bottle dataset (sinh_anh.py) and record metrics + inference time.

  python train.py --epochs 60 --device 0
Outputs (heavy, gitignored): ./work/runs/v3/ or $VISION_PLC_WORK/runs/v3/ (weights/best.pt, plots)
Light copies for the repo: ket_qua/v3_metrics.json, ket_qua/v3_confusion_matrix.png
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import time
from pathlib import Path

import numpy as np

HEAVY = Path(os.environ.get("VISION_PLC_WORK", Path(__file__).resolve().parent / "work"))  # heavy outputs (dataset, runs); override with --heavy (e.g. /content on Colab)
OUT = Path(__file__).resolve().parent / "ket_qua"


def time_inference(weights: Path, device: str, heavy: Path, n: int = 100) -> float:
    from ultralytics import YOLO
    import cv2
    m = YOLO(str(weights))
    img = cv2.imread(str(heavy / "datasets/bottles/images/val/val_0000.jpg"))
    for _ in range(10):                                    # warm-up
        m.predict(img, imgsz=320, device=device, verbose=False)
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        m.predict(img, imgsz=320, device=device, verbose=False)
        ts.append((time.perf_counter() - t0) * 1000)
    return round(statistics.median(ts), 2)


def main(a) -> None:
    from ultralytics import YOLO
    HEAVY = Path(a.heavy)
    DATA = HEAVY / "datasets/bottles/data.yaml"
    t0 = time.time()
    model = YOLO(a.model)
    model.train(data=str(DATA), imgsz=320, epochs=a.epochs, batch=32, device=a.device, seed=a.seed, deterministic=True,
                workers=2, project=str(HEAVY / "runs"), name="v3", exist_ok=True, plots=True, verbose=False)
    train_min = round((time.time() - t0) / 60, 1)
    best = HEAVY / "runs/v3/weights/best.pt"
    val = YOLO(str(best)).val(data=str(DATA), imgsz=320, device=a.device, plots=True, verbose=False,
                              project=str(HEAVY / "runs"), name="v3_val", exist_ok=True)
    per = {}
    for i, name in val.names.items():
        p, r, ap50, ap = val.box.class_result(i)
        per[name] = {"precision": round(float(p), 4), "recall": round(float(r), 4), "mAP50": round(float(ap50), 4), "mAP50_95": round(float(ap), 4)}
    res = {
        "model": a.model, "epochs": a.epochs, "imgsz": 320, "seed": a.seed, "device": a.device, "train_minutes": train_min,
        "val_images": len(list((HEAVY / "datasets/bottles/images/val").glob("*.jpg"))), "mAP50": round(float(val.box.map50), 4), "mAP50_95": round(float(val.box.map), 4),
        "precision": round(float(val.box.mp), 4), "recall": round(float(val.box.mr), 4), "per_class": per,
        "inference_ms_median_100": {"gpu": time_inference(best, a.device, HEAVY), "cpu": time_inference(best, "cpu", HEAVY)},
    }
    OUT = Path(a.ket_qua)
    OUT.mkdir(exist_ok=True)
    (OUT / "v3_metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    cm = HEAVY / "runs/v3_val/confusion_matrix.png"
    if cm.exists():
        shutil.copy(cm, OUT / "v3_confusion_matrix.png")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--device", default="0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--heavy", default=str(HEAVY))
    ap.add_argument("--ket-qua", dest="ket_qua", default=str(OUT))
    main(ap.parse_args())
