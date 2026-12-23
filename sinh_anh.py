"""Synthetic dataset generator for the vision-plc demo (V2).

Draws side-view bottles on a conveyor belt and writes YOLO-format labels taken
directly from the drawing coordinates (no manual labelling).

Classes
  0 ok : cap properly seated on the neck
  1 ng : cap missing, or cap tilted / lifted

Usage (heavy output goes to ./work/ or $VISION_PLC_WORK, both outside git):
  python sinh_anh.py --train 800 --val 200 --seed 2026
  python sinh_anh.py --grid ket_qua/mau_anh.jpg   # 4x4 labelled sample grid from the generated train split
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np

WORK = Path(os.environ.get("VISION_PLC_WORK", Path(__file__).resolve().parent / "work"))  # heavy outputs (datasets, runs); gitignored

SIZE = 320
CLASSES = ["ok", "ng"]
BODY_COLORS = [(40, 80, 140), (40, 120, 60), (150, 110, 60), (170, 170, 170), (60, 60, 160)]  # BGR
CAP_COLORS = [(30, 30, 200), (200, 200, 30), (30, 160, 30), (220, 220, 220), (20, 20, 20)]


def draw_belt(img: np.ndarray, rng: np.random.Generator, belt_y: int) -> None:
    base = int(rng.integers(40, 80))
    img[:] = (base + 30, base + 25, base + 20)                      # back wall
    img[belt_y:, :] = (base, base, base)                            # belt
    phase = int(rng.integers(0, 24))
    for x in range(-phase, SIZE, 24):                                # belt slats
        cv2.line(img, (x, belt_y + 4), (x + 10, SIZE), (base - 15,) * 3, 2)
    cv2.line(img, (0, belt_y), (SIZE, belt_y), (base + 60,) * 3, 2)


def draw_bottle(img: np.ndarray, rng: np.random.Generator, cx: int, belt_y: int, ng: bool) -> tuple[list[float], str]:
    """Draw one bottle standing on the belt. Returns (yolo box [cls, xc, yc, w, h], defect type)."""
    h_body = int(rng.integers(95, 130))
    w_body = int(rng.integers(44, 60))
    h_neck = int(rng.integers(22, 32))
    w_neck = int(w_body * rng.uniform(0.35, 0.45))
    h_cap = int(rng.integers(12, 18))
    w_cap = w_neck + int(rng.integers(6, 10))
    body = BODY_COLORS[int(rng.integers(len(BODY_COLORS)))]
    cap = CAP_COLORS[int(rng.integers(len(CAP_COLORS)))]

    bottom = belt_y + 2
    top_body = bottom - h_body
    x0, x1 = cx - w_body // 2, cx + w_body // 2
    cv2.rectangle(img, (x0, top_body + 12), (x1, bottom), body, -1)
    cv2.ellipse(img, (cx, top_body + 12), (w_body // 2, 14), 0, 180, 360, body, -1)      # shoulder
    nx0, nx1 = cx - w_neck // 2, cx + w_neck // 2
    top_neck = top_body - h_neck + 4
    cv2.rectangle(img, (nx0, top_neck), (nx1, top_body + 6), body, -1)
    hl = tuple(min(255, c + 50) for c in body)
    cv2.line(img, (x0 + 6, top_body + 16), (x0 + 6, bottom - 6), hl, 2)                  # glass highlight
    cv2.rectangle(img, (x0 + 4, top_body + 40), (x1 - 4, top_body + 70), (230, 230, 230), -1)  # label

    defect = "none"
    top = top_neck
    if not ng:
        cv2.rectangle(img, (cx - w_cap // 2, top_neck - h_cap), (cx + w_cap // 2, top_neck + 3), cap, -1)
        top = top_neck - h_cap
    else:
        defect = "missing" if rng.random() < 0.5 else "tilted"
        if defect == "tilted":
            ang = float(rng.uniform(18, 35)) * (1 if rng.random() < 0.5 else -1)
            lift = int(rng.integers(5, 10))
            ccx, ccy = cx + int(math.copysign(w_neck * 0.45, ang)), top_neck - h_cap // 2 - lift
            pts = cv2.boxPoints(((ccx, ccy), (w_cap, h_cap), ang)).astype(np.int32)
            cv2.fillPoly(img, [pts], cap)
            top = int(min(top_neck, pts[:, 1].min()))
            x0 = int(min(x0, pts[:, 0].min()))
            x1 = int(max(x1, pts[:, 0].max()))
    cls = 1 if ng else 0
    bx0, bx1 = max(0, x0), min(SIZE - 1, x1)
    by0, by1 = max(0, top), min(SIZE - 1, bottom)
    return [cls, (bx0 + bx1) / 2 / SIZE, (by0 + by1) / 2 / SIZE, (bx1 - bx0) / SIZE, (by1 - by0) / SIZE], defect


def augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    f = img.astype(np.float32)
    gain = rng.uniform(0.7, 1.3)                                     # global lighting
    grad = np.linspace(rng.uniform(0.8, 1.0), rng.uniform(1.0, 1.2), SIZE, dtype=np.float32)[None, :, None]
    f = f * gain * grad
    f += rng.normal(0, rng.uniform(2, 9), f.shape)                   # sensor noise
    f = np.clip(f, 0, 255).astype(np.uint8)
    k = int(rng.integers(1, 8))                                      # horizontal motion blur (conveyor moves)
    if k > 1:
        ker = np.zeros((k, k), np.float32)
        ker[k // 2, :] = 1.0 / k
        f = cv2.filter2D(f, -1, ker)
    return f


def make_image(rng: np.random.Generator) -> tuple[np.ndarray, list[list[float]], list[str]]:
    img = np.zeros((SIZE, SIZE, 3), np.uint8)
    belt_y = int(rng.integers(220, 260))
    draw_belt(img, rng, belt_y)
    n = 1 if rng.random() < 0.7 else 2
    xs = [int(rng.integers(60, 260))] if n == 1 else [int(rng.integers(50, 120)), int(rng.integers(200, 270))]
    labels, defects = [], []
    for cx in xs:
        box, d = draw_bottle(img, rng, cx, belt_y, ng=bool(rng.random() < 0.5))
        labels.append(box)
        defects.append(d)
    return augment(img, rng), labels, defects


def generate(out: Path, n_train: int, n_val: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    stats = {"seed": seed, "size": SIZE, "classes": CLASSES}
    for split, n in (("train", n_train), ("val", n_val)):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        cnt = {"images": n, "ok": 0, "ng": 0, "ng_missing": 0, "ng_tilted": 0}
        for i in range(n):
            img, labels, defects = make_image(rng)
            name = f"{split}_{i:04d}"
            cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            with open(out / "labels" / split / f"{name}.txt", "w") as fh:
                for (c, xc, yc, w, h), d in zip(labels, defects):
                    fh.write(f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
                    cnt[CLASSES[c]] += 1
                    if d != "none":
                        cnt[f"ng_{d}"] += 1
        stats[split] = cnt
    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: ok\n  1: ng\n", encoding="utf-8")
    (out / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    return stats


def grid(src: Path, dst: Path, n: int = 16) -> None:
    tiles = []
    for i in range(n):
        img = cv2.imread(str(src / "images" / "train" / f"train_{i:04d}.jpg"))
        for line in (src / "labels" / "train" / f"train_{i:04d}.txt").read_text().splitlines():
            c, xc, yc, w, h = map(float, line.split())
            x0, y0 = int((xc - w / 2) * SIZE), int((yc - h / 2) * SIZE)
            x1, y1 = int((xc + w / 2) * SIZE), int((yc + h / 2) * SIZE)
            col = (60, 200, 60) if int(c) == 0 else (40, 40, 230)
            cv2.rectangle(img, (x0, y0), (x1, y1), col, 2)
            cv2.putText(img, CLASSES[int(c)], (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        tiles.append(img)
    rows = [np.hstack(tiles[r * 4:(r + 1) * 4]) for r in range(4)]
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(WORK / "datasets/bottles"))
    ap.add_argument("--train", type=int, default=800)
    ap.add_argument("--val", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--grid", default="")
    a = ap.parse_args()
    if a.grid:
        grid(Path(a.out), Path(a.grid))
    else:
        print(json.dumps(generate(Path(a.out), a.train, a.val, a.seed), indent=1))
