"""End-to-end demo (V5): conveyor frames -> YOLO11n OK/NG -> Modbus TCP -> simulated PLC -> reject pusher.

Everything runs in one process on localhost:
  * the simulated PLC (plc_gia_lap.run_server) on 127.0.0.1:<port>, scanning every 10 ms;
  * a vision client that polls the PLC photo sensor; on each rising edge it takes the next product
    image, runs the detector in a worker thread, and writes product id + verdict + strobe over Modbus TCP.

Products are NEW synthetic images (single bottle, seed different from the training set), so the
ground truth of every product is known and the result can be scored:
  correct reject = NG product pushed, false reject = OK product pushed, missed = NG product not pushed.

Usage:
  python chay_demo.py --n 500                 # uses ./work/runs/v3/weights/best.pt (or $VISION_PLC_WORK/...)
  python chay_demo.py --oracle --n 40          # plumbing test without a model (verdict = ground truth)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from pathlib import Path

import cv2
import numpy as np

import plc_gia_lap as P
import sinh_anh as S

CONF = 0.5


def make_products(n: int, seed: int) -> list[tuple[np.ndarray, bool]]:
    """n single-bottle images with their ground truth (True = NG)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        img = np.zeros((S.SIZE, S.SIZE, 3), np.uint8)
        belt_y = int(rng.integers(220, 260))
        S.draw_belt(img, rng, belt_y)
        ng = bool(rng.random() < 0.5)
        S.draw_bottle(img, rng, int(rng.integers(90, 230)), belt_y, ng=ng)
        out.append((S.augment(img, rng), ng))
    return out


class Detector:
    def __init__(self, model_path: str | None, device: str | None):
        self.model = None
        if model_path:
            from ultralytics import YOLO
            self.model = YOLO(model_path)
            self.device = device
            self.model.predict(np.zeros((S.SIZE, S.SIZE, 3), np.uint8), imgsz=S.SIZE, device=device, verbose=False)  # warm-up

    def __call__(self, img: np.ndarray, truth: bool) -> tuple[bool, list]:
        """Returns (is_ng, boxes [(x0,y0,x1,y1,cls,conf)]). No detection at all is treated as NG (fail-safe)."""
        if self.model is None:
            return truth, []
        r = self.model.predict(img, imgsz=S.SIZE, conf=CONF, device=self.device, verbose=False)[0]
        boxes = [(*map(int, b.xyxy[0].tolist()), int(b.cls[0]), float(b.conf[0])) for b in r.boxes]
        if not boxes:
            return True, boxes
        best = max(boxes, key=lambda b: b[5])
        return best[4] == 1, boxes


def panel(frame: np.ndarray, boxes: list, logic: P.PlcLogic, pid: int, verdict: bool | None) -> np.ndarray:
    cam = cv2.resize(frame, (480, 480))
    for x0, y0, x1, y1, c, cf in boxes:
        col = (60, 200, 60) if c == 0 else (40, 40, 230)
        cv2.rectangle(cam, (int(x0 * 1.5), int(y0 * 1.5)), (int(x1 * 1.5), int(y1 * 1.5)), col, 3)
        cv2.putText(cam, f"{S.CLASSES[c]} {cf:.2f}", (int(x0 * 1.5), max(18, int(y0 * 1.5) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    canvas = np.full((540, 960, 3), 24, np.uint8)
    canvas[30:510, 20:500] = cam
    hr, co = logic.hr, logic.co
    lines = [
        ("Vision + PLC demo (synthetic, localhost)", (230, 230, 230)),
        (f"product #{pid}  verdict: {'-' if verdict is None else ('NG' if verdict else 'OK')}", (40, 40, 230) if verdict else (60, 200, 60)),
        (f"OK count : {hr[P.HR_OK]}", (60, 200, 60)),
        (f"NG count : {hr[P.HR_NG]}", (40, 40, 230)),
        (f"pusher   : {'EXTENDED' if co[P.CO_PUSHER] else 'retracted'}", (40, 180, 255) if co[P.CO_PUSHER] else (180, 180, 180)),
        (f"photo    : {co[P.CO_PHOTO]}   encoder: {hr[P.HR_ENC]}", (200, 200, 200)),
        (f"shift reg: {hr[P.HR_SHIFT]:05b} (bit0 = camera side)", (200, 200, 200)),
        (f"PLC heartbeat: {hr[P.HR_PLC_HB]}", (150, 150, 150)),
    ]
    for i, (t, c) in enumerate(lines):
        cv2.putText(canvas, t, (520, 70 + i * 52), cv2.FONT_HERSHEY_SIMPLEX, 0.62 if i else 0.58, c, 2)
    return canvas


async def main(a) -> dict:
    from pymodbus.client import AsyncModbusTcpClient

    products = make_products(a.n, a.seed)
    det = Detector(None if a.oracle else a.model, a.device)
    logic = P.PlcLogic()
    srv = asyncio.create_task(P.run_server("127.0.0.1", a.port, logic))
    await asyncio.sleep(0.6)
    cli = AsyncModbusTcpClient("127.0.0.1", port=a.port)
    await cli.connect()
    await cli.write_coil(P.CO_RESET, True)
    await asyncio.sleep(0.05)
    await cli.write_coil(P.CO_RUN, True)

    vw = None
    if a.video:
        Path(a.video).parent.mkdir(parents=True, exist_ok=True)
        vw = cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*"mp4v"), 20, (960, 540))
    t_start = time.perf_counter()
    lat, verdicts, prev, k, last = [], [], 0, 0, (products[0][0], [], 0, None)
    next_frame = t_start
    while k < a.n:
        co = (await cli.read_coils(0, count=P.N_CO)).bits
        photo = int(co[P.CO_PHOTO])
        if photo and not prev:
            img, truth = products[k]
            k += 1
            t0 = time.perf_counter()
            is_ng, boxes = await asyncio.to_thread(det, img, truth)
            await cli.write_registers(P.HR_PID, [k & 0xFFFF, P.RESULT_NG if is_ng else P.RESULT_OK])
            await cli.write_coil(P.CO_REJECT_NG, is_ng)
            await cli.write_coil(P.CO_VALID, True)
            lat.append((time.perf_counter() - t0) * 1000)
            verdicts.append(is_ng)
            last = (img, boxes, k, is_ng)
        prev = photo
        if vw is not None and time.perf_counter() >= next_frame and time.perf_counter() - t_start < a.video_s:
            vw.write(panel(last[0], last[1], logic, last[2], last[3]))
            next_frame += 0.05
        await asyncio.sleep(0.005)
    # let the last products reach the pusher
    while logic.queue:
        await asyncio.sleep(0.05)
    await asyncio.sleep(0.2)
    if vw is not None:
        vw.release()
    cli.close()
    srv.cancel()

    truth = [ng for _, ng in products]
    pushed = {pid for pid, _ in logic.fire_log}
    correct = sum(1 for i, t in enumerate(truth) if t and (i + 1) in pushed)
    false_rej = sum(1 for i, t in enumerate(truth) if not t and (i + 1) in pushed)
    missed = sum(1 for i, t in enumerate(truth) if t and (i + 1) not in pushed)
    model_ok = sum(1 for v, t in zip(verdicts, truth) if v == t)
    lat_sorted = sorted(lat)
    res = {
        "mode": "oracle" if a.oracle else "yolo", "model": None if a.oracle else a.model, "device": a.device,
        "products": a.n, "seed": a.seed, "ng_truth": sum(truth),
        "model_accuracy": round(model_ok / a.n, 4),
        "correct_reject": correct, "false_reject": false_rej, "missed_ng": missed,
        "plc_ok": logic.hr[P.HR_OK], "plc_ng": logic.hr[P.HR_NG], "pusher_fires": logic.hr[P.HR_FIRE],
        "latency_ms_image_to_register": {
            "p50": round(statistics.median(lat), 2),
            "p95": round(lat_sorted[int(0.95 * (len(lat) - 1))], 2),
            "max": round(max(lat), 2)},
        "run_s": round(time.perf_counter() - t_start, 1),
    }
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(Path(os.environ.get("VISION_PLC_WORK", Path(__file__).resolve().parent / "work")) / "runs/v3/weights/best.pt"))
    ap.add_argument("--device", default=None, help="e.g. 0 for GPU, cpu")
    ap.add_argument("--oracle", action="store_true", help="skip the model, use ground truth (plumbing test)")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=3030)
    ap.add_argument("--port", type=int, default=5020)
    ap.add_argument("--video", default="")
    ap.add_argument("--video-s", type=float, default=25.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    r = asyncio.run(main(a))
    print(json.dumps(r, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1), encoding="utf-8")
