"""End-to-end demo (V5): conveyor frames -> YOLO11n OK/NG -> Modbus TCP -> simulated PLC -> reject pusher.

Everything runs in one process on localhost:
  * the simulated PLC (plc_gia_lap.run_server) on 127.0.0.1:<port>, scanning every 10 ms;
  * a vision client that polls the PLC photo sensor; when it is on and the PLC shows a new product id,
    the client runs the detector on that product's image in a worker thread, and writes
    product id + verdict + strobe over Modbus TCP.

Products are NEW synthetic images (single bottle, seed different from the training set), so the
ground truth of every product is known and the result can be scored:
  correct reject = NG product pushed, false reject = OK product pushed, missed = NG product not pushed.
A push is credited to the bottle that is in front of the pusher at that encoder value, not to the
product id the PLC had in mind; more than half a pitch away from every bottle, it hits the empty belt
and is credited to none. The position error is
  encoder at the push - encoder at the photo sensor - CAM_TO_PUSH   (pulses; + = too late).

Usage:
  python chay_demo.py --n 500                 # uses ./work/runs/v3/weights/best.pt (or $VISION_PLC_WORK/...)
  python chay_demo.py --oracle --n 40          # plumbing test without a model (verdict = ground truth)
  python chay_demo.py --oracle --n 40 --delay-ms 140   # same, every verdict 140 ms later: pushes must not move
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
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


def score_pushes(sensor_log: list[tuple[int, int]], fire_log: list[tuple[int, int]]) -> dict:
    """Positions of all pushes. Both logs hold (product id, 16-bit encoder value); differences are signed 16-bit,
    so a run must stay shorter than one encoder turn (MAX_PRODUCTS)."""
    def diff(a: int, b: int) -> int:
        return (a - b + 0x8000) % 0x10000 - 0x8000

    seen = dict(sensor_log)
    errors = [diff(enc, seen[pid]) - P.CAM_TO_PUSH for pid, enc in fire_log]
    at_pusher = []
    for _, enc in fire_log:
        distance, pid = min((abs(diff(enc, seen_enc) - P.CAM_TO_PUSH), p) for p, seen_enc in sensor_log)
        at_pusher.append(pid if distance <= P.PITCH / 2 else None)
    return {
        "at_pusher": at_pusher,                          # the bottle in front of the pusher at each push; None = empty belt
        "wrong_bottle": sum(1 for (pid, _), real in zip(fire_log, at_pusher) if pid != real),
        "error_max_abs": max(map(abs, errors)) if errors else None,
        "error_median": statistics.median(errors) if errors else None,
    }


ACK_TIMEOUT_S = 0.2  # the simulated PLC scans every 10 ms
MAX_PRODUCTS = 1300  # 65536 encoder pulses / 50 per product: beyond this two bottles share an encoder value


def port_in_use(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


async def main(a) -> dict:
    from pymodbus.client import AsyncModbusTcpClient

    if port_in_use(a.port):     # otherwise the demo would talk to that program and wait forever
        raise SystemExit(f"Port {a.port} is already used by another program. Close it, or add: --port {a.port + 1}")
    products = make_products(a.n, a.seed)
    det = Detector(None if a.oracle else a.model, a.device)
    logic = P.PlcLogic(max_products=a.n)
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
    lat, k, last = [], 0, (products[0][0], [], 0, None)
    verdicts: dict[int, bool] = {}
    ack_missing: list[int] = []
    next_frame = t_start
    while k < a.n and logic.hr[P.HR_TOTAL] < a.n:        # second condition: the last product was missed
        co = (await cli.read_coils(0, count=P.N_CO)).bits
        photo = int(co[P.CO_PHOTO])
        pid = (await cli.read_holding_registers(P.HR_CAM_PID, count=1)).registers[0] if photo else k
        if pid != k:                                         # a new product (not only an edge: a slow result can hide it)
            k = pid
            img, truth = products[k - 1]
            t0 = time.perf_counter()
            is_ng, boxes = await asyncio.to_thread(det, img, truth)
            if a.delay_ms:
                await asyncio.to_thread(time.sleep, a.delay_ms / 1000)     # asyncio.sleep can end ~15 ms early on Windows
            await cli.write_registers(P.HR_PID, [k, P.RESULT_NG if is_ng else P.RESULT_OK])
            await cli.write_coil(P.CO_REJECT_NG, is_ng)
            await cli.write_coil(P.CO_VALID, True)
            lat.append((time.perf_counter() - t0) * 1000)
            # handshake: wait until the PLC echoes the product id (HR_ACK); not part of the latency above
            t_ack = time.perf_counter()
            while (await cli.read_holding_registers(P.HR_ACK, count=1)).registers[0] != k:
                if time.perf_counter() - t_ack > ACK_TIMEOUT_S:
                    ack_missing.append(k)
                    break
                await asyncio.sleep(0.002)
            verdicts[k] = is_ng
            last = (img, boxes, k, is_ng)
        if vw is not None and time.perf_counter() >= next_frame and time.perf_counter() - t_start < a.video_s:
            vw.write(panel(last[0], last[1], logic, last[2], last[3]))
            next_frame += 0.05
        await asyncio.sleep(0.005)
    # let the last products reach the pusher (the simulated infeed stops after n products)
    while logic.hr[P.HR_TOTAL] < a.n:
        await asyncio.sleep(0.05)
    await asyncio.sleep(0.2)
    if vw is not None:
        vw.release()
    cli.close()
    srv.cancel()

    truth = [ng for _, ng in products]
    pos = score_pushes(logic.sensor_log, logic.fire_log)
    pushed = set(pos["at_pusher"])
    correct = sum(1 for i, t in enumerate(truth) if t and (i + 1) in pushed)
    false_rej = sum(1 for i, t in enumerate(truth) if not t and (i + 1) in pushed)
    missed = sum(1 for i, t in enumerate(truth) if t and (i + 1) not in pushed)
    model_ok = sum(1 for i, t in enumerate(truth) if verdicts.get(i + 1) == t)
    lat_sorted = sorted(lat)
    res = {
        "mode": "oracle" if a.oracle else "yolo", "model": None if a.oracle else a.model, "device": a.device,
        "products": a.n, "seed": a.seed, "ng_truth": sum(truth),
        "model_accuracy": round(model_ok / a.n, 4),
        "correct_reject": correct, "false_reject": false_rej, "missed_ng": missed,
        "plc_ok": logic.hr[P.HR_OK], "plc_ng": logic.hr[P.HR_NG], "pusher_fires": logic.hr[P.HR_FIRE],
        "push_position_error_pulses": {"max_abs": pos["error_max_abs"], "median": pos["error_median"]},
        "wrong_bottle_pushes": pos["wrong_bottle"],
        "no_result": logic.hr[P.HR_NO_RESULT], "late_results": logic.hr[P.HR_LATE], "ignored_results": logic.hr[P.HR_IGNORED],
        "added_delay_ms": a.delay_ms,
        "latency_ms_image_to_register": {
            "p50": round(statistics.median(lat), 2),
            "p95": round(lat_sorted[int(0.95 * (len(lat) - 1))], 2),
            "max": round(max(lat), 2)},
        "ack_missing": len(ack_missing),
        "run_s": round(time.perf_counter() - t_start, 1),
    }
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(Path(os.environ.get("VISION_PLC_WORK", Path(__file__).resolve().parent / "work")) / "runs/v3/weights/best.pt"))
    ap.add_argument("--device", default=None, help="e.g. 0 for GPU, cpu")
    ap.add_argument("--oracle", action="store_true", help="skip the model, use ground truth (plumbing test)")
    ap.add_argument("--delay-ms", type=float, default=0.0, help="extra delay before every verdict is written; the client handles one bottle at a time "
                         "(one every 500 ms), so above ~450 it starts to miss bottles")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=3030)
    ap.add_argument("--port", type=int, default=5020)
    ap.add_argument("--video", default="")
    ap.add_argument("--video-s", type=float, default=25.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if not 1 <= a.n <= MAX_PRODUCTS:
        ap.error(f"--n must be 1..{MAX_PRODUCTS}")
    r = asyncio.run(main(a))
    print(json.dumps(r, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1), encoding="utf-8")
