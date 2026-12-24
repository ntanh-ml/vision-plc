# Vision + PLC Conveyor Quality Inspection Demo

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ntanh-ml/vision-plc/blob/main/colab_demo.ipynb)

**English** · [繁體中文](#繁體中文簡介)

![Closed loop: YOLO11n verdict → Modbus TCP → simulated PLC → reject pusher](ket_qua/demo.gif)

End-to-end, software-only demo of an inline quality check on a conveyor: **a YOLO11n detector decides OK / NG for every bottle, writes the verdict over Modbus TCP to a simulated PLC, and the PLC fires a reject pusher when that bottle reaches the pusher.** No camera or PLC hardware is needed — everything runs on one PC. Every number below comes from a real run; the 500-product run was repeated on 2026-12-24 after a fix to the push position (see [Known issue fixed](#known-issue-fixed-push-position-2026-12-23)).

Full 25 s monitoring video: [`ket_qua/demo.mp4`](ket_qua/demo.mp4) · sample of the synthetic training images:

![Synthetic training images with their labels](ket_qua/mau_anh.jpg)

## Architecture

```mermaid
flowchart LR
    CAM["Camera / Conveyor Feed<br/>(Synthetic Bottle Frames)"]
    VIS["Vision Pipeline (Python)<br/>YOLO11n OK/NG Detection"]
    MOD["Modbus TCP<br/>127.0.0.1:5020"]
    PLC["Simulated PLC<br/>10 ms Scan · Encoder · Shift Register"]
    PUSH["Reject Pusher<br/>(Actuator Triggered on NG)"]
    CNT["Counter & Monitor<br/>OK / NG Totals · Live Overlay"]

    CAM --> VIS
    VIS -- "Product ID, Verdict, Strobe" --> MOD
    MOD <--> PLC
    PLC -- "Reject Coil / Dwell Timer" --> PUSH
    PLC -- "OK/NG Counts, Encoder, Pusher State" --> CNT
    VIS -- "Bounding Boxes & Confidence" --> CNT
```

## What is in the repository

| File | Milestone | What it does |
|---|---|---|
| `sinh_anh.py` | V2 | Deterministic synthetic dataset: side-view bottles on a conveyor, `ok` = cap seated, `ng` = cap missing or tilted; YOLO labels come straight from the drawing coordinates |
| `train.py` | V3 | Fine-tunes `yolo11n.pt` on the synthetic set, writes metrics + confusion matrix, times inference on CPU and GPU |
| `plc_gia_lap.py` | V4 | Simulated PLC: 10 ms scan, encoder, photo sensor, FIFO shift register (encoder value taken at the sensor, vision result matched by product ID), reject pusher; Modbus TCP server on `127.0.0.1:5020` (pymodbus 3.16 `SimDevice` API) |
| `tests/test_plc.py` | V4 | pytest: all OK, alternating, two NG back to back, shift-register mask, real Modbus TCP round trip |
| `tests/test_push_position.py` | V4 | pytest: push position with results 0–490 ms late; missing, late, repeated and unknown results; conveyor stop; 16-bit wrap; reset |
| `chay_demo.py` | V5 | Closed loop: photo sensor → YOLO11n → Modbus write → PLC → pusher, scored against ground truth and by push position; optional monitoring video |
| `BANG_THANH_GHI.md` | V1 | Coil / holding-register map and handshake |
| `colab_demo.ipynb` | V6 | Small version of the whole pipeline for Google Colab |
| `ket_qua/` | V2–V5 | Sample grid, metrics JSON, confusion matrix, 25 s monitoring video (+ GIF excerpt) |

File names are Vietnamese (the author's notes): *sinh_anh* = generate images, *plc_gia_lap* = simulated PLC, *chay_demo* = run demo, *bang_thanh_ghi* = register map, *ket_qua* = results.

## Run it (3 commands, Windows or Linux, Python 3.12)

```bash
python sinh_anh.py                                   # 800 train + 200 val images (seed 2026)
python train.py --epochs 60 --device 0               # YOLO11n fine-tune (~5 min on a GTX 1080 Ti); use --device cpu without a GPU
python chay_demo.py --device 0 --n 500 --video ket_qua/demo.mp4   # PLC simulator + vision loop, 500 products (~4 min)
```
Run the PLC tests with `python -m pytest -q tests`. Install first (see *Environment Setup* below). Heavy outputs (dataset, training runs, weights) go to `./work/` (git-ignored); set the environment variable `VISION_PLC_WORK` to put them somewhere else, or use `--out` / `--heavy` / `--model`. A quick plumbing test without any model: `python chay_demo.py --oracle --n 40` (add `--delay-ms 140` to make every verdict 140 ms late).

## How a result finds its bottle

1. The photo sensor sees a bottle. In that scan the PLC gives it the next product ID and stores the **encoder value at the sensor**, with the verdict "pending".
2. The vision client reads that ID, runs the detector and sends ID + verdict. The PLC finds the bottle by ID, stores the verdict and echoes the ID as the acknowledgement.
3. When the encoder has moved 200 pulses since the sensor, the bottle is at the pusher. NG is pushed. **Still no result is also pushed** and counted separately: an uninspected bottle is not a good bottle.

So the vision delay decides only *whether* the verdict is in time, never *where* the bottle is pushed. In time means: within 2 s for a single bottle, and under 0.5 s on average, because the demo client works on one bottle at a time and a new one comes every 0.5 s. A slower client misses bottles, and they are pushed without a result. Late, repeated and unknown results, conveyor stop, counter wrap and reset are specified in [`BANG_THANH_GHI.md`](BANG_THANH_GHI.md) and tested.

## Results (real runs, 2026-12-09 / 10)

**Detector (V3, `ket_qua/v3_metrics.json`)** — 200 validation images / 265 bottles, imgsz 320, seed 0, 60 epochs, 4.9 min training:

| | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| all | 0.9996 | 1.0 | 1.0 | 1.0 |

Inference per 320 px image (median of 100 `predict` calls, incl. pre/post-processing): **GPU 13.21 ms**, **CPU 23.34 ms** (GTX 1080 Ti, desktop CPU).

**Closed loop (`ket_qua/v5b_ket_qua_sau_sua.json`)** — 500 *new* products (seed 3030, never seen in training), 253 of them NG. Run again on 2026-12-24 with the fixed PLC logic described below, scored by which bottle is really in front of the pusher:

| Correct rejects | False rejects | Missed NG | PLC OK / NG count | Pusher shots |
|---|---|---|---|---|
| 253 | 0 | 0 | 247 / 253 | 253 |

Latency from image to verdict written in the PLC registers: **p50 43.5 ms, p95 47.25 ms, max 267.12 ms** (GPU inference + Modbus TCP traffic, all on localhost). Push position error: 0 pulses on every shot; wrong bottle: 0. The first run, before the fix (`ket_qua/v5_ket_qua.json`), gave the same counts and 39.35 / 46.09 / 138.51 ms; the videos quote that run. Products arrive every 0.5 s, so the PLC always has the verdict long before the bottle reaches the pusher.

## Known issue fixed: push position (2026-12-23)

**What was wrong.** The old PLC code computed the push position as "encoder now + 200" at the moment the *vision result arrived*, not when the bottle passed the sensor. Every 10 ms of vision delay therefore moved the push one encoder pulse downstream.

**Why the results did not show it.** The demo scored by product ID: "was product 17 pushed?" The ID was right even when the pusher moved at the wrong place. The first 253 / 253 run (`ket_qua/v5_ket_qua.json`) was measured with that code. Its push positions were not logged, so they cannot be checked afterwards; at 1 pulse per 10 ms, the measured delays of 39 ms (median) and 139 ms (maximum) mean pushes an estimated 5 and 15 pulses late. The GIF and the video above were recorded with that code too.

**How it was found.** An AI-assisted review of this repository asked: "if the image result is 140 ms late, where does the pusher hit?" The result was then delayed on purpose and the encoder read at the push.

**Check.** The test was written first and failed on the old code. Then 40 products, verdicts taken from the ground truth (no model), every verdict delayed on purpose; old and fixed code get the same position score:

| Verdict delay | Old code: position error (median / max) | Old code: pushes that hit the wrong bottle | Fixed code: position error (max) | Fixed code: wrong bottle |
|---|---|---|---|---|
| 140 ms | 15 / 16 pulses | 0 of 22 | 0 | 0 of 22 |
| 440 ms | 46 / 47 pulses | **22 of 22** | 0 | 0 of 22 |

One bottle comes every 50 pulses. In the 440 ms run of the old code, the old score still said 22 correct, 0 false, 0 missed; the new score says 9 correct, 13 false, 13 missed. The old-code rows come from a one-off comparison script that is not in this repository, and they change by about one pulse from run to run. Fixed-code logs: `ket_qua/oracle_delay140.json`, `ket_qua/oracle_delay440.json`; repeat with `python chay_demo.py --oracle --n 40 --delay-ms 440`. `chay_demo.py` now credits each push to the bottle that is in front of the pusher (or to none, if the belt is empty there) and reports the position error.

## Limitations (read before quoting the numbers)

- **Synthetic images.** Train, validation and demo images come from the same simple drawing code, so the task is almost perfectly separable — the 1.0 mAP says the pipeline works, *not* that the model would work on a real camera. A real deployment needs real images (lighting, reflections, label variety, small cap defects) and a test set from a different distribution.
- **Simulated PLC.** The scan logic is Python (not IEC 61131-3) and its 10 ms period is best-effort asyncio timing on a desktop OS, not real-time.
- **Position error 0 is a property of the simulation.** Encoder, sensor and pusher share one scan loop; a real line adds sensor delay, valve and cylinder travel time and belt slip, which need an offset measured on the machine.
- **The score checks only the moment a push starts.** It does not check whether the pusher is back before the next bottle arrives. Here the push lasts 8 scans (80 ms) and bottles are 500 ms apart; a longer push would need its own test.
- **Localhost only.** Modbus TCP runs on 127.0.0.1, so network latency is ~0; on a plant network it must be measured again.
- **Not tested with a camera, PLC or pusher hardware.**
- Only run this on an isolated test machine; do not connect production equipment to it.

## Environment Setup
Python 3.12 in a virtual environment (Windows PowerShell shown; on Linux use `python3.12 -m venv .venv` and `.venv/bin/python`):

```powershell
# 1. Create an isolated venv
py -3.12 -m venv .venv

# 2. Install CUDA-enabled PyTorch (the cu126 build still supports Pascal GPUs such as the GTX 1080 Ti)
.venv\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126

# 3. Install the pinned project dependencies
.venv\Scripts\python.exe -m pip install -r requirements.txt
```
No GPU: install the same torch / torchvision versions from PyPI and pass `--device cpu`.

## Licensing Notice

- Copyright © 2026 Tuan Anh Nguyen (阮俊英). This repository is released under the **GNU AGPL-3.0** ([`LICENSE`](LICENSE)), because it builds on **Ultralytics YOLO11** (AGPL-3.0; the license also covers weights trained with it). Third-party libraries keep their own licenses: pymodbus BSD-3-Clause, OpenCV Apache-2.0, PyTorch BSD-3-Clause, NumPy BSD-3-Clause (with bundled MIT / 0BSD / Zlib / CC0 parts), Matplotlib PSF-based, Pillow MIT-CMU, pytest MIT.
- The weights (`*.pt`), datasets and training runs are **not** in the repository; the scripts regenerate them (`yolo11n.pt` is downloaded by Ultralytics on first use).
- AI assistance: code and documentation were drafted with AI coding assistants and checked by running every script; all numbers come from real runs.

---

## 繁體中文簡介

**輸送帶瓶蓋檢測：影像 AI + PLC 的完整閉迴路示範（全部在一台電腦上用軟體模擬）。**
YOLO11n 判斷每一個瓶子的瓶蓋是 OK 還是 NG，透過 Modbus TCP 把結果寫進模擬 PLC；PLC 在光電感測器看到瓶子的那一刻記下編碼器位置，影像結果回來後再用產品編號對上那一瓶，等它走到推桿前面才推出去。

- **流程：** 光電感測器觸發 → YOLO11n 推論 → Modbus TCP 寫入（產品編號、判定、握手位元）→ 模擬 PLC（10 ms 掃描、移位暫存器）→ 剔除推桿與計數。
- **對應方式：** 推桿位置只看「感測器當時的編碼器值 + 200 脈波」，和影像花多久無關。示範的影像程式一次只處理一瓶，所以平均每瓶要在 0.5 秒內完成，不然會漏看瓶子。瓶子到推桿前還沒有結果，就當成不良品推出，並另外計數。結果太晚到、重複、編號對不上、輸送帶中途停止、16 位元計數器歸零、重置，都有明確規則和測試，見 `BANG_THANH_GHI.md`。
- **結果（實際執行的紀錄）：** 驗證集 200 張圖（265 個瓶子）mAP50 為 1.0；500 個全新產品（253 個 NG）全部正確剔除，誤剔除 0、漏剔除 0（2026-12-24 用修正後的程式重跑，並核對推桿前面實際是哪一瓶；推桿位置誤差 0）；影像到 PLC 暫存器延遲 p50 44 ms、p95 47 ms、最慢 267 ms（GTX 1080 Ti，localhost）。
- **已修正的問題（2026-12-23）：** 舊程式在「收到影像結果的那一刻」才計算推桿位置，所以影像晚多久，推桿就晚多久。原本的評分只核對產品編號，因此 253／253 看不出這個錯。用 AI 協助檢查專案時，提出「影像晚 140 ms 才回來，推桿會打在哪裡？」這個問題，再故意延遲結果、讀出編碼器，才確認有錯。先寫出會失敗的測試，再修正。用 40 個產品（直接用正確答案，不跑模型）比較：延遲 440 ms 時，舊程式 22 次推桿全部打到下一瓶，舊評分卻仍是滿分（22 個正確）；改用新評分，同樣的舊程式只有 9 個正確、誤剔除 13 個、漏剔除 13 個。修正後位置誤差為 0。新評分看的是推桿動作時，實際在推桿前面的是哪一瓶。
- **限制：** 影像是程式畫出來的模擬資料，訓練與測試來自同一種畫法，所以分數接近滿分只代表流程能跑通，**不代表真實相機也能做到**；PLC 邏輯是 Python，不是 IEC 61131-3，10 ms 掃描不是即時系統；Modbus 只在本機測試；沒有接過真的相機、PLC 或推桿，位置誤差 0 只在模擬中成立，實機還要量感測器、電磁閥和氣缸的延遲；評分只看推桿開始伸出的那一刻，沒有檢查下一瓶到之前推桿是否已縮回。請只在隔離的測試電腦上執行，不要連到生產設備。
- **執行：** 見上方 *Run it* 的三個指令，或用 Colab 筆記本 `colab_demo.ipynb`（小規模版本）。
- **授權：** AGPL-3.0（因為使用 Ultralytics YOLO11）。程式與文件由 AI 程式助理協助撰寫，每個腳本都實際執行並檢查過，所有數字都來自實際執行的結果。
