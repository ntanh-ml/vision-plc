# Vision + PLC Conveyor Quality Inspection Demo

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ntanh-ml/vision-plc/blob/main/colab_demo.ipynb)

**English** · [繁體中文](#繁體中文簡介)

![Closed loop: YOLO11n verdict → Modbus TCP → simulated PLC → reject pusher](ket_qua/demo.gif)

End-to-end, software-only demo of an inline quality check on a conveyor: **a YOLO11n detector decides OK / NG for every bottle, writes the verdict over Modbus TCP to a simulated PLC, and the PLC fires a reject pusher only when that NG bottle reaches the pusher.** No camera or PLC hardware is needed — everything runs on one PC and every number below comes from a real run of the scripts in this repository.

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
    VIS -- "Verdict, Product ID, Heartbeat" --> MOD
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
| `plc_gia_lap.py` | V4 | Simulated PLC: 10 ms scan, encoder, photo sensor, FIFO shift register with handshake, reject pusher; Modbus TCP server on `127.0.0.1:5020` (pymodbus 3.16 `SimDevice` API) |
| `tests/test_plc.py` | V4 | pytest: all OK, alternating, two NG back to back, shift-register mask, real Modbus TCP round trip |
| `chay_demo.py` | V5 | Closed loop: photo sensor → YOLO11n → Modbus write → PLC → pusher, scored against ground truth; optional monitoring video |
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
Run the PLC tests with `python -m pytest -q tests`. Install first (see *Environment Setup* below). Heavy outputs (dataset, training runs, weights) go to `./work/` (git-ignored); set the environment variable `VISION_PLC_WORK` to put them somewhere else, or use `--out` / `--heavy` / `--model`. A quick plumbing test without any model: `python chay_demo.py --oracle --n 40`.

## Results (real runs, 2026-12-09 / 10)

**Detector (V3, `ket_qua/v3_metrics.json`)** — 200 validation images / 265 bottles, imgsz 320, seed 0, 60 epochs, 4.9 min training:

| | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| all | 0.9996 | 1.0 | 1.0 | 1.0 |

Inference per 320 px image (median of 100 `predict` calls, incl. pre/post-processing): **GPU 13.21 ms**, **CPU 23.34 ms** (GTX 1080 Ti, desktop CPU).

**Closed loop (V5, `ket_qua/v5_ket_qua.json`)** — 500 *new* products (seed 3030, never seen in training), 253 of them NG:

| Correct rejects | False rejects | Missed NG | PLC OK / NG count | Pusher shots |
|---|---|---|---|---|
| 253 | 0 | 0 | 247 / 253 | 253 |

Latency from image to verdict written in the PLC registers: **p50 39.35 ms, p95 46.09 ms, max 138.51 ms** (GPU inference + three Modbus TCP writes, all on localhost). Products arrive every 0.5 s, so the PLC always has the verdict long before the bottle reaches the pusher.

## Limitations (read before quoting the numbers)

- **Synthetic images.** Train, validation and demo images come from the same simple drawing code, so the task is almost perfectly separable — the 1.0 mAP says the pipeline works, *not* that the model would work on a real camera. A real deployment needs real images (lighting, reflections, label variety, small cap defects) and a test set from a different distribution.
- **Simulated PLC.** The scan logic is Python (not IEC 61131-3) and its 10 ms period is best-effort asyncio timing on a desktop OS, not real-time.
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
- AI assistance: code and documentation were drafted with AI coding assistants and checked by running every script; all numbers come from logged runs.

---

## 繁體中文簡介

**輸送帶瓶蓋檢測：影像 AI + PLC 的完整閉迴路示範（全部在一台電腦上用軟體模擬）。**
YOLO11n 判斷每一個瓶子的瓶蓋是 OK 還是 NG，透過 Modbus TCP 把結果寫進模擬 PLC；PLC 用編碼器和移位暫存器追蹤瓶子位置，等那一瓶走到推桿前面才推出去。

- **流程：** 光電感測器觸發 → YOLO11n 推論 → Modbus TCP 寫入（產品編號、判定、握手位元）→ 模擬 PLC（10 ms 掃描、移位暫存器）→ 剔除推桿與計數。
- **結果（實際執行的紀錄）：** 驗證集 200 張圖（265 個瓶子）mAP50 為 1.0；500 個全新產品（253 個 NG）全部正確剔除，誤剔除 0、漏剔除 0；影像到 PLC 暫存器延遲 p50 39 ms、p95 46 ms（GTX 1080 Ti，localhost）。
- **限制：** 影像是程式畫出來的模擬資料，訓練與測試來自同一種畫法，所以分數接近滿分只代表流程能跑通，**不代表真實相機也能做到**；PLC 邏輯是 Python，不是 IEC 61131-3，10 ms 掃描不是即時系統；Modbus 只在本機測試；沒有接過真的相機、PLC 或推桿。請只在隔離的測試電腦上執行，不要連到生產設備。
- **執行：** 見上方 *Run it* 的三個指令，或用 Colab 筆記本 `colab_demo.ipynb`（小規模版本）。
- **授權：** AGPL-3.0（因為使用 Ultralytics YOLO11）。程式與文件由 AI 程式助理協助撰寫，每個腳本都實際執行並檢查過，所有數字都來自執行紀錄。
