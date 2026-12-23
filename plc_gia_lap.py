"""Simulated PLC for the vision-plc demo (V4).

A Modbus TCP server (pymodbus, 127.0.0.1:5020) that runs a PLC-style scan loop every 10 ms:
conveyor + encoder, photo sensor at the camera station, a shift register (FIFO) that keeps the
OK/NG verdict of every product between camera and pusher, and a reject pusher that fires only
for NG products when they reach the pusher position. Register map: BANG_THANH_GHI.md.

The scan logic (`PlcLogic`) is plain Python with no I/O, so it can be unit-tested
deterministically; `run_server()` only copies values between the Modbus datastore and the logic.

Run:  python plc_gia_lap.py            (Ctrl+C to stop)
"""
from __future__ import annotations

import argparse
import asyncio
import time
from collections import deque
from dataclasses import dataclass

# ---- register map (PDU addresses, see BANG_THANH_GHI.md) ----
CO_RUN, CO_REJECT_NG, CO_VALID, CO_RESET, CO_PHOTO, CO_PUSHER, CO_READY = range(7)
HR_VIS_HB, HR_PLC_HB, HR_PID, HR_RESULT, HR_ENC, HR_OK, HR_NG, HR_TOTAL, HR_SHIFT, HR_ACK, HR_FIRE = range(11)
N_CO, N_HR = 7, 11
RESULT_OK, RESULT_NG = 1, 2

# ---- conveyor timing (in encoder pulses; 1 pulse per 10 ms scan while running) ----
SCAN_S = 0.010
ENC_PER_SCAN = 1
PITCH = 50                 # distance between products (pulses) -> one product every 0.5 s
CAM_FIRST = 50             # encoder value when the first product reaches the camera
CAM_TO_PUSH = 200          # camera -> pusher distance (pulses) -> 4 products between them
SENSOR_SCANS = 5           # photo sensor stays on for 5 scans (50 ms) per product
PUSHER_DWELL = 8           # pusher stays extended for 8 scans (80 ms)


@dataclass
class Item:
    pid: int
    ng: bool
    at: int                # encoder position where the product reaches the pusher


class PlcLogic:
    """One PLC: call scan() every 10 ms. `co` / `hr` are the Modbus coil / holding-register images."""

    def __init__(self) -> None:
        self.co = [0] * N_CO
        self.hr = [0] * N_HR
        self.reset_state()
        self.fire_log: list[tuple[int, int]] = []        # (product_id, encoder) for every pusher shot (for tests / logs)

    def reset_state(self) -> None:
        self.enc = 0
        self.next_cam = CAM_FIRST
        self.sensor_left = 0
        self.pusher_left = 0
        self.queue: deque[Item] = deque()
        self.prev_reset = 0
        for a in (HR_ENC, HR_OK, HR_NG, HR_TOTAL, HR_SHIFT, HR_ACK, HR_FIRE):
            self.hr[a] = 0

    def scan(self) -> None:
        co, hr = self.co, self.hr
        # reset on rising edge, then auto-clear
        if co[CO_RESET] and not self.prev_reset:
            self.reset_state()
            co[CO_RESET] = 0
        self.prev_reset = co[CO_RESET]
        co[CO_READY] = 1
        hr[HR_PLC_HB] = (hr[HR_PLC_HB] + 1) & 0xFFFF

        # conveyor + photo sensor at the camera station
        if co[CO_RUN]:
            self.enc += ENC_PER_SCAN
            if self.enc >= self.next_cam:
                self.sensor_left = SENSOR_SCANS
                self.next_cam += PITCH
        co[CO_PHOTO] = 1 if self.sensor_left > 0 else 0
        if self.sensor_left > 0:
            self.sensor_left -= 1
        hr[HR_ENC] = self.enc & 0xFFFF

        # latch the vision verdict into the shift register (handshake, one product per strobe)
        if co[CO_VALID] and hr[HR_PID] != hr[HR_ACK]:
            ng = bool(co[CO_REJECT_NG]) or hr[HR_RESULT] == RESULT_NG
            self.queue.append(Item(hr[HR_PID], ng, self.enc + CAM_TO_PUSH))
            hr[HR_ACK] = hr[HR_PID]
            co[CO_VALID] = 0

        # product reaches the pusher -> reject if NG, count either way
        while self.queue and self.enc >= self.queue[0].at:
            it = self.queue.popleft()
            if it.ng:
                if self.pusher_left == 0:
                    hr[HR_FIRE] = (hr[HR_FIRE] + 1) & 0xFFFF
                self.pusher_left = PUSHER_DWELL
                hr[HR_NG] = (hr[HR_NG] + 1) & 0xFFFF
                self.fire_log.append((it.pid, self.enc))
            else:
                hr[HR_OK] = (hr[HR_OK] + 1) & 0xFFFF
            hr[HR_TOTAL] = (hr[HR_OK] + hr[HR_NG]) & 0xFFFF
        co[CO_PUSHER] = 1 if self.pusher_left > 0 else 0
        if self.pusher_left > 0:
            self.pusher_left -= 1

        # NG mask of the products still on the conveyor: bit 0 = newest (camera side)
        mask = 0
        for i, it in enumerate(reversed(self.queue)):
            if i < 16 and it.ng:
                mask |= 1 << i
        hr[HR_SHIFT] = mask


# Fields written by the vision client / HMI (the PLC only reads them, except the auto-cleared strobes)
CLIENT_CO = (CO_RUN, CO_REJECT_NG, CO_VALID, CO_RESET)
CLIENT_HR = (HR_VIS_HB, HR_PID, HR_RESULT)


async def run_server(host: str = "127.0.0.1", port: int = 5020, logic: PlcLogic | None = None) -> None:
    """Modbus TCP server (pymodbus >= 3.16 SimDevice API). The scan task updates `logic` every 10 ms;
    the request `action` serves reads from `logic` and applies client writes to `logic`."""
    from pymodbus.server import StartAsyncTcpServer
    from pymodbus.simulator import DataType, SimData, SimDevice

    logic = logic or PlcLogic()

    async def action(fc: int, start: int, address: int, count: int, regs: list, set_values):
        if fc in (5, 15) and set_values is not None:            # write coil(s): coil address = address
            for k, v in enumerate(set_values):
                if address + k in CLIENT_CO:
                    logic.co[address + k] = int(bool(v))
        elif fc in (6, 16) and set_values is not None:          # write holding register(s)
            for k, v in enumerate(set_values):
                if address + k in CLIENT_HR:
                    logic.hr[address + k] = int(v) & 0xFFFF
        elif fc == 1:                                           # read coils: coil i = bit i of block register 0
            regs[0 - start] = sum((logic.co[k] & 1) << k for k in range(N_CO))
        elif fc == 3:                                           # read holding registers
            for k in range(N_HR):
                regs[k - start] = logic.hr[k]
        return None

    dev = SimDevice(
        id=1,
        simdata=([SimData(0, count=16, values=0, datatype=DataType.BITS)],
                 [SimData(0, count=16, values=0, datatype=DataType.BITS)],
                 [SimData(0, count=N_HR + 5, values=0, datatype=DataType.REGISTERS)],
                 [SimData(0, count=8, values=0, datatype=DataType.REGISTERS)]),
        action=action,
    )

    async def loop() -> None:
        nxt = time.perf_counter()
        while True:
            logic.scan()
            nxt += SCAN_S
            await asyncio.sleep(max(0.0, nxt - time.perf_counter()))

    task = asyncio.create_task(loop())
    try:
        await StartAsyncTcpServer(context=dev, address=(host, port))
    finally:
        task.cancel()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5020)
    a = ap.parse_args()
    print(f"Simulated PLC on {a.host}:{a.port} (scan {SCAN_S * 1000:.0f} ms). Ctrl+C to stop.")
    asyncio.run(run_server(a.host, a.port))
