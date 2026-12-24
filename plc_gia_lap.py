"""Simulated PLC for the vision-plc demo (V4).

A Modbus TCP server (pymodbus, 127.0.0.1:5020) that runs a PLC-style scan loop every 10 ms:
conveyor + encoder, photo sensor at the camera station, a shift register (FIFO) of the products
between camera and pusher, and a reject pusher. Register map: BANG_THANH_GHI.md.

A product enters the FIFO when the photo sensor sees it, together with the encoder value at that
moment and the verdict "pending". The vision result is matched to it later by product id, so a slow
result changes nothing about WHERE the product is pushed. What happens to unusual results:
  * no result by the time the product is at the pusher -> pushed like NG, counted in HR_NO_RESULT too;
  * result after its product was pushed as no result   -> ignored, no ack, counted in HR_LATE;
  * second result for the same product                 -> first one kept, acked again, counted in HR_IGNORED;
  * unknown product id, or no verdict in the message   -> ignored, no ack, counted in HR_IGNORED.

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
HR_CAM_PID, HR_NO_RESULT, HR_LATE, HR_IGNORED = range(11, 15)      # added 2026-12-23; 0..10 keep their old meaning
N_CO, N_HR = 7, 15
RESULT_OK, RESULT_NG = 1, 2

# ---- conveyor timing (in encoder pulses; 1 pulse per 10 ms scan while running) ----
SCAN_S = 0.010
ENC_PER_SCAN = 1
PITCH = 50                 # distance between products (pulses) -> one product every 0.5 s
CAM_FIRST = 50             # encoder value when the first product reaches the camera
CAM_TO_PUSH = 200          # camera -> pusher distance (pulses) -> 4 products between them
SENSOR_SCANS = 5           # photo sensor stays on for 5 scans (50 ms) per product
PUSHER_DWELL = 8           # pusher stays extended for 8 scans (80 ms)
HISTORY = 64               # products remembered after the pusher, to tell a late or repeated result from an unknown id


@dataclass
class Item:
    pid: int
    cam_enc: int           # 16-bit encoder value when the photo sensor saw the product
    ng: bool | None = None # None = no vision result yet


class PlcLogic:
    """One PLC: call scan() every 10 ms. `co` / `hr` are the Modbus coil / holding-register images.
    `max_products`: the simulated infeed stops after this many products (None = endless)."""

    def __init__(self, max_products: int | None = None) -> None:
        self.max_products = max_products
        self.co = [0] * N_CO
        self.hr = [0] * N_HR
        # (product_id, encoder) at the photo sensor and at every push; for tests and scoring, cleared by a reset
        self.sensor_log: list[tuple[int, int]] = []
        self.fire_log: list[tuple[int, int]] = []
        self.reset_state()

    def reset_state(self) -> None:
        self.enc = 0                                     # 16-bit, wraps like the register
        self.to_next = CAM_FIRST                         # pulses until the next product reaches the photo sensor
        self.arrived = 0
        self.last_pid = 0                                # 1..65535, then 1 again (0 = no product yet)
        self.sensor_left = 0
        self.pusher_left = 0
        self.queue: deque[Item] = deque()
        self.passed: deque[Item] = deque(maxlen=HISTORY)
        self.sensor_log.clear()
        self.fire_log.clear()
        self.prev_reset = 0
        self.co[CO_VALID] = 0                            # a result written before the reset is not for a new product
        for a in (HR_ENC, HR_OK, HR_NG, HR_TOTAL, HR_SHIFT, HR_ACK, HR_FIRE,
                  HR_CAM_PID, HR_NO_RESULT, HR_LATE, HR_IGNORED):
            self.hr[a] = 0

    def _count(self, register: int) -> None:
        self.hr[register] = (self.hr[register] + 1) & 0xFFFF

    def _latch_result(self) -> None:
        """Match one vision result (HR_PID, HR_RESULT, CO_REJECT_NG) to its product."""
        co, hr = self.co, self.hr
        pid = hr[HR_PID]
        ng = bool(co[CO_REJECT_NG]) or hr[HR_RESULT] == RESULT_NG
        if not ng and hr[HR_RESULT] != RESULT_OK:        # neither OK nor NG: not a verdict
            self._count(HR_IGNORED)
            return
        item = next((it for it in self.queue if it.pid == pid), None)
        if item is not None and item.ng is None:
            item.ng = ng
            hr[HR_ACK] = pid
            return
        if item is None:                                 # newest first: after the id wrap the latest product counts
            item = next((it for it in reversed(self.passed) if it.pid == pid), None)
        if item is not None and item.ng is not None:     # repeated result: keep the first, confirm again
            hr[HR_ACK] = pid
            self._count(HR_IGNORED)
        elif item is not None:                           # already pushed as "no result"
            self._count(HR_LATE)
        else:
            self._count(HR_IGNORED)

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
            self.enc = (self.enc + ENC_PER_SCAN) & 0xFFFF
            self.to_next -= ENC_PER_SCAN
            if self.to_next <= 0 and (self.max_products is None or self.arrived < self.max_products):
                self.sensor_left = SENSOR_SCANS
                self.to_next += PITCH
                self.arrived += 1
                self.last_pid = self.last_pid % 0xFFFF + 1
                self.queue.append(Item(self.last_pid, self.enc))
                self.sensor_log.append((self.last_pid, self.enc))
                hr[HR_CAM_PID] = self.last_pid
        co[CO_PHOTO] = 1 if self.sensor_left > 0 else 0
        if self.sensor_left > 0:
            self.sensor_left -= 1
        hr[HR_ENC] = self.enc

        # handshake: one vision result per strobe; the strobe is always cleared
        if co[CO_VALID]:
            self._latch_result()
            co[CO_VALID] = 0

        # product reaches the pusher -> reject unless the verdict is OK, count either way.
        # The travelled distance is a 16-bit difference, so it stays right when the encoder wraps.
        while self.queue and (self.enc - self.queue[0].cam_enc) & 0xFFFF >= CAM_TO_PUSH:
            it = self.queue.popleft()
            self.passed.append(it)
            if it.ng is None:                            # fail-safe: an uninspected product is not good
                self._count(HR_NO_RESULT)
            if it.ng is None or it.ng:
                if self.pusher_left == 0:
                    self._count(HR_FIRE)
                self.pusher_left = PUSHER_DWELL
                self._count(HR_NG)
                self.fire_log.append((it.pid, self.enc))
            else:
                self._count(HR_OK)
            hr[HR_TOTAL] = (hr[HR_OK] + hr[HR_NG]) & 0xFFFF
        co[CO_PUSHER] = 1 if self.pusher_left > 0 else 0
        if self.pusher_left > 0:
            self.pusher_left -= 1

        # NG mask of the products still on the conveyor: bit 0 = newest (camera side); a pending product shows 0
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
