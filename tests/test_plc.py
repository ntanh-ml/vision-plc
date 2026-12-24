"""Tests for the simulated PLC (V4): three conveyor scenarios on the scan logic + one Modbus TCP round trip."""
import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plc_gia_lap as P  # noqa: E402


def run_line(verdicts: list[bool], extra_scans: int = 400) -> P.PlcLogic:
    """Drive the logic like a vision client: on every photo-sensor rising edge, write the next verdict (True = NG)."""
    plc = P.PlcLogic(max_products=len(verdicts))
    plc.co[P.CO_RUN] = 1
    prev, k = 0, 0
    max_scans = P.CAM_FIRST + P.PITCH * len(verdicts) + P.CAM_TO_PUSH + extra_scans
    for _ in range(max_scans):
        plc.scan()
        photo = plc.co[P.CO_PHOTO]
        if photo and not prev and k < len(verdicts):
            ng = verdicts[k]
            k += 1
            plc.hr[P.HR_PID] = k
            plc.hr[P.HR_RESULT] = P.RESULT_NG if ng else P.RESULT_OK
            plc.co[P.CO_REJECT_NG] = int(ng)
            plc.co[P.CO_VALID] = 1
        prev = photo
    assert k == len(verdicts), "every product must pass the camera"
    return plc


def check(plc: P.PlcLogic, verdicts: list[bool]) -> None:
    n_ng = sum(verdicts)
    assert plc.hr[P.HR_TOTAL] == len(verdicts)
    assert plc.hr[P.HR_NG] == n_ng
    assert plc.hr[P.HR_OK] == len(verdicts) - n_ng
    assert plc.hr[P.HR_FIRE] == n_ng, "one pusher actuation per NG product"
    rejected = [pid for pid, _ in plc.fire_log]
    assert rejected == [i + 1 for i, ng in enumerate(verdicts) if ng], "exactly the NG products are rejected, in order"
    assert not plc.queue and plc.hr[P.HR_SHIFT] == 0


def test_all_ok():
    v = [False] * 10
    check(run_line(v), v)


def test_alternating():
    v = [i % 2 == 1 for i in range(12)]
    check(run_line(v), v)


def test_two_ng_back_to_back():
    v = [False, False, True, True, False, False]
    plc = run_line(v)
    check(plc, v)
    (p1, e1), (p2, e2) = plc.fire_log
    assert (p1, p2) == (3, 4) and e2 - e1 == P.PITCH       # two separate shots one pitch apart, not merged


def test_shift_register_mask_while_on_conveyor():
    plc = P.PlcLogic(max_products=3)
    plc.co[P.CO_RUN] = 1
    verdicts, prev, k, masks = [True, False, True], 0, 0, []
    for _ in range(P.CAM_FIRST + P.PITCH * 3):
        plc.scan()
        if plc.co[P.CO_PHOTO] and not prev and k < 3:
            k += 1
            ng = verdicts[k - 1]
            plc.hr[P.HR_PID], plc.hr[P.HR_RESULT] = k, P.RESULT_NG if ng else P.RESULT_OK
            plc.co[P.CO_REJECT_NG], plc.co[P.CO_VALID] = int(ng), 1
        prev = plc.co[P.CO_PHOTO]
        masks.append(plc.hr[P.HR_SHIFT])
    assert masks[-1] == 0b101          # newest (bit 0) NG, middle OK, oldest NG


def test_modbus_round_trip():
    """Server + real Modbus TCP client on localhost: read the product id at the camera, write a verdict for it,
    PLC acknowledges it. The registers added later are readable, the client-only write rule still holds."""
    from pymodbus.client import AsyncModbusTcpClient

    async def main():
        logic = P.PlcLogic(max_products=1)
        srv = asyncio.create_task(P.run_server("127.0.0.1", 5029, logic))
        await asyncio.sleep(0.6)
        cli = AsyncModbusTcpClient("127.0.0.1", port=5029)
        await cli.connect()
        await cli.write_coil(P.CO_RUN, True)
        for _ in range(200):
            if (await cli.read_coils(P.CO_PHOTO, count=1)).bits[0]:
                break
            await asyncio.sleep(0.005)
        pid = (await cli.read_holding_registers(P.HR_CAM_PID, count=1)).registers[0]
        await cli.write_registers(P.HR_PID, [pid, P.RESULT_NG])
        await cli.write_coil(P.CO_REJECT_NG, True)
        await cli.write_coil(P.CO_VALID, True)
        await cli.write_register(P.HR_CAM_PID, 999)      # PLC-owned: must have no effect
        await asyncio.sleep(0.3)
        hr = (await cli.read_holding_registers(0, count=P.N_HR)).registers
        co = (await cli.read_coils(0, count=P.N_CO)).bits
        cli.close()
        srv.cancel()
        return hr, co, logic

    hr, co, logic = asyncio.run(main())
    assert hr[P.HR_CAM_PID] == 1 and hr[P.HR_ACK] == 1 and hr[P.HR_PLC_HB] > 0 and hr[P.HR_ENC] > 0
    assert co[P.CO_READY] and not co[P.CO_VALID]
    assert hr[P.HR_SHIFT] & 1 and len(logic.queue) == 1 and logic.queue[0].ng
