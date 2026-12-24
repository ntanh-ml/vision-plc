"""Where does the pusher hit? The push must happen CAM_TO_PUSH pulses after the photo sensor saw the bottle,
however long the vision result takes. (Counting by product id cannot see a late push: the id is still right.)

Everything is observed from outside, like a client would: photo-sensor coil, pusher coil and encoder register.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plc_gia_lap as P  # noqa: E402


def drive(verdicts: list[bool], delay_scans: int) -> list[int]:
    """Send every verdict `delay_scans` scans after its photo-sensor edge. Returns, for each push, the
    encoder distance between the sensor edge of the NG bottle and the pusher edge."""
    plc = P.PlcLogic(max_products=len(verdicts))
    plc.co[P.CO_RUN] = 1
    seen_at, push_at, writes = [], [], {}
    photo = pusher = 0
    for scan in range(P.CAM_FIRST + P.PITCH * len(verdicts) + P.CAM_TO_PUSH + 40):
        plc.scan()
        if plc.co[P.CO_PHOTO] and not photo and len(seen_at) < len(verdicts):
            seen_at.append(plc.hr[P.HR_ENC])
            writes[scan + delay_scans] = len(seen_at)
        if plc.co[P.CO_PUSHER] and not pusher:
            push_at.append(plc.hr[P.HR_ENC])
        photo, pusher = plc.co[P.CO_PHOTO], plc.co[P.CO_PUSHER]
        if scan in writes:
            pid = writes[scan]
            ng = verdicts[pid - 1]
            plc.hr[P.HR_PID] = pid
            plc.hr[P.HR_RESULT] = P.RESULT_NG if ng else P.RESULT_OK
            plc.co[P.CO_REJECT_NG] = int(ng)
            plc.co[P.CO_VALID] = 1
    ng_seen = [e for e, ng in zip(seen_at, verdicts) if ng]
    assert len(push_at) == len(ng_seen)
    return [p - s for p, s in zip(push_at, ng_seen)]


@pytest.mark.parametrize("delay_ms", [0, 40, 140, 450, 490])      # one bottle every 500 ms
def test_push_position_does_not_depend_on_vision_delay(delay_ms):
    distance = drive([False, True, True, False, True], delay_ms // 10)
    assert distance == [P.CAM_TO_PUSH] * 3


# ---- unusual results ----

class Line:
    """The PLC plus a hand-operated vision client."""

    def __init__(self, products: int, enc: int = 0, last_pid: int = 0) -> None:
        self.plc = P.PlcLogic(max_products=products)
        self.plc.enc, self.plc.last_pid = enc, last_pid
        self.plc.co[P.CO_RUN] = 1

    def scans(self, n: int) -> None:
        for _ in range(n):
            self.plc.scan()

    def until_product(self, count: int) -> int:
        """Run until `count` products have passed the photo sensor; returns the id of the newest one."""
        while self.plc.arrived < count:
            self.plc.scan()
        return self.plc.hr[P.HR_CAM_PID]

    def send(self, pid: int, result: int, reject: int | None = None) -> None:
        self.plc.hr[P.HR_PID], self.plc.hr[P.HR_RESULT] = pid, result
        self.plc.co[P.CO_REJECT_NG] = int(result == P.RESULT_NG) if reject is None else reject
        self.plc.co[P.CO_VALID] = 1
        self.plc.scan()
        assert self.plc.co[P.CO_VALID] == 0, "the PLC always clears the strobe"

    def counts(self) -> dict[str, int]:
        hr = self.plc.hr
        assert hr[P.HR_TOTAL] == hr[P.HR_OK] + hr[P.HR_NG] and hr[P.HR_FIRE] == hr[P.HR_NG]
        return {"ok": hr[P.HR_OK], "ng": hr[P.HR_NG], "no_result": hr[P.HR_NO_RESULT],
                "late": hr[P.HR_LATE], "ignored": hr[P.HR_IGNORED]}

    def push_distances(self) -> list[int]:
        seen = dict(self.plc.sensor_log)
        return [(enc - seen[pid]) & 0xFFFF for pid, enc in self.plc.fire_log]


def test_no_result_is_pushed_and_counted_separately():
    line = Line(2)
    line.send(line.until_product(1), P.RESULT_OK)
    line.until_product(2)                                 # nothing is ever sent for product 2
    line.scans(P.CAM_TO_PUSH + 5)
    assert line.counts() == {"ok": 1, "ng": 1, "no_result": 1, "late": 0, "ignored": 0}
    assert [pid for pid, _ in line.plc.fire_log] == [2] and line.push_distances() == [P.CAM_TO_PUSH]


@pytest.mark.parametrize("result", [P.RESULT_OK, P.RESULT_NG])
def test_result_after_the_pusher_is_ignored(result):
    line = Line(1)
    pid = line.until_product(1)
    line.scans(P.CAM_TO_PUSH)                             # pushed as "no result" in the last of these scans
    assert line.counts()["no_result"] == 1
    line.send(pid, result)
    line.scans(P.CAM_TO_PUSH)
    assert line.counts() == {"ok": 0, "ng": 1, "no_result": 1, "late": 1, "ignored": 0}
    assert line.plc.hr[P.HR_ACK] == 0, "a late result is not acknowledged"


def test_last_moment_result_still_counts():
    line = Line(1)
    pid = line.until_product(1)
    line.scans(P.CAM_TO_PUSH - 1)
    line.send(pid, P.RESULT_OK)                           # read in the same scan in which the product reaches the pusher
    assert line.counts() == {"ok": 1, "ng": 0, "no_result": 0, "late": 0, "ignored": 0}


@pytest.mark.parametrize("wait", [0, P.CAM_TO_PUSH + 5])  # repeated while on the belt / after the pusher
def test_repeated_result_keeps_the_first(wait):
    line = Line(1)
    pid = line.until_product(1)
    line.send(pid, P.RESULT_NG)
    line.scans(wait)
    line.plc.hr[P.HR_ACK] = 0
    line.send(pid, P.RESULT_OK)
    assert line.plc.hr[P.HR_ACK] == pid, "acknowledged again: the client may have missed the first ack"
    line.scans(P.CAM_TO_PUSH + 5)
    assert line.counts() == {"ok": 0, "ng": 1, "no_result": 0, "late": 0, "ignored": 1}


def test_unknown_id_touches_no_product():
    line = Line(1)
    pid = line.until_product(1)
    line.send(pid + 7, P.RESULT_NG)
    assert line.plc.hr[P.HR_ACK] == 0
    line.send(pid, P.RESULT_OK)
    line.scans(P.CAM_TO_PUSH + 5)
    assert line.counts() == {"ok": 1, "ng": 0, "no_result": 0, "late": 0, "ignored": 1}


def test_message_without_a_verdict_is_not_ok():
    line = Line(1)
    line.send(line.until_product(1), 0)                   # 0 = none / pending
    assert line.plc.hr[P.HR_ACK] == 0
    line.scans(P.CAM_TO_PUSH + 5)
    assert line.counts() == {"ok": 0, "ng": 1, "no_result": 1, "late": 0, "ignored": 1}


def test_conveyor_stop_does_not_move_the_push():
    line = Line(2)
    first = line.until_product(1)
    line.scans(20)
    line.plc.co[P.CO_RUN] = 0
    line.scans(500)                                       # 5 s stop, longer than the camera-to-pusher travel time
    line.send(first, P.RESULT_NG)                         # the result arrives while the belt stands still
    line.scans(100)
    assert line.counts()["ng"] == 0, "nothing is pushed while the belt stands still"
    line.plc.co[P.CO_RUN] = 1
    line.send(line.until_product(2), P.RESULT_NG)
    line.scans(P.CAM_TO_PUSH + 5)
    assert line.push_distances() == [P.CAM_TO_PUSH] * 2


def test_16_bit_wrap_of_encoder_and_product_id():
    line = Line(6, enc=65536 - 180, last_pid=65532)
    ids = []
    for i in range(1, 7):
        ids.append(line.until_product(i))
        line.scans(14)
        line.send(ids[-1], P.RESULT_NG)
        assert line.plc.hr[P.HR_ACK] == ids[-1]
    line.scans(P.CAM_TO_PUSH + 5)
    assert ids == [65533, 65534, 65535, 1, 2, 3], "0 is never a product id"
    assert [pid for pid, _ in line.plc.fire_log] == ids
    encs = [enc for _, enc in line.plc.sensor_log]
    assert encs[0] > 65000 and encs[-1] < 1000, "the encoder wrapped during the test"
    assert line.push_distances() == [P.CAM_TO_PUSH] * 6


def test_reset_drops_old_products_and_results():
    line = Line(9)
    old = line.until_product(3)
    line.plc.hr[P.HR_PID], line.plc.hr[P.HR_RESULT] = old, P.RESULT_NG
    line.plc.co[P.CO_VALID] = line.plc.co[P.CO_RESET] = 1 # reset in the same scan as a waiting result
    line.plc.scan()
    assert line.plc.co[P.CO_RESET] == 0 and line.plc.co[P.CO_VALID] == 0
    assert not line.plc.queue and line.plc.hr[P.HR_ACK] == line.plc.hr[P.HR_CAM_PID] == 0
    line.send(old, P.RESULT_NG)                           # a result still on its way: no such product any more
    assert line.counts() == {"ok": 0, "ng": 0, "no_result": 0, "late": 0, "ignored": 1}
    assert line.until_product(1) == 1, "ids start again at 1"
    line.send(1, P.RESULT_NG)
    line.scans(P.CAM_TO_PUSH)
    assert line.push_distances() == [P.CAM_TO_PUSH]


def test_old_register_addresses_are_unchanged():
    assert [P.HR_VIS_HB, P.HR_PLC_HB, P.HR_PID, P.HR_RESULT, P.HR_ENC, P.HR_OK, P.HR_NG, P.HR_TOTAL,
            P.HR_SHIFT, P.HR_ACK, P.HR_FIRE] == list(range(11))
    assert [P.CO_RUN, P.CO_REJECT_NG, P.CO_VALID, P.CO_RESET, P.CO_PHOTO, P.CO_PUSHER, P.CO_READY] == list(range(7))
    assert [P.HR_CAM_PID, P.HR_NO_RESULT, P.HR_LATE, P.HR_IGNORED] == [11, 12, 13, 14]


def test_late_result_is_only_recognised_for_a_limited_history():
    line = Line(P.HISTORY + 1)
    line.until_product(P.HISTORY + 1)
    line.scans(P.CAM_TO_PUSH)                             # all pushed as "no result"; product 1 is no longer remembered
    line.send(2, P.RESULT_OK)
    line.send(1, P.RESULT_OK)
    assert line.counts() == {"ok": 0, "ng": P.HISTORY + 1, "no_result": P.HISTORY + 1, "late": 1, "ignored": 1}


# ---- the position score used by chay_demo.py ----

def test_position_score():
    pytest.importorskip("cv2")
    from chay_demo import score_pushes

    seen = [(1, 50), (2, 100), (3, 150)]
    good = score_pushes(seen, [(1, 250), (3, 350)])
    assert good == {"at_pusher": [1, 3], "wrong_bottle": 0, "error_max_abs": 0, "error_median": 0}
    late = score_pushes(seen, [(1, 296)])                 # 46 pulses late: bottle 2 is in front of the pusher by then
    assert late == {"at_pusher": [2], "wrong_bottle": 1, "error_max_abs": 46, "error_median": 46}
    empty = score_pushes(seen, [(3, 396)])                # 46 pulses late, but there is no bottle 4: nothing is hit
    assert empty == {"at_pusher": [None], "wrong_bottle": 1, "error_max_abs": 46, "error_median": 46}
    wrap = score_pushes([(1, 65500)], [(1, 164 + 3)])
    assert wrap["error_max_abs"] == 3 and wrap["wrong_bottle"] == 0
    assert score_pushes(seen, []) == {"at_pusher": [], "wrong_bottle": 0, "error_max_abs": None, "error_median": None}
