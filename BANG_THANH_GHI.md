# Modbus TCP Register Map (`BANG_THANH_GHI.md`)

Interface specification between the **Vision Client (Python / YOLO11n)** and the **Simulated PLC Server (`plc_gia_lap.py`)**.

## Connection & Timing Parameters

| Parameter | Value | Notes |
| --- | --- | --- |
| Protocol | Modbus TCP | Implemented with `pymodbus` |
| Host / Port | `127.0.0.1:5020` | Non-privileged localhost port (no admin rights required) |
| Unit / Slave ID | `1` | Default Modbus device address |
| PLC Scan Cycle | `10 ms` (`100 Hz`) | Deterministic logic update period |
| Data Encoding | Unsigned 16-bit (`uint16`) | Range `0..65535`, big-endian network order |
| Address Convention | `0`-based PDU address | Modbus 1-based reference shown in parentheses |

## Coils (1-bit Discrete Outputs — FC 01 / FC 05 / FC 15)

| PDU Addr | Modbus Ref | Name | Direction | Description |
| --- | --- | --- | --- | --- |
| `0` | `00001` | `cmd_conveyor_run` | Vision/HMI → PLC | `1` = Conveyor running, `0` = Conveyor stopped |
| `1` | `00002` | `cmd_reject_ng` | Vision → PLC | Inspection reject command for current product (`1` = NG / reject, `0` = OK / pass) |
| `2` | `00003` | `cmd_result_valid` | Vision → PLC | Handshake strobe: set `1` after writing `hr_product_id`, `hr_vision_result`, and `cmd_reject_ng`; the PLC processes the message on its next scan and always clears the strobe. `hr_ack_product_id` tells whether the verdict was accepted |
| `3` | `00004` | `cmd_reset_counters` | HMI/Demo → PLC | Rising edge (`1`) resets all counts, encoder position, product numbering and shift register, and drops a waiting result; PLC auto-clears to `0`. Reset only with an empty conveyor and an idle vision client (see *Reset* below) |
| `4` | `00005` | `sts_photo_sensor` | PLC → Vision | Optical trigger sensor at camera station (`1` = product present under camera) |
| `5` | `00006` | `sts_pusher_active` | PLC → HMI | Reject pneumatic pusher output (`1` = extended / rejecting NG product, `0` = retracted) |
| `6` | `00007` | `sts_plc_ready` | PLC → Vision/HMI | `1` = PLC scan loop running and ready |

## Holding Registers (16-bit Words — FC 03 / FC 06 / FC 16)

| PDU Addr | Modbus Ref | Name | Direction | Range / Units | Description |
| --- | --- | --- | --- | --- | --- |
| `0` | `40001` | `hr_vision_heartbeat` | Vision → PLC | `0..65535` (wrap) | Reserved for a link watchdog. The demo client does not write it and the simulated PLC does not check it |
| `1` | `40002` | `hr_plc_heartbeat` | PLC → Vision/HMI | `0..65535` (wrap) | Incremented in every scan; a client can use it to see that the PLC program is running |
| `2` | `40003` | `hr_product_id` | Vision → PLC | `1..65535` (wrap) | ID of the product this result belongs to. Copy it from `hr_camera_product_id` at the photo-sensor edge (a client that counts sensor edges from `1` after a reset gets the same numbers) |
| `3` | `40004` | `hr_vision_result` | Vision → PLC | `0`, `1`, `2` | Verdict code: `0` = None/Pending, `1` = OK (cap OK), `2` = NG (missing/tilted cap) |
| `4` | `40005` | `hr_encoder_pos` | PLC → Vision/HMI | `0..65535` (pulses) | Conveyor encoder counter (increments while `cmd_conveyor_run = 1`) |
| `5` | `40006` | `hr_count_ok` | PLC → HMI | `0..65535` | Cumulative count of OK products that passed the inspection/reject zone |
| `6` | `40007` | `hr_count_ng` | PLC → HMI | `0..65535` | Cumulative count of products rejected by the pusher: NG verdicts **plus** products without a result (`hr_count_no_result`) |
| `7` | `40008` | `hr_count_total` | PLC → HMI | `0..65535` | Total products processed (`hr_count_ok + hr_count_ng`) |
| `8` | `40009` | `hr_shift_reg_word` | PLC → HMI | 16-bit mask | Bitmask of NG flags in the conveyor shift register (bit `0` = newest product, camera side). A product still waiting for its result shows `0` |
| `9` | `40010` | `hr_ack_product_id` | PLC → Vision | `0..65535` | Last `hr_product_id` whose verdict the PLC accepted (handshake ack). Late, unknown or empty results are not acknowledged |
| `10` | `40011` | `hr_pusher_fire_count` | PLC → HMI | `0..65535` | Total rising-edge actuations of `sts_pusher_active` (for verifying 1-to-1 NG ejection) |
| `11` | `40012` | `hr_camera_product_id` | PLC → Vision | `0..65535` | *(added)* ID the PLC gave to the newest product at the photo sensor: `1..65535`, then `1` again; `0` = no product yet |
| `12` | `40013` | `hr_count_no_result` | PLC → HMI | `0..65535` | *(added)* Products that reached the pusher without a result and were pushed as a precaution (also included in `hr_count_ng`) |
| `13` | `40014` | `hr_count_late_result` | PLC → HMI | `0..65535` | *(added)* Results that arrived after their product had already been pushed as "no result" |
| `14` | `40015` | `hr_count_ignored_result` | PLC → HMI | `0..65535` | *(added)* Other results that changed nothing: repeated, unknown ID, or no verdict in the message |

Addresses `40001`–`40011` and all coils keep their address and data type, so a client that only reads them still works. Three behaviours are new:

- Every product seen by the photo sensor is counted, also when no result was ever sent for it.
- `hr_product_id` must be the PLC's own number for the product. The old version accepted any number and added a product for it.
- `cmd_result_valid` is always cleared, also when the result is refused. Check `hr_ack_product_id`, not the strobe.

## Conveyor & Shift-Register Handshake Sequence

1. **Conveyor & Encoder:** While `cmd_conveyor_run = 1`, the PLC advances `hr_encoder_pos` at a fixed rate per `10 ms` scan cycle.
2. **Product Arrival:** When a product reaches the camera station, `sts_photo_sensor` pulses `1`. In the same scan the PLC gives the product the next ID (`hr_camera_product_id`) and puts it into the shift register with the **encoder value at the sensor** and the verdict "pending".
3. **Vision Inference & Write:** Vision runs YOLO11n on the captured frame, then writes:
   - `hr_product_id` (the ID read from `hr_camera_product_id` at the sensor edge)
   - `hr_vision_result` (`1` = OK, `2` = NG)
   - `cmd_reject_ng` (`0` = OK, `1` = NG)
   - `cmd_result_valid = 1` (strobe)
4. **PLC Match:** On the next `10 ms` scan where `cmd_result_valid = 1`, the PLC looks up `hr_product_id` in the shift register and:
   - Stores the verdict with that product. The position is **not** touched, so the time the vision side needed has no influence on where the product is pushed.
   - Updates `hr_shift_reg_word` and sets `hr_ack_product_id = hr_product_id`.
   - Clears `cmd_result_valid = 0`. The client waits for the ack before it sends the next result, so consecutive NG products (`NG, NG`) are never merged or dropped.
5. **Reject Execution & Counting:** When a product has travelled `camera_to_pusher_pulses` (200) since the photo sensor, computed as a 16-bit difference `(hr_encoder_pos - encoder_at_sensor) mod 65536`:
   - If verdict is **NG** or still **pending**, PLC energizes `sts_pusher_active = 1` for the configured pusher dwell window, increments `hr_pusher_fire_count` and `hr_count_ng`, and increments `hr_count_total`.
   - If verdict is **OK**, pusher remains `0`, and PLC increments `hr_count_ok` and `hr_count_total`.

## Unusual Results

| Situation | What the PLC does | Ack | Counter |
| --- | --- | --- | --- |
| No result when the product reaches the pusher | Pushes it like NG: an uninspected product is not a good product | – | `hr_count_no_result` (and `hr_count_ng`) |
| Result arrives after its product was pushed as "no result" | Ignores it. The PLC remembers the last 64 products; for an older one the ID counts as unknown | no | `hr_count_late_result` |
| Second result for the same product | Keeps the first verdict | yes, again (the client may have missed the first ack) | `hr_count_ignored_result` |
| `hr_product_id` matches no product | Ignores it; no other product is touched | no | `hr_count_ignored_result` |
| Strobe with neither OK (`1`) nor NG (`2` or `cmd_reject_ng`) | Ignores it; the product stays pending | no | `hr_count_ignored_result` |
| `cmd_reject_ng = 1` together with result `1` (contradiction) | NG wins | yes | – |
| Conveyor stops | Encoder and product positions stand still; results are still accepted | yes | – |
| Encoder or product ID passes `65535` | Distances are 16-bit differences; product IDs skip `0` | – | – |

**Limit:** a result is in time if the PLC reads it no later than the scan in which the product reaches the pusher (`200` pulses = 2 s at full speed). The demo client works on one product at a time, so its *average* time per product must also stay below the 0.5 s between products; otherwise it misses products and they are pushed without a result.

**Reset:** products on the conveyor are forgotten and would pass the pusher unchecked, and product IDs start again at `1`, so a result that is still on its way could match a new product with the same ID. Stop the vision client and empty the conveyor first.
