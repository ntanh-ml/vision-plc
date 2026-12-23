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
| `2` | `00003` | `cmd_result_valid` | Vision → PLC | Handshake strobe: set `1` after writing `hr_product_id`, `hr_vision_result`, and `cmd_reject_ng`; PLC latches verdict and updates `hr_ack_product_id` |
| `3` | `00004` | `cmd_reset_counters` | HMI/Demo → PLC | Rising edge (`1`) resets OK/NG counts, encoder position, and shift register; PLC auto-clears to `0` |
| `4` | `00005` | `sts_photo_sensor` | PLC → Vision | Optical trigger sensor at camera station (`1` = product present under camera) |
| `5` | `00006` | `sts_pusher_active` | PLC → HMI | Reject pneumatic pusher output (`1` = extended / rejecting NG product, `0` = retracted) |
| `6` | `00007` | `sts_plc_ready` | PLC → Vision/HMI | `1` = PLC scan loop running and ready |

## Holding Registers (16-bit Words — FC 03 / FC 06 / FC 16)

| PDU Addr | Modbus Ref | Name | Direction | Range / Units | Description |
| --- | --- | --- | --- | --- | --- |
| `0` | `40001` | `hr_vision_heartbeat` | Vision → PLC | `0..65535` (wrap) | Incremented periodically by Vision client for link watchdog |
| `1` | `40002` | `hr_plc_heartbeat` | PLC → Vision/HMI | `0..65535` (wrap) | Incremented by PLC scan loop for link watchdog |
| `2` | `40003` | `hr_product_id` | Vision → PLC | `1..65535` (wrap) | Monotonic sequence ID of the product just inspected at camera station |
| `3` | `40004` | `hr_vision_result` | Vision → PLC | `0`, `1`, `2` | Verdict code: `0` = None/Pending, `1` = OK (cap OK), `2` = NG (missing/tilted cap) |
| `4` | `40005` | `hr_encoder_pos` | PLC → Vision/HMI | `0..65535` (pulses) | Conveyor encoder counter (increments while `cmd_conveyor_run = 1`) |
| `5` | `40006` | `hr_count_ok` | PLC → HMI | `0..65535` | Cumulative count of OK products that passed the inspection/reject zone |
| `6` | `40007` | `hr_count_ng` | PLC → HMI | `0..65535` | Cumulative count of NG products rejected by the pusher |
| `7` | `40008` | `hr_count_total` | PLC → HMI | `0..65535` | Total products processed (`hr_count_ok + hr_count_ng`) |
| `8` | `40009` | `hr_shift_reg_word` | PLC → HMI | 16-bit mask | Bitmask of NG flags in the conveyor shift register (bit `0` = camera slot, bit `N-1` = pusher slot) |
| `9` | `40010` | `hr_ack_product_id` | PLC → Vision | `0..65535` | Last `hr_product_id` latched by PLC into the shift register (handshake ack) |
| `10` | `40011` | `hr_pusher_fire_count` | PLC → HMI | `0..65535` | Total rising-edge actuations of `sts_pusher_active` (for verifying 1-to-1 NG ejection) |

## Conveyor & Shift-Register Handshake Sequence

1. **Conveyor & Encoder:** While `cmd_conveyor_run = 1`, the PLC advances `hr_encoder_pos` at a fixed rate per `10 ms` scan cycle.
2. **Product Arrival:** When a product reaches the camera station, `sts_photo_sensor` pulses `1`.
3. **Vision Inference & Write:** Vision runs YOLO11n on the captured frame, then writes:
   - `hr_product_id` (new sequence ID)
   - `hr_vision_result` (`1` = OK, `2` = NG)
   - `cmd_reject_ng` (`0` = OK, `1` = NG)
   - `cmd_result_valid = 1` (strobe)
4. **PLC Latch & Shift Register:** On the next `10 ms` scan where `cmd_result_valid = 1` and `hr_product_id != hr_ack_product_id`, the PLC:
   - Enqueues the product's verdict and target reject encoder position (`current_encoder + camera_to_pusher_pulses`) into the shift register.
   - Updates `hr_shift_reg_word` and sets `hr_ack_product_id = hr_product_id`.
   - Clears `cmd_result_valid = 0` (or Vision clears after observing `hr_ack_product_id == hr_product_id`), guaranteeing consecutive NG products (`NG, NG`) are never merged or dropped.
5. **Reject Execution & Counting:** When `hr_encoder_pos` reaches a queued product's pusher position:
   - If verdict is **NG**, PLC energizes `sts_pusher_active = 1` for the configured pusher dwell window, increments `hr_pusher_fire_count` and `hr_count_ng`, and increments `hr_count_total`.
   - If verdict is **OK**, pusher remains `0`, and PLC increments `hr_count_ok` and `hr_count_total`.
