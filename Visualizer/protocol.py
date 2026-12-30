"""Telemetry packet format. Must match FlightStabilizer/TelemetryProtocol.h.

Every packet is 20 bytes, little-endian:
  [0] type  [1] sequence (wraps at 256)  [2-3] time in ms (wraps at 65536)
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass

SERVICE_UUID = "6f1d0001-7c3a-4b8e-9f2a-5e0c1b2a3d4f"
DATA_UUID = "6f1d0002-7c3a-4b8e-9f2a-5e0c1b2a3d4f"
DEVICE_NAME = "FlightStab"

PACKET_SIZE = 20
PROTOCOL_VERSION = 1
ATTITUDE, CONTROL, HEALTH = 1, 2, 3

FLAG_IMU_READY = 1 << 0
FLAG_CALIBRATING = 1 << 1
FLAG_FLIGHT_CONTROL = 1 << 2
FLAG_ARMED = 1 << 3
FLAG_RC_LINK = 1 << 4
FLAG_THROTTLE_VALID = 1 << 5
FLAG_CAL_RESTORED = 1 << 6
FLAG_HARDWARE_FAULT = 1 << 7

MODE_SENSOR_ONLY = 0x0F
MODE_NAMES = {0: "Manual", 1: "Rate", 2: "Angle", 3: "FAILSAFE", 4: "Neutral",
              MODE_SENSOR_ONLY: "Sensor only"}
SWITCH_NAMES = {0: "Manual", 1: "Rate", 2: "Angle"}
RESET_NAMES = {0: "unknown", 1: "power on", 2: "software", 3: "CRASH", 4: "WATCHDOG",
               5: "BROWNOUT", 6: "CONTROL LOOP STALLED", 7: "deep sleep", 8: "reset pin"}

_ATTITUDE = struct.Struct("<BBH4h3hBB")
_CONTROL = struct.Struct("<BBH3hh3b3bBB")
_HEALTH = struct.Struct("<BBHIHHHHBBH")
assert _ATTITUDE.size == _CONTROL.size == _HEALTH.size == PACKET_SIZE


@dataclass
class AttitudePacket:
    seq: int
    time_ms: int
    quat: tuple[float, float, float, float]   # w, x, y, z: aircraft -> north/east/down
    rates_dps: tuple[float, float, float]     # roll, pitch, yaw rate
    flags: int
    mode: int          # active mode, see MODE_NAMES
    switch: int        # mode switch position, see SWITCH_NAMES

    @property
    def valid(self) -> bool:
        """False before the IMU has produced an attitude."""
        n = sum(c * c for c in self.quat)
        return bool(self.flags & FLAG_IMU_READY) and 0.9 < n < 1.1

    def euler_deg(self) -> tuple[float, float, float]:
        return quat_to_euler_deg(*self.quat)


@dataclass
class ControlPacket:
    seq: int
    time_ms: int
    accel_g: tuple[float, float, float]
    temp_c: float
    surfaces: tuple[float, float, float]      # -1..1, roll pitch yaw
    sticks: tuple[float, float, float]        # -1..1, roll pitch yaw
    throttle: float | None                    # 0..1, None = no signal


@dataclass
class HealthPacket:
    seq: int
    time_ms: int
    uptime_ms: int
    loop_max_us: int
    loop_avg_us: int
    late_passes: int
    imu_errors: int
    reset_reason: int
    protocol: int
    loop_hz: int


def decode(data: bytes):
    """Returns an AttitudePacket, ControlPacket or HealthPacket.
    Raises ValueError for anything malformed."""
    if len(data) != PACKET_SIZE:
        raise ValueError(f"packet is {len(data)} bytes, expected {PACKET_SIZE}")
    kind = data[0]
    if kind == ATTITUDE:
        t, seq, ms, qw, qx, qy, qz, p, q, r, flags, modes = _ATTITUDE.unpack(data)
        return AttitudePacket(seq, ms, (qw / 32767, qx / 32767, qy / 32767, qz / 32767),
                              (p / 10, q / 10, r / 10), flags, modes & 0x0F, modes >> 4)
    if kind == CONTROL:
        t, seq, ms, ax, ay, az, temp, sr, sp, sy, cr, cp, cy, thr, _ = _CONTROL.unpack(data)
        return ControlPacket(seq, ms, (ax / 1000, ay / 1000, az / 1000), temp / 100,
                             (sr / 100, sp / 100, sy / 100), (cr / 100, cp / 100, cy / 100),
                             None if thr == 255 else thr / 100)
    if kind == HEALTH:
        t, seq, ms, up, lmax, lavg, late, errs, reason, proto, hz = _HEALTH.unpack(data)
        return HealthPacket(seq, ms, up, lmax, lavg, late, errs, reason, proto, hz)
    raise ValueError(f"unknown packet type {kind}")


def quat_to_euler_deg(w: float, x: float, y: float, z: float) -> tuple[float, float, float]:
    """Roll, pitch, yaw in degrees (aerospace order: yaw, then pitch, then roll)."""
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - x * z))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def euler_deg_to_quat(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    r, p, y = (math.radians(a) / 2 for a in (roll, pitch, yaw))
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)


# ---------------------------------------------------------------- encoders
# The ESP32 does the real encoding. These exist for --demo and the tests.

def _sat(v: float, scale: float, lo: int, hi: int) -> int:
    if not math.isfinite(v):
        return 0
    return max(lo, min(hi, round(v * scale)))


def encode_attitude(seq, time_ms, quat, rates_dps, flags, mode, switch=0) -> bytes:
    return _ATTITUDE.pack(ATTITUDE, seq & 0xFF, time_ms & 0xFFFF,
                          *(_sat(c, 32767, -32767, 32767) for c in quat),
                          *(_sat(c, 10, -32767, 32767) for c in rates_dps),
                          flags & 0xFF, (mode & 0x0F) | ((switch & 0x0F) << 4))


def encode_control(seq, time_ms, accel_g, temp_c, surfaces=(0, 0, 0), sticks=(0, 0, 0),
                   throttle=None) -> bytes:
    return _CONTROL.pack(CONTROL, seq & 0xFF, time_ms & 0xFFFF,
                         *(_sat(c, 1000, -32767, 32767) for c in accel_g),
                         _sat(temp_c, 100, -32767, 32767),
                         *(_sat(c, 100, -127, 127) for c in surfaces),
                         *(_sat(c, 100, -127, 127) for c in sticks),
                         255 if throttle is None else _sat(throttle, 100, 0, 100), 0)


def encode_health(seq, time_ms, uptime_ms, loop_max_us, loop_avg_us, late, errors, reason,
                  loop_hz) -> bytes:
    return _HEALTH.pack(HEALTH, seq & 0xFF, time_ms & 0xFFFF, uptime_ms & 0xFFFFFFFF,
                        min(loop_max_us, 65535), min(loop_avg_us, 65535), min(late, 65535),
                        min(errors, 65535), reason, PROTOCOL_VERSION, loop_hz)
