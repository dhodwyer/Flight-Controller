"""Latest telemetry, short history for the plots, link statistics and the
optional CSV recording. Written by the source thread, read by the display."""
from __future__ import annotations

import csv
import threading
import time
from collections import deque

import protocol as P


class TelemetryState:
    HISTORY_S = 20.0

    def __init__(self, record_path: str | None = None):
        self.lock = threading.Lock()
        self.status = "Starting"
        self.connected = False
        self.attitude: P.AttitudePacket | None = None
        self.control: P.ControlPacket | None = None
        self.health: P.HealthPacket | None = None
        self.last_rx: float | None = None
        self.yaw_zero = 0.0
        self.received = 0
        self.lost = 0
        self.bad = 0
        self._last_seq: int | None = None
        self._arrivals: deque[float] = deque()
        n = int(self.HISTORY_S * 60)
        self.att_hist: deque[tuple] = deque(maxlen=n)   # t, roll, pitch, yaw, p, q, r
        self.ctl_hist: deque[tuple] = deque(maxlen=n)   # t, ax, ay, az, |a|, surf r/p/y, stick r/p/y
        self.t0 = time.monotonic()
        self._csv_file = open(record_path, "w", newline="") if record_path else None
        self._csv = csv.writer(self._csv_file) if self._csv_file else None
        if self._csv:
            self._csv.writerow(["host_s", "device_ms", "seq", "roll", "pitch", "yaw", "p_dps", "q_dps",
                                "r_dps", "qw", "qx", "qy", "qz", "flags", "mode", "ax_g", "ay_g", "az_g",
                                "temp_c", "surf_roll", "surf_pitch", "surf_yaw"])

    # ------------------------------------------------ called by the source thread
    def on_status(self, text: str, connected: bool) -> None:
        with self.lock:
            self.status = text
            self.connected = connected
            if not connected:
                self._last_seq = None   # don't count the gap while disconnected as loss

    def on_packet(self, data: bytes) -> None:
        try:
            pkt = P.decode(data)
        except ValueError:
            with self.lock:
                self.bad += 1
            return
        now = time.monotonic()
        t = now - self.t0
        with self.lock:
            self.received += 1
            self.last_rx = now
            if self._last_seq is not None:
                gap = (pkt.seq - self._last_seq - 1) % 256
                if gap < 128:           # a bigger jump is a restart, not loss
                    self.lost += gap
            self._last_seq = pkt.seq

            if isinstance(pkt, P.AttitudePacket):
                self.attitude = pkt
                self._arrivals.append(now)
                while self._arrivals and now - self._arrivals[0] > 2.0:
                    self._arrivals.popleft()
                if pkt.valid:
                    roll, pitch, yaw = pkt.euler_deg()
                    self.att_hist.append((t, roll, pitch, yaw, *pkt.rates_dps))
                    self._record(now, pkt, roll, pitch, yaw)
            elif isinstance(pkt, P.ControlPacket):
                self.control = pkt
                ax, ay, az = pkt.accel_g
                self.ctl_hist.append((t, ax, ay, az, (ax * ax + ay * ay + az * az) ** 0.5,
                                      *pkt.surfaces, *pkt.sticks))
            else:
                if self.health and pkt.uptime_ms + 2000 < self.health.uptime_ms:
                    self.att_hist.clear()   # the board restarted
                    self.ctl_hist.clear()
                self.health = pkt

    def _record(self, now, pkt, roll, pitch, yaw) -> None:
        if not self._csv:
            return
        c = self.control
        extra = [*c.accel_g, c.temp_c, *c.surfaces] if c else [""] * 7
        self._csv.writerow([f"{now - self.t0:.4f}", pkt.time_ms, pkt.seq, f"{roll:.2f}", f"{pitch:.2f}",
                            f"{yaw:.2f}", *pkt.rates_dps, *(f"{v:.5f}" for v in pkt.quat), pkt.flags,
                            pkt.mode, *extra])

    # ------------------------------------------------ called by the display
    def packet_rate(self) -> float:
        with self.lock:
            if len(self._arrivals) < 2:
                return 0.0
            span = self._arrivals[-1] - self._arrivals[0]
            return (len(self._arrivals) - 1) / span if span > 0 else 0.0

    def loss_percent(self) -> float:
        with self.lock:
            total = self.received + self.lost
            return 100.0 * self.lost / total if total else 0.0

    def age(self) -> float | None:
        with self.lock:
            return None if self.last_rx is None else time.monotonic() - self.last_rx

    def zero_heading(self) -> None:
        with self.lock:
            if self.attitude and self.attitude.valid:
                self.yaw_zero = self.attitude.euler_deg()[2]

    def clear(self) -> None:
        with self.lock:
            self.att_hist.clear()
            self.ctl_hist.clear()
            self.received = self.lost = 0

    def close(self) -> None:
        if self._csv_file:
            self._csv_file.close()
