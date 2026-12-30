"""Where telemetry comes from. Each source runs in its own thread, hands every
20-byte packet to on_packet(bytes) and reports progress with
on_status(text, connected). They keep retrying until stop() is called, so
the viewer reconnects by itself when the plane comes back in range."""
from __future__ import annotations

import asyncio
import math
import threading
import time
from typing import Callable

import protocol as P

PacketCallback = Callable[[bytes], None]
StatusCallback = Callable[[str, bool], None]


class Source:
    def __init__(self, on_packet: PacketCallback, on_status: StatusCallback):
        self._on_packet = on_packet
        self._on_status = on_status
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name=type(self).__name__, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def _status(self, text: str, connected: bool = False) -> None:
        self._on_status(text, connected)

    def _run(self) -> None:
        raise NotImplementedError


# ---------------------------------------------------------------- Bluetooth
class BleSource(Source):
    """Finds the ESP32 by its service UUID or name, subscribes to the telemetry
    characteristic, and reconnects whenever the link drops."""

    SCAN_TIMEOUT_S = 5.0

    def __init__(self, on_packet, on_status, name: str = P.DEVICE_NAME, address: str | None = None):
        super().__init__(on_packet, on_status)
        self.name = name
        self.address = address

    def _run(self) -> None:
        asyncio.run(self._main())

    async def _pause(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while not self._stop.is_set() and time.monotonic() < end:
            await asyncio.sleep(0.1)

    async def _find(self):
        from bleak import BleakScanner
        if self.address:
            return await BleakScanner.find_device_by_address(self.address, timeout=self.SCAN_TIMEOUT_S)

        def matches(device, adv) -> bool:
            uuids = [u.lower() for u in (adv.service_uuids or [])]
            return P.SERVICE_UUID in uuids or (adv.local_name or device.name or "") == self.name

        return await BleakScanner.find_device_by_filter(matches, timeout=self.SCAN_TIMEOUT_S)

    async def _main(self) -> None:
        try:
            from bleak import BleakClient
            from bleak.exc import BleakError
        except ImportError:
            self._status("bleak is not installed: pip install -r requirements.txt")
            return

        target = self.address or self.name
        backoff = 1.0
        while not self._stop.is_set():
            try:
                self._status(f"Searching for {target}...")
                device = await self._find()
                if device is None:
                    continue
                label = device.name or device.address
                self._status(f"Connecting to {label}...")
                loop = asyncio.get_running_loop()
                lost = asyncio.Event()

                def on_disconnect(_client) -> None:
                    loop.call_soon_threadsafe(lost.set)

                async with BleakClient(device, disconnected_callback=on_disconnect, timeout=15) as client:
                    await client.start_notify(P.DATA_UUID, lambda _c, data: self._on_packet(bytes(data)))
                    self._status(f"Connected to {label}", True)
                    backoff = 1.0
                    while not self._stop.is_set() and not lost.is_set():
                        try:
                            await asyncio.wait_for(lost.wait(), 0.25)
                        except asyncio.TimeoutError:
                            pass
                if not self._stop.is_set():
                    self._status("Link lost - searching again (out of range?)")
            except asyncio.CancelledError:
                raise
            except (BleakError, asyncio.TimeoutError, OSError, EOFError, ValueError, KeyError) as e:
                if self._stop.is_set():
                    break
                self._status(f"Bluetooth: {e or type(e).__name__} - retrying")
                await self._pause(backoff)
                backoff = min(backoff * 2, 10.0)


async def scan(seconds: float = 6.0) -> list[tuple[str, str, int | None, bool]]:
    """Lists nearby BLE devices: (name, address, rssi, is_flight_stabilizer)."""
    from bleak import BleakScanner
    found = await BleakScanner.discover(timeout=seconds, return_adv=True)
    rows = []
    for device, adv in found.values():
        ours = P.SERVICE_UUID in [u.lower() for u in (adv.service_uuids or [])]
        rows.append((adv.local_name or device.name or "?", device.address, adv.rssi, ours))
    return sorted(rows, key=lambda r: (not r[3], -(r[2] or -999)))


# ---------------------------------------------------------------- USB serial
class SerialSource(Source):
    """Reads '$'-prefixed hex lines (SERIAL_OUTPUT = Packets in Config.h)."""

    def __init__(self, on_packet, on_status, port: str, baud: int = 115200):
        super().__init__(on_packet, on_status)
        self.port = port
        self.baud = baud

    def _run(self) -> None:
        try:
            import serial
        except ImportError:
            self._status("pyserial is not installed: pip install pyserial")
            return
        while not self._stop.is_set():
            try:
                port = serial.Serial()
                port.port, port.baudrate, port.timeout = self.port, self.baud, 0.5
                port.dtr = port.rts = False   # don't hold the ESP32 in reset
                port.open()
                with port:
                    self._status(f"Serial {self.port} open - waiting for packets")
                    seen = False
                    while not self._stop.is_set():
                        line = port.readline().strip()
                        if not line.startswith(b"$"):
                            continue
                        try:
                            self._on_packet(bytes.fromhex(line[1:].decode("ascii")))
                        except (ValueError, UnicodeDecodeError):
                            continue
                        if not seen:
                            seen = True
                            self._status(f"Serial {self.port}", True)
            except (OSError, serial.SerialException) as e:
                self._status(f"Serial {self.port}: {e} - retrying")
                self._stop.wait(1.0)


# ---------------------------------------------------------------- demo
class DemoSource(Source):
    """Made-up motion, to check the viewer works before any hardware exists."""

    RATE_HZ = 50

    def _run(self) -> None:
        self._status("Demo data (no hardware)", True)
        start = time.monotonic()
        seq = 0
        n = 0
        dt = 1.0 / self.RATE_HZ
        while not self._stop.is_set():
            t = time.monotonic() - start
            roll, droll = 40 * math.sin(0.6 * t), 24 * math.cos(0.6 * t)
            pitch, dpitch = 15 * math.sin(0.37 * t + 1.0), 5.55 * math.cos(0.37 * t + 1.0)
            yaw, dyaw = (25 * t) % 360 - 180, 25.0
            q = P.euler_deg_to_quat(roll, pitch, yaw)
            rates = _body_rates(roll, pitch, droll, dpitch, dyaw)
            ms = int(t * 1000)
            flags = P.FLAG_IMU_READY
            self._on_packet(P.encode_attitude(seq, ms, q, rates, flags, P.MODE_SENSOR_ONLY))
            seq += 1
            if n % 5 == 0:
                down = _down_vector(roll, pitch)
                accel = tuple(-c + 0.01 * math.sin(7 * t + i) for i, c in enumerate(down))
                self._on_packet(P.encode_control(seq, ms, accel, 31.0 + 0.2 * math.sin(0.05 * t)))
                seq += 1
            if n % self.RATE_HZ == 0:
                self._on_packet(P.encode_health(seq, ms, ms, 640, 410, 0, 0, 1, 200))
                seq += 1
            n += 1
            self._stop.wait(max(0.0, start + n * dt - time.monotonic()))


def _down_vector(roll_deg: float, pitch_deg: float) -> tuple[float, float, float]:
    r, p = math.radians(roll_deg), math.radians(pitch_deg)
    return (-math.sin(p), math.sin(r) * math.cos(p), math.cos(r) * math.cos(p))


def _body_rates(roll, pitch, droll, dpitch, dyaw) -> tuple[float, float, float]:
    """Body rates (deg/s) from roll, pitch and the rates of roll, pitch, yaw."""
    r, p = math.radians(roll), math.radians(pitch)
    return (droll - dyaw * math.sin(p),
            dpitch * math.cos(r) + dyaw * math.cos(p) * math.sin(r),
            -dpitch * math.sin(r) + dyaw * math.cos(p) * math.cos(r))
