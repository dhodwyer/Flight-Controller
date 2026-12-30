#!/usr/bin/env python3
"""Live 3D view of the flight stabilizer's orientation over Bluetooth LE.

  python visualizer.py                  find "FlightStab" and connect
  python visualizer.py --scan           list nearby Bluetooth devices
  python visualizer.py --address XX     connect to one device (address or macOS UUID)
  python visualizer.py --serial COM5    read over USB instead (SERIAL_OUTPUT = Packets)
  python visualizer.py --demo           made-up motion, no hardware needed
  python visualizer.py --text           numbers in the terminal, no window
  python visualizer.py --record f.csv   also save every attitude update
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import protocol as P  # noqa: E402
from sources import BleSource, DemoSource, SerialSource, scan  # noqa: E402
from state import TelemetryState  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--address", help="BLE address (Windows/Linux) or device UUID (macOS)")
    src.add_argument("--serial", metavar="PORT", help="serial port, e.g. COM5 or /dev/ttyUSB0")
    src.add_argument("--demo", action="store_true", help="show made-up motion")
    src.add_argument("--scan", action="store_true", help="list nearby BLE devices and exit")
    ap.add_argument("--name", default=P.DEVICE_NAME, help=f"BLE name to look for (default {P.DEVICE_NAME})")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--text", action="store_true", help="print to the terminal instead of a window")
    ap.add_argument("--record", metavar="FILE.csv", help="save attitude updates to a CSV file")
    ap.add_argument("--screenshot", metavar="FILE.png", help=argparse.SUPPRESS)
    ap.add_argument("--seconds", type=float, default=4.0, help=argparse.SUPPRESS)
    return ap.parse_args()


def run_scan() -> None:
    print("Scanning for 6 s...")
    try:
        rows = asyncio.run(scan())
    except Exception as e:   # noqa: BLE001 - report any Bluetooth problem plainly
        print(f"Bluetooth scan failed: {e}")
        return
    if not rows:
        print("Nothing found. Is Bluetooth on?")
    for name, address, rssi, ours in rows:
        print(f"{'>>' if ours else '  '} {name:24} {address:40} {rssi if rssi is not None else '':>5} dBm"
              + ("   <- flight stabilizer" if ours else ""))


def run_text(state: TelemetryState) -> None:
    print("Ctrl+C to stop")
    while True:
        time.sleep(0.2)
        with state.lock:
            att, status = state.attitude, state.status
        line = f"{status[:38]:38} | {state.packet_rate():5.1f}/s {state.loss_percent():4.1f}% lost"
        if att and att.valid:
            r, p, y = att.euler_deg()
            pr, qr, rr = att.rates_dps
            line += f" | roll {r:+7.1f} pitch {p:+6.1f} heading {y:+7.1f} | rates {pr:+7.1f} {qr:+7.1f} {rr:+7.1f}"
        elif att:
            line += " | IMU " + ("calibrating - keep still" if att.flags & P.FLAG_CALIBRATING else "offline")
        print("\r" + line[:150].ljust(150), end="", flush=True)


def main() -> int:
    args = parse_args()
    if args.scan:
        run_scan()
        return 0

    state = TelemetryState(args.record)
    if args.demo:
        source = DemoSource(state.on_packet, state.on_status)
    elif args.serial:
        source = SerialSource(state.on_packet, state.on_status, args.serial, args.baud)
    else:
        source = BleSource(state.on_packet, state.on_status, args.name, args.address)

    if not args.text and not args.screenshot:
        import matplotlib
        if matplotlib.get_backend().lower() == "agg":
            print("No window system available here. Run with --text to see numbers in the terminal.")
            return 1

    source.start()
    try:
        if args.text:
            run_text(state)
        else:
            if args.screenshot:
                import matplotlib
                matplotlib.use("Agg")
            from display import Viewer
            viewer = Viewer(state, "Flight stabilizer - orientation")
            if args.screenshot:
                viewer.save(args.screenshot, args.seconds)
            else:
                viewer.run()
    except KeyboardInterrupt:
        pass
    finally:
        source.stop()
        state.close()
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
