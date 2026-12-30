"""The window: a 3D aircraft that follows the sensor's orientation, plots of
angles, gyro rates and accelerometer (or control surfaces), and a status
panel. Keys: z = set current heading as forward, c = clear plots, q = quit."""
from __future__ import annotations

import math
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import protocol as P
from state import TelemetryState

# Aircraft model in aircraft axes: x = nose, y = right wing, z = down.
# Red left wing, green right wing (like navigation lights), orange fin on top.
MODEL = [
    ("#d62728", [(0.14, 0, 0), (0.06, -1.0, 0), (-0.14, -1.0, 0), (-0.2, 0, 0)]),
    ("#2ca02c", [(0.14, 0, 0), (0.06, 1.0, 0), (-0.14, 1.0, 0), (-0.2, 0, 0)]),
    ("#8c8c8c", [(0.95, 0, 0), (0.6, 0, -0.12), (-0.95, 0, -0.04), (-0.95, 0, 0.04), (0.6, 0, 0.12)]),
    ("#a6a6a6", [(0.95, 0, 0), (0.6, -0.11, 0), (-0.95, -0.04, 0), (-0.95, 0.04, 0), (0.6, 0.11, 0)]),
    ("#1f77b4", [(-0.72, -0.38, 0), (-0.72, 0.38, 0), (-0.95, 0.38, 0), (-0.95, -0.38, 0)]),
    ("#ff7f0e", [(-0.68, 0, -0.02), (-0.9, 0, -0.38), (-1.0, 0, -0.38), (-0.97, 0, 0)]),
]
# North/east/down -> plot axes (x forward, y left, z up). A proper rotation.
NED_TO_PLOT = np.diag([1.0, -1.0, -1.0])
GOOD, BAD, WARN, DIM = "#2ca02c", "#d62728", "#e08a00", "#888888"


def rotation(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def yaw_rotation(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def wrap180(a: float) -> float:
    return (a + 180) % 360 - 180


class Viewer:
    FPS = 25

    def __init__(self, state: TelemetryState, title: str):
        self.state = state
        self.fig = plt.figure(figsize=(13, 7.5))
        self.fig.canvas.manager.set_window_title(title)
        grid = self.fig.add_gridspec(3, 2, width_ratios=[1.15, 1], height_ratios=[1, 1, 1],
                                     left=0.02, right=0.97, top=0.95, bottom=0.07, wspace=0.12, hspace=0.35)
        self.ax3d = self.fig.add_subplot(grid[0:2, 0], projection="3d")
        self.ax_text = self.fig.add_subplot(grid[2, 0])
        self.ax_ang = self.fig.add_subplot(grid[0, 1])
        self.ax_rate = self.fig.add_subplot(grid[1, 1], sharex=self.ax_ang)
        self.ax_low = self.fig.add_subplot(grid[2, 1], sharex=self.ax_ang)
        self._setup_3d()
        self._setup_plots()
        self.ax_text.axis("off")
        self.text = self.ax_text.text(0.0, 1.0, "", va="top", ha="left", family="monospace", fontsize=9,
                                      transform=self.ax_text.transAxes)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.anim = None

    # ------------------------------------------------ layout
    def _setup_3d(self) -> None:
        ax = self.ax3d
        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-1.1, 1.1)
        ax.set_zlim(-1.1, 1.1)
        ax.set_box_aspect((1, 1, 1), zoom=1.35)
        ax.set_axis_off()
        self._reset_view()
        g = np.linspace(-1.1, 1.1, 5)
        for v in g:
            ax.plot([v, v], [-1.1, 1.1], [-1.05, -1.05], color="#cccccc", lw=0.6)
            ax.plot([-1.1, 1.1], [v, v], [-1.05, -1.05], color="#cccccc", lw=0.6)
        ax.quiver(0, 0, -1.05, 1.0, 0, 0, color="#555555", arrow_length_ratio=0.12, lw=1.2)
        ax.text(1.12, 0, -1.05, "forward", color="#555555", fontsize=8)
        self.polys = Poly3DCollection([np.zeros((len(v), 3)) for _, v in MODEL],
                                      facecolors=[c for c, _ in MODEL], edgecolors="#222222",
                                      linewidths=0.8, alpha=0.95)
        self.shadow = Poly3DCollection([np.zeros((len(v), 3)) for _, v in MODEL],
                                       facecolors="#bbbbbb", edgecolors="none", alpha=0.45)
        ax.add_collection3d(self.shadow)
        ax.add_collection3d(self.polys)
        self.title3d = ax.set_title("waiting for data", fontsize=12, family="monospace")
        self.body = [np.array(v, dtype=float) for _, v in MODEL]
        self._R = NED_TO_PLOT.copy()

    def _setup_plots(self) -> None:
        def lines(ax, labels, colors, ylabel):
            ax.grid(True, alpha=0.3)
            ax.set_ylabel(ylabel, fontsize=9)
            ax.tick_params(labelsize=8)
            made = [ax.plot([], [], color=c, lw=1.3, label=l)[0] for l, c in zip(labels, colors)]
            ax.legend(loc="upper left", fontsize=8, ncol=len(labels), framealpha=0.6)
            return made

        rgb = ["#d62728", "#2ca02c", "#1f77b4"]
        self.ang_lines = lines(self.ax_ang, ["roll", "pitch"], rgb[:2], "roll, pitch (deg)")
        self.ax_head = self.ax_ang.twinx()
        self.ax_head.set_ylim(-180, 180)
        self.ax_head.set_yticks([-180, -90, 0, 90, 180])
        self.ax_head.tick_params(labelsize=8, colors=rgb[2])
        self.ax_head.set_ylabel("heading (deg)", fontsize=9, color=rgb[2])
        self.ang_lines.append(self.ax_head.plot([], [], color=rgb[2], lw=1.0, ls="--")[0])
        self.ax_ang.set_title("Orientation  (heading: dashed, right axis; drifts slowly - no compass)", fontsize=10)
        self.rate_lines = lines(self.ax_rate, ["roll rate", "pitch rate", "yaw rate"], rgb, "gyro (deg/s)")
        self.ax_rate.set_title("Gyro (bias removed)", fontsize=10)
        self.low_lines = lines(self.ax_low, ["x", "y", "z", "|a|"], rgb + ["#444444"], "accel (g)")
        self.ax_low.set_title("Accelerometer", fontsize=10)
        self.ax_low.set_xlabel("seconds", fontsize=9)
        self.low_is_surfaces = False

    def _show_surfaces(self, on: bool) -> None:
        if on == self.low_is_surfaces:
            return
        self.low_is_surfaces = on
        labels = ["roll cmd", "pitch cmd", "yaw cmd", ""] if on else ["x", "y", "z", "|a|"]
        for line, label in zip(self.low_lines, labels):
            line.set_label(label)
            line.set_data([], [])
        self.low_lines[3].set_visible(not on)
        self.ax_low.set_title("Surface demand (PID output)" if on else "Accelerometer", fontsize=10)
        self.ax_low.set_ylabel("-1 .. 1" if on else "accel (g)", fontsize=9)
        handles = self.low_lines[:3] if on else self.low_lines
        self.ax_low.legend(handles=handles, loc="upper left", fontsize=8, ncol=4, framealpha=0.6)

    # ------------------------------------------------ updates
    def update(self, _frame=None):
        s = self.state
        with s.lock:
            att, ctl, hl = s.attitude, s.control, s.health
            ah, ch = list(s.att_hist), list(s.ctl_hist)
            yaw0, status, connected = s.yaw_zero, s.status, s.connected
        age = s.age()
        stale = age is None or age > 1.0
        self._update_3d(att, yaw0, stale)
        self._update_plots(ah, ch, yaw0, att)
        self.text.set_text(self._status_text(att, ctl, hl, status, connected, age))
        return []

    def _update_3d(self, att, yaw0, stale) -> None:
        if att is None or not att.valid:
            self.polys.set_alpha(0.15)
            self.title3d.set_text("waiting for data" if att is None else "IMU not ready")
        else:
            self._R = NED_TO_PLOT @ yaw_rotation(-yaw0) @ rotation(att.quat)
            self.polys.set_alpha(0.3 if stale else 0.95)
            roll, pitch, yaw = att.euler_deg()
            self.title3d.set_text(f"roll {roll:+6.1f}   pitch {pitch:+6.1f}   heading {wrap180(yaw - yaw0):+6.1f}"
                                  + ("   (no data)" if stale else ""))
        verts = [(self._R @ v.T).T for v in self.body]
        self.polys.set_verts(verts)
        shadows = []
        for v in verts:
            flat = v.copy()
            flat[:, 2] = -1.04
            shadows.append(flat)
        self.shadow.set_verts(shadows)

    def _update_plots(self, ah, ch, yaw0, att) -> None:
        if ah:
            a = np.array(ah)
            t = a[:, 0]
            heading = (a[:, 3] - yaw0 + 180) % 360 - 180
            heading[np.abs(np.diff(heading, prepend=heading[0])) > 180] = np.nan   # no lines across +-180
            for line, y in zip(self.ang_lines, (a[:, 1], a[:, 2], heading)):
                line.set_data(t, y)
            for line, k in zip(self.rate_lines, (4, 5, 6)):
                line.set_data(t, a[:, k])
            end = t[-1]
            self.ax_ang.set_xlim(max(0.0, end - TelemetryState.HISTORY_S), max(end, 5.0))
            self._autoscale(self.ax_ang, a[:, 1:3], 45, 180)
            self._autoscale(self.ax_rate, a[:, 4:7], 30, 1000)
        flight = att is not None and bool(att.flags & P.FLAG_FLIGHT_CONTROL)
        self._show_surfaces(flight)
        if ch:
            c = np.array(ch)
            cols = (7, 8, 9) if flight else (1, 2, 3, 4)
            for line, k in zip(self.low_lines, cols):
                line.set_data(c[:, 0], c[:, k])
            if flight:
                self.ax_low.set_ylim(-1.1, 1.1)
            else:
                self._autoscale(self.ax_low, c[:, 1:5], 1.2, 16)

    @staticmethod
    def _autoscale(ax, values, minimum, maximum) -> None:
        finite = values[np.isfinite(values)]
        peak = float(np.max(np.abs(finite))) if finite.size else 0.0
        top = min(maximum, max(minimum, peak * 1.15))
        ax.set_ylim(-top, top)

    def _status_text(self, att, ctl, hl, status, connected, age) -> str:
        rate, loss = self.state.packet_rate(), self.state.loss_percent()
        lines = []
        link = status
        if connected and age is not None and age > 1.0:
            link += f"  (nothing for {age:.0f} s)"
        lines.append(f"Link     {link}")
        lines.append(f"         {rate:5.1f} updates/s   {loss:4.1f}% lost")
        if att:
            f = att.flags
            imu = "ready" if f & P.FLAG_IMU_READY else ("CALIBRATING - keep still" if f & P.FLAG_CALIBRATING else "OFFLINE")
            if f & P.FLAG_CAL_RESTORED:
                imu += " (calibration kept from before restart)"
            lines.append(f"IMU      {imu}")
            if f & P.FLAG_FLIGHT_CONTROL:
                mode = P.MODE_NAMES.get(att.mode, "?")
                arm = "armed" if f & P.FLAG_ARMED else "not armed (select Manual)"
                rc = "ok" if f & P.FLAG_RC_LINK else "NO SIGNAL"
                lines.append(f"Flight   {mode}, {arm}   switch {P.SWITCH_NAMES.get(att.switch, '?')}   RC {rc}")
            else:
                lines.append("Flight   sensor-only stage (receiver and servos off)")
            if f & P.FLAG_HARDWARE_FAULT:
                lines.append("FAULT    a receiver or servo pin failed to start - check Config.h")
        if ctl:
            ax, ay, az = ctl.accel_g
            norm = (ax * ax + ay * ay + az * az) ** 0.5
            line = f"Sensor   accel {ax:+.2f} {ay:+.2f} {az:+.2f} g (|a| {norm:.2f})   {ctl.temp_c:.1f} C"
            if att and att.flags & P.FLAG_FLIGHT_CONTROL:
                line += "   throttle " + ("no signal" if ctl.throttle is None else f"{ctl.throttle * 100:.0f}%")
            lines.append(line)
        if hl:
            up = hl.uptime_ms / 1000
            lines.append(f"Board    up {int(up // 60)}m{int(up % 60):02d}s   last reset: {P.RESET_NAMES.get(hl.reset_reason, '?')}")
            lines.append(f"Loop     {hl.loop_hz} Hz   {hl.loop_avg_us} us avg, {hl.loop_max_us} us max   "
                         f"late {hl.late_passes}   IMU errors {hl.imu_errors}")
            if hl.protocol != P.PROTOCOL_VERSION:
                lines.append(f"WARNING  firmware protocol {hl.protocol}, viewer expects {P.PROTOCOL_VERSION}")
        lines.append("Keys     z heading->forward   v reset view   c clear   q quit")
        lines.append("         (drag the 3D view to look from another side)")
        return "\n".join(lines)

    def _reset_view(self) -> None:
        self.ax3d.view_init(elev=22, azim=-165)   # behind the tail, above, a little to the right

    def _on_key(self, event) -> None:
        if event.key == "v":
            self._reset_view()
        elif event.key == "z":
            self.state.zero_heading()
        elif event.key == "c":
            self.state.clear()

    # ------------------------------------------------ run
    def run(self) -> None:
        self.anim = FuncAnimation(self.fig, self.update, interval=1000 // self.FPS, cache_frame_data=False)
        plt.show()

    def save(self, path: str, after_s: float) -> None:
        end = time.monotonic() + after_s
        while time.monotonic() < end:
            self.update()
            time.sleep(0.05)
        self.update()
        self.fig.savefig(path, dpi=100)
