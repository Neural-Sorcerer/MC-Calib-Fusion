#!/home/dx-gtlab/miniconda3/bin/python
"""
collect_synced_images.py - live grid of all cameras; Space saves one hardware-synchronized frame of every camera

WHAT IT DOES
  Opens the capture-card cameras and the Helios, checks that every camera follows the same trigger pulse, then shows
  them all in one window. Space = shot: the first pulse after the key press that EVERY camera has caught is saved.
  If no such pulse comes within 2 s, nothing is saved and the window says which cameras were missing.

HOW TO RUN
  Normally through ./run_collection.sh, which checks PTP, the trigger pulse and the OMS phase first.
  ./collect_synced_images.py [skip=8,262300134] [out=PATH] [view=window|web] [tile=640x480]

PARAMETERS
  skip=LIST   cameras to leave out on purpose: video numbers and / or Helios serials, comma separated
  out=PATH    session folder (default data/<date>_<time>/images of the repository); an existing one is continued
  view=window (default) window on the desktop of this PC
  view=web    for work over ssh: the grid as a page on http://127.0.0.1:8090 of this PC (reach it with ssh -L)
  tile=WxH    size of one tile in the grid (default 640x480, web 320x240 = less data)

OUTPUT  <session>/                                 the layout mc-calib reads: use this folder as images_path
  cam_<N>/00000.png                                card camera N = /dev/videoN, full size, 8-bit BGR
  tof_<serial>/00000.png                           Helios intensity, 8-bit grey (99th percentile = white)
  tof_<serial>/00000_xyz.npy                       Helios x, y, z in mm, float32 480x640x3 (no depth: z = 10000)
  timestamps.csv                                   one row per image: pulse time, camera stamp, spread of the shot
  cameras.csv                                      camera, type, size, delay from the pulse to the frame stamp
  helios_settings_before.json                      Helios settings that are put back at the end

DETAILS
  Which pulse a frame belongs to: pulse time = stamp - delay. Cards: delay = frame_delay_ms + camera_triger_delay of
  pcie_init_card<N>.sh; Helios: 0 (its stamp is the pulse edge + 0.03 ms). One shot = all pulse times within 1 ms.
  Extra frames: an SG5 sends 2-3 frames per pulse below 16 Hz. Only the first one lies on the pulse, the others
  match no other camera and are never saved.
  Helios at 30 Hz: a frame takes longer than 33 ms, so each Helios uses every 2nd pulse, and after a start it is
  random which half. All are moved to the same half here (and again if one slips during the run).
  view=web sends one JPEG at a time and the page asks for the next one when it has arrived, so a slow connection
  shows fewer pictures per second but never lags behind. The saved images are always full size.
  DMS: taken only when it delivers frames locked to the pulse; its delay is measured at the start.
"""
from __future__ import annotations

# === Standard Libraries ===
import csv
import ctypes
import json
import os
import re
import signal
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# Both must be set before cv2 is imported: no V4L2 warnings, and a font folder for the Qt window.
os.environ["OPENCV_VIDEOIO_V4L2_WARN_NON_DEFAULT"] = "0"
os.environ.setdefault("QT_QPA_FONTDIR", "/usr/share/fonts/truetype/dejavu")

# === Third-Party Libraries ===
import cv2
import numpy as np

# === Local ===
REPO_DIR = Path(__file__).resolve().parents[2]
BASH_DIR = Path("/home/dx-gtlab/CoaxCapture-CCG3/Driver/bash")   # pcie_init_card<N>.sh, helios/helios_ctl.py
sys.path.insert(0, str(BASH_DIR / "helios"))
import helios_ctl
from arena_api.system import system

# --- Cameras of the rig ---
CARD_TYPES = {
    **dict.fromkeys((0, 1, 2), "OMS"),
    **dict.fromkeys((3, 4, 5), "SN2"),
    **dict.fromkeys((6, 7), "SH3"),
    **dict.fromkeys((8, 9, 10, 11, 12, 13), "SG5"),
    **dict.fromkeys((14, 15), "DMS"),       # optional: used only when synchronized
}
HELIOS_SERIALS = ["262300131", "262300134", "262300128", "261401244", "262300127"]   # in IP order (21.10 ... 27.10)

# --- Limits ---
MAX_SPREAD_S = 0.001        # all pulse times of one shot must lie within this (normal: below 0.1 ms)
SHOT_TIMEOUT_S = 2.0        # give up a shot when no complete pulse came for this long after Space
MAX_PENDING = 10            # pulses kept in memory while waiting for the slowest camera (Helios ~110 ms = 4 pulses)
CHECK_WINDOW_S = 1.5        # the live sync state looks at this much history ...
CHECK_LAG_S = 0.4           # ... ending this long ago, so frames still on their way do not count as missing
MIN_HIT_RATE = 0.9          # synchronized = a frame on at least this share of the reference pulses
START_TIMEOUT_S = 25.0      # every camera must be synchronized within this time after the start
DMS_MAX_DRIFT_PPM = 50      # DMS: above this it free-runs (measured: locked 2 ppm, free-running 356 ppm)
PREVIEW_FPS = 10
WEB_PORT = 8090
WEB_JPEG_QUALITY = 60
GRID_COLS = 5
PNG_FAST = [cv2.IMWRITE_PNG_COMPRESSION, 1]     # lossless, ~3x faster than the default level


# --- 1. Small helpers ---
def init_value(node: int, pattern: str) -> str | None:
    """First match of pattern in the init script of the node's card ({port} is replaced by the port number)."""
    text = (BASH_DIR / f"pcie_init_card{node // 8}.sh").read_text(encoding="utf-8")
    match = re.search(pattern.replace("{port}", str(node % 8)), text, re.M)
    return " ".join(match.groups()) if match else None


def put_label(img: np.ndarray, text: str, row: int = 0, color: tuple[int, int, int] = (255, 255, 255)) -> None:
    """Write text on a dark bar in the top-left corner (row 1 = one line lower)."""
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    y = 4 + row * (h + 12)
    cv2.rectangle(img, (2, y), (10 + w, y + h + 10), (0, 0, 0), -1)
    cv2.putText(img, text, (6, y + h + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)


# --- 2. One shot: collect the frames after Space until one pulse has a frame of every camera ---
class ShotCollector:
    """Groups the frames that arrive after arm() by pulse time; done is set when one pulse is complete."""

    def __init__(self) -> None:
        self.names: list[str] = []
        self.done = threading.Event()
        self._lock = threading.Lock()
        self._armed_at: float | None = None
        self._pulses: dict[float, dict[str, tuple[float, float, np.ndarray]]] = {}
        self._best: set[str] = set()        # cameras of the fullest pulse so far, to name the missing ones

    def arm(self) -> None:
        """Start collecting: only pulses after this moment count."""
        with self._lock:
            self._pulses, self._best = {}, set()
            self.done.clear()
            self._armed_at = time.time()

    def wants(self, pulse_time: float) -> bool:
        """True when a frame of this pulse is needed (otherwise the reader does not even copy it)."""
        armed_at = self._armed_at
        return armed_at is not None and pulse_time >= armed_at

    def add(self, name: str, pulse_time: float, stamp: float, frame: np.ndarray) -> None:
        """Put one frame into its pulse."""
        with self._lock:
            if self._armed_at is None:
                return
            key = next((k for k in self._pulses if abs(k - pulse_time) <= MAX_SPREAD_S), pulse_time)
            frames = self._pulses.setdefault(key, {})
            frames.setdefault(name, (pulse_time, stamp, frame))     # a 2nd frame on the same pulse is ignored
            if len(frames) > len(self._best):
                self._best = set(frames)

            # Complete: every camera is there and the pulse times really agree.
            if len(frames) == len(self.names):
                times = [f[0] for f in frames.values()]
                if max(times) - min(times) <= MAX_SPREAD_S:
                    self._pulses = {key: frames}
                    self._armed_at = None
                    self.done.set()
                    return
            while len(self._pulses) > MAX_PENDING:
                del self._pulses[min(self._pulses)]

    def result(self) -> tuple[dict[str, tuple[float, float, np.ndarray]] | None, list[str]]:
        """Wait for the shot. Returns (frames, []) or (None, names that were missing on the best pulse)."""
        if self.done.wait(SHOT_TIMEOUT_S):
            return next(iter(self._pulses.values())), []
        with self._lock:
            self._armed_at = None
            self._pulses = {}
            # A complete set without agreement on the time names no camera: the caller reports that case itself.
            return None, [n for n in self.names if n not in self._best]


# --- 3. What every camera has in common ---
class Camera:
    """One grid cell: a reader thread calls on_frame() for every frame the camera sends."""

    def __init__(self, name: str, label: str, kind: str, shots: ShotCollector) -> None:
        self.name = name            # output folder: cam_<N> or tof_<serial>
        self.label = label
        self.kind = kind
        self.width, self.height = 0, 0
        self.delay = 0.0            # pulse -> frame stamp, seconds
        self.optional = kind == "DMS"
        self.status = "starting"    # "" = synchronized, otherwise the reason why not
        self.stamps: deque[float] = deque(maxlen=200)
        self.tile: np.ndarray | None = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._read, daemon=True)
        self._shots = shots
        self._next_tile = 0.0

    def on_frame(self, stamp: float, get_frame: Any) -> None:
        """Note the stamp; copy / convert the picture only when a shot or the preview needs it."""
        self.stamps.append(stamp)
        pulse_time = stamp - self.delay
        wanted = self._shots.wants(pulse_time)
        now = time.time()
        if not wanted and now < self._next_tile:
            return
        frame = get_frame()
        if frame is None:
            return
        if wanted:
            self._shots.add(self.name, pulse_time, stamp, frame)
        if now >= self._next_tile:
            self._next_tile = now + 1 / PREVIEW_FPS
            self.tile = self.to_bgr(frame)

    def recent_stamps(self) -> list[float]:
        """Copy of the stamps (the reader thread keeps appending meanwhile)."""
        while True:
            try:
                return list(self.stamps)
            except RuntimeError:    # deque changed during the copy
                continue

    def _read(self) -> None:
        raise NotImplementedError

    def to_bgr(self, frame: np.ndarray) -> np.ndarray:
        """Raw frame -> 8-bit BGR picture."""
        raise NotImplementedError

    def save(self, folder: Path, index: int, frame: np.ndarray) -> bool:
        """Write the frame into folder; False when a file could not be written."""
        raise NotImplementedError

    def close(self) -> None:
        """Stop the reader thread and the stream."""
        raise NotImplementedError


class CardCamera(Camera):
    """/dev/video<node> over V4L2, raw UYVY; the buffer time is the card's PTP stamp of the frame start."""

    def __init__(self, node: int, shots: ShotCollector) -> None:
        kind = CARD_TYPES[node]
        super().__init__(f"cam_{node}", f"cam_{node} {kind}", kind, shots)
        size = init_value(node, r"^\s*camera_resolution\s+{port}\s+(\d+)\s+(\d+)")
        self.width, self.height = (int(v) for v in size.split())

        # Delay from the pulse to the stamp. The DMS has no measured value: check_dms() finds it at the start.
        frame_delay = init_value(node, r"^frame_delay_ms\[{port}\]=([\d.]+)")
        trigger_delay = init_value(node, r"^camera_triger_delay\[{port}\]=(\d+)")
        if frame_delay is None and not self.optional:
            raise SystemExit(f"🔴 frame_delay_ms of video{node} is empty in pcie_init_card{node // 8}.sh: "
                             f"measure it with capture/measure_frame_delay.py")
        self.delay = float(frame_delay or 0) / 1e3 + float(trigger_delay or 0) / 1e6

        self.cap = cv2.VideoCapture(f"/dev/video{node}", cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"UYVY"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        if not self.cap.isOpened():
            raise SystemExit(f"🔴 cannot open /dev/video{node} (another program uses it?)")
        self.thread.start()

    def _grab(self) -> np.ndarray | None:
        ok, raw = self.cap.retrieve()
        return raw.copy() if ok else None

    def _read(self) -> None:
        while not self.stop.is_set():
            if not self.cap.grab():
                time.sleep(0.01)
                continue
            # The card's seconds can be off by whole seconds (card bug); the host clock corrects them.
            stamp = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1e3
            stamp += round(time.time() - stamp)
            self.on_frame(stamp, self._grab)

    def to_bgr(self, frame: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(frame.reshape(self.height, self.width, 2), cv2.COLOR_YUV2BGR_UYVY)

    def save(self, folder: Path, index: int, frame: np.ndarray) -> bool:
        return cv2.imwrite(str(folder / f"{index:05d}.png"), self.to_bgr(frame), PNG_FAST)

    def close(self) -> None:
        self.stop.set()
        self.thread.join(timeout=12)            # without frames grab() returns only after OpenCV's 10 s timeout
        if not self.thread.is_alive():          # releasing under a running grab() crashes
            self.cap.release()


class HeliosCamera(Camera):
    """Helios2+ on the Line0 trigger, Coord3D_ABCY16 (x, y, z, intensity); its stamp is its PTP time of the pulse."""

    def __init__(self, device: Any, shots: ShotCollector) -> None:
        self.nodes = device.nodemap
        self.device = device
        serial = self.nodes["DeviceSerialNumber"].value
        super().__init__(f"tof_{serial}", f"tof_{serial}", "Helios", shots)
        self.width, self.height = self.nodes["Width"].value, self.nodes["Height"].value

        # mm = raw * scale + offset, per axis
        scale, offset = [], []
        for axis in ("CoordinateA", "CoordinateB", "CoordinateC"):
            self.nodes["Scan3dCoordinateSelector"].value = axis
            scale.append(self.nodes["Scan3dCoordinateScale"].value)
            offset.append(self.nodes["Scan3dCoordinateOffset"].value)
        self.scale, self.offset = np.float32(scale), np.float32(offset)

        device.tl_stream_nodemap["StreamAutoNegotiatePacketSize"].value = True
        device.tl_stream_nodemap["StreamPacketResendEnable"].value = True
        device.start_stream(10)
        self.thread.start()

    def _read(self) -> None:
        while not self.stop.is_set():
            try:
                buffer = self.device.get_buffer(timeout=500)
            except TimeoutError:
                continue
            try:
                if buffer.is_incomplete:        # lost packets: this frame has holes
                    continue
                pointer = ctypes.cast(buffer.pdata, ctypes.POINTER(ctypes.c_uint16))
                view = np.ctypeslib.as_array(pointer, (self.height, self.width, 4))
                self.on_frame(buffer.timestamp_ns / 1e9, view.copy)
            finally:
                self.device.requeue_buffer(buffer)

    def skip_one_pulse(self, period: float) -> None:
        """Close the trigger input around the pulse the camera would take next, so it takes the one after it."""
        target = self.recent_stamps()[-1]
        while target < time.time() + 0.025:     # next pulse of this camera, far enough ahead (its period: 2 pulses)
            target += 2 * period
        time.sleep(target - 0.012 - time.time())
        self.nodes["TriggerSource"].value = "Software"      # each write takes ~3 ms
        time.sleep(max(0.0, target + 0.006 - time.time()))
        self.nodes["TriggerSource"].value = "Line0"

    def intensity8(self, frame: np.ndarray) -> np.ndarray:
        """Intensity as 8-bit grey with the 99th percentile at white (the raw values look black)."""
        grey = frame[:, :, 3].astype(np.float32)
        return np.clip(grey * 255 / max(float(np.percentile(grey, 99)), 1.0), 0, 255).astype(np.uint8)

    def to_bgr(self, frame: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(self.intensity8(frame), cv2.COLOR_GRAY2BGR)

    def save(self, folder: Path, index: int, frame: np.ndarray) -> bool:
        xyz = np.clip(frame[:, :, :3] * self.scale + self.offset, -10000, 10000).astype(np.float32)
        np.save(folder / f"{index:05d}_xyz.npy", xyz)
        return cv2.imwrite(str(folder / f"{index:05d}.png"), self.intensity8(frame), PNG_FAST)

    def close(self) -> None:
        self.stop.set()
        self.thread.join(timeout=2)
        self.device.stop_stream()


# --- 4. Helios settings: remember, set for the collection, put back ---
HELIOS_KEYS = [*helios_ctl.SAVED, "AcquisitionStartMode"]


def read_helios_settings(device: Any) -> dict[str, Any]:
    """Current value of everything the collection changes (a node that does not exist in this mode is left out)."""
    settings = {}
    for key in HELIOS_KEYS:
        try:
            settings[key] = device.nodemap[key].value
        except Exception:  # noqa: BLE001 - arena_api raises plain Exception for a node that is not available
            continue
    return settings


def restore_helios_settings(device: Any, settings: dict[str, Any]) -> None:
    """Put the settings back; two rounds, because some nodes are writable only after another one is set."""
    for _ in range(2):
        for key, value in settings.items():
            try:
                if device.nodemap[key].value != value:
                    device.nodemap[key].value = value
            except Exception:  # noqa: BLE001 - not writable yet: the second round or the comparison below handles it
                continue
    now = read_helios_settings(device)
    wrong = {k: v for k, v in settings.items() if now.get(k) != v}
    serial = device.nodemap["DeviceSerialNumber"].value
    print(f"🟢 {serial}: old settings are back" if not wrong else f"🟠 {serial}: could not put back {wrong}")


def prepare_helios(devices: list[Any]) -> None:
    """PTP slave, Line0 trigger, one interference channel per camera, and settings that suit marker detection."""
    helios_ctl.EXPOSURE = "Exp1000Us"           # brightest board; same as the first extrinsics sessions
    if not helios_ctl.init(devices):
        raise SystemExit("🔴 the Helios are not synchronized over PTP")
    for device in devices:
        # Intensity also where the depth is filtered out: otherwise black holes appear in the markers.
        device.nodemap["Scan3dKeepAmplitudeForInvalidPixels"].value = True


# --- 5. Is every camera on the pulse? ---
def update_sync_state(cams: list[Camera], rate_hz: float) -> float:
    """
    Compare the frames of every camera with the pulses of the Helios and set cam.status ("" = synchronized).

    Args:
        cams: All cameras in use
        rate_hz: Nominal pulse rate from the init script

    Returns:
        Measured pulse period in seconds, 0.0 when there is no reference (no Helios frames = no pulse)
    """
    newest = time.time() - CHECK_LAG_S
    window = {c.name: [s - c.delay for s in c.recent_stamps() if newest - CHECK_WINDOW_S < s - c.delay < newest]
              for c in cams}
    helios = [c for c in cams if c.kind == "Helios"]
    with_frames = [c for c in helios if len(window[c.name]) > 5]
    if not with_frames:
        for cam in cams:
            cam.status = "no trigger pulse" if window[cam.name] else "no frames"
        return 0.0

    # Pulse period: gap between frames of a Helios, divided by the number of pulses per frame (2 at 30 Hz).
    gap = float(np.median(np.diff(window[with_frames[0].name])))
    period = gap / max(1, round(gap * rate_hz))

    # Reference = the pulses used by most Helios (they may be spread over the even and the odd pulses).
    def same_pulses(a: Camera, b: Camera) -> bool:
        distance = (window[a.name][-1] - window[b.name][-1] + gap / 2) % gap - gap / 2
        return abs(distance) < MAX_SPREAD_S

    reference = max(with_frames, key=lambda c: sum(same_pulses(c, other) for other in with_frames))
    pulses = np.array(window[reference.name])

    for cam in cams:
        times = np.array(window[cam.name])
        if len(times) == 0:
            cam.status = "no frames"
            continue
        hits = np.mean([np.min(np.abs(times - p)) <= MAX_SPREAD_S for p in pulses])
        if hits >= MIN_HIT_RATE:
            cam.status = ""
            continue

        # Not on the pulse: say how. The phase of every frame inside the pulse period as an angle, so that a camera
        # exactly half a period off (+16.7 and -16.7 ms mixed) still gives one stable value.
        mean = np.mean(np.exp(2j * np.pi * (times - pulses[0]) / period))
        offset = float(np.angle(mean)) / (2 * np.pi) * period
        if abs(mean) < 0.98:                                # the phase wanders: 1 = perfectly stable
            cam.status = "not locked to the pulse"
        elif abs(offset) > MAX_SPREAD_S:
            cam.status = f"{offset * 1e3:+.1f} ms off the pulse"
            if cam.kind == "OMS" and abs(abs(offset) - period / 2) < MAX_SPREAD_S:
                cam.status += ", RGB on the wrong FSYNC"
        else:
            cam.status = "other pulse" if cam.kind == "Helios" else f"only {hits:.0%} of the pulses"
    return period


def check_dms(cam: Camera, reference: Camera, rate_hz: float) -> str:
    """Measure the DMS delay to the pulse; returns "" when it is locked, otherwise the reason."""
    stamps, pulses = np.array(cam.recent_stamps()[-60:]), np.array(reference.recent_stamps())
    if len(stamps) < 30:
        return "no frames"
    gap = float(np.median(np.diff(pulses)))
    period = gap / max(1, round(gap * rate_hz))

    # Phase of every frame inside the pulse period (unwrapped), then its drift over time.
    phase = np.unwrap((stamps - pulses[-1]) % period, period=period)
    drift_ppm = abs(np.polyfit(stamps - stamps[0], phase, 1)[0]) * 1e6
    if drift_ppm > DMS_MAX_DRIFT_PPM:
        return f"free-running ({drift_ppm:.0f} ppm drift)"
    cam.delay = float(np.median(phase) % period)
    return ""


def move_helios_to_same_pulses(cams: list[Camera], period: float) -> None:
    """Shift every Helios that uses the other half of the pulses by one pulse."""
    for cam in cams:
        if cam.status == "other pulse":
            cam.skip_one_pulse(period)


def wait_until_synchronized(cams: list[Camera], rate_hz: float) -> None:
    """Start check: returns when all cameras are on the pulse, removes an unusable DMS, stops the program otherwise."""
    print("checking that every camera follows the trigger pulse ...", flush=True)
    time.sleep(CHECK_WINDOW_S + CHECK_LAG_S + 1.0)
    update_sync_state(cams, rate_hz)

    # DMS: optional. Without a lock it is left out of the session.
    reference = next((c for c in cams if c.kind == "Helios" and len(c.stamps) > 10), None)
    for cam in [c for c in cams if c.optional]:
        reason = check_dms(cam, reference, rate_hz) if reference else "no trigger pulse"
        if reason:
            print(f"🟠 {cam.label}: {reason}, continuing without it")
            cams.remove(cam)
            cam.stop.set()      # closed in the background: without frames the reader needs up to 10 s to notice
            threading.Thread(target=cam.close, daemon=True).start()
        else:
            print(f"🟢 {cam.label}: locked to the pulse, frame {cam.delay * 1e3:.2f} ms after it")

    t_end = time.time() + START_TIMEOUT_S
    while time.time() < t_end:
        period = update_sync_state(cams, rate_hz)
        if all(c.status == "" for c in cams):
            break
        if period and any(c.status == "other pulse" for c in cams):
            move_helios_to_same_pulses(cams, period)
            time.sleep(CHECK_WINDOW_S + CHECK_LAG_S)        # only frames after the shift must be in the window
        elif time.time() > t_end - START_TIMEOUT_S / 2 and all(c.status != "other pulse" for c in cams):
            break                                           # nothing left that could fix itself
        time.sleep(0.2)

    for cam in cams:
        print(f"{'🔴' if cam.status else '🟢'} {cam.label:16} {cam.status or 'on the pulse'}")
    bad = [c.name.split("_")[1] for c in cams if c.status]
    if bad:
        raise SystemExit(f"🔴 {len(bad)} of {len(cams)} cameras are not synchronized: nothing collected.\n"
                         f"   Fix them, or leave them out on purpose: skip={','.join(bad)}")
    print(f"🟢 all {len(cams)} cameras are on the same pulse ({1 / period:.2f} Hz)")


# --- 6. Save one shot ---
class Session:
    """Output folder: one subfolder per camera, the same frame number in all of them for one shot."""

    def __init__(self, folder: Path, cams: list[Camera], settings: dict[str, dict[str, Any]]) -> None:
        self.folder = folder
        self.cams = cams
        self.message = "Space = shot"
        for cam in cams:
            (folder / cam.name).mkdir(parents=True, exist_ok=True)
        self.index = 1 + max((int(p.stem) for p in folder.glob("*_*/[0-9][0-9][0-9][0-9][0-9].png")), default=-1)
        self.saved = 0
        self._worker: threading.Thread | None = None

        with (folder / "cameras.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["camera", "type", "width", "height", "pulse_to_stamp_ms"])
            writer.writerows([c.name, c.kind, c.width, c.height, f"{c.delay * 1e3:.3f}"] for c in cams)
        (folder / "helios_settings_before.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")

    def start_shot(self, shots: ShotCollector) -> None:
        """Take a shot in the background; ignored while the previous one is still running."""
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self.take_shot, args=(shots,))
            self._worker.start()

    def finish(self) -> None:
        """Wait until a running shot is written."""
        if self._worker is not None:
            self._worker.join()

    def take_shot(self, shots: ShotCollector) -> None:
        """Wait for the next complete pulse and save it; nothing is written when a camera is missing."""
        self.message = "waiting for a pulse with all cameras ... hold still"
        pressed = time.time()
        shots.arm()
        frames, missing = shots.result()
        if frames is None:
            self.message = "SKIPPED: " + (f"no synchronized frame from {' '.join(missing)}" if missing
                                          else "cameras not in sync")
            print(f"🔴 {self.message}", flush=True)
            return

        # PNG encoding is the slow part: one thread per camera.
        self.message = f"saving {self.index:05d} ..."
        with ThreadPoolExecutor(max_workers=len(self.cams)) as pool:
            jobs = [pool.submit(c.save, self.folder / c.name, self.index, frames[c.name][2]) for c in self.cams]
        try:
            failed = [c.name for c, job in zip(self.cams, jobs) if not job.result()]
        except OSError as error:
            failed = [str(error)]
        if failed:
            for cam in self.cams:               # a shot is complete or does not exist
                for path in (self.folder / cam.name).glob(f"{self.index:05d}*"):
                    path.unlink()
            self.message = f"SKIPPED: could not write {' '.join(failed)}"
            print(f"🔴 {self.message}", flush=True)
            return

        # One row per image.
        times = [f[0] for f in frames.values()]
        spread_us = (max(times) - min(times)) * 1e6
        table = self.folder / "timestamps.csv"
        new = not table.exists()
        with table.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(["frame", "camera", "file", "pulse_ts", "cam_ts", "offset_us", "spread_us"])
            for cam in self.cams:
                pulse_time, stamp, _ = frames[cam.name]
                writer.writerow([self.index, cam.name, f"{cam.name}/{self.index:05d}.png", f"{pulse_time:.6f}",
                                 f"{stamp:.6f}", f"{(pulse_time - min(times)) * 1e6:.0f}", f"{spread_us:.0f}"])
        self.message = (f"saved {self.index:05d}: {len(frames)} cameras, spread {spread_us / 1e3:.2f} ms, "
                        f"pulse {(min(times) - pressed) * 1e3:.0f} ms after the key")
        print(f"🟢 {self.message}", flush=True)
        self.index += 1
        self.saved += 1


# --- 7. Window / web page ---
def draw_grid(cams: list[Camera], text: str, tile_size: tuple[int, int]) -> np.ndarray:
    """All cameras in GRID_COLS columns; red frame and the reason on a camera that is not synchronized."""
    tile_w, tile_h = tile_size
    rows = -(-len(cams) // GRID_COLS)
    canvas = np.zeros((rows * tile_h + 40, GRID_COLS * tile_w, 3), np.uint8)
    for i, cam in enumerate(cams):
        y, x = i // GRID_COLS * tile_h, i % GRID_COLS * tile_w
        cell = canvas[y:y + tile_h, x:x + tile_w]
        if cam.tile is not None:
            img = cam.tile
            scale = min(tile_w / img.shape[1], tile_h / img.shape[0])
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)[:tile_h, :tile_w]
            y0, x0 = (tile_h - img.shape[0]) // 2, (tile_w - img.shape[1]) // 2
            cell[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
        put_label(cell, cam.label, color=(0, 0, 255) if cam.status else (0, 255, 0))
        if cam.status:
            put_label(cell, cam.status, row=1, color=(0, 0, 255))
            cv2.rectangle(cell, (0, 0), (tile_w - 1, tile_h - 1), (0, 0, 255), 4)
    color = (0, 0, 255) if "SKIPPED" in text else (255, 255, 255)
    cv2.putText(canvas, text, (10, rows * tile_h + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    return canvas


def status_line(cams: list[Camera], session: Session) -> str:
    """Text under the grid."""
    good = sum(c.status == "" for c in cams)
    return f"shots: {session.index}   in sync: {good}/{len(cams)}   {session.message}"


def monitor_sync(cams: list[Camera], rate_hz: float, stop: threading.Event) -> None:
    """Background: refresh the sync state, and bring a Helios back that slipped to the other pulses."""
    slipped = 0
    while not stop.wait(0.5):
        period = update_sync_state(cams, rate_hz)
        slipped = slipped + 1 if period and any(c.status == "other pulse" for c in cams) else 0
        if slipped >= 3:
            print("🟠 a Helios slipped to the other pulses, moving it back", flush=True)
            move_helios_to_same_pulses(cams, period)
            slipped = -4        # ~2 s until the window holds only frames after the shift


def run_window(cams: list[Camera], session: Session, shots: ShotCollector, tile_size: tuple[int, int]) -> None:
    """Show the grid until q / Esc / window closed; Space takes a shot in the background."""
    title = "Extrinsics collection - Space = shot, q = quit"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
    cv2.resizeWindow(title, GRID_COLS * tile_size[0], -(-len(cams) // GRID_COLS) * tile_size[1] + 40)
    while True:
        cv2.imshow(title, draw_grid(cams, status_line(cams, session), tile_size))
        key = cv2.waitKey(1000 // PREVIEW_FPS // 2) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord(" "):
            session.start_shot(shots)
    cv2.destroyAllWindows()


WEB_PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>Extrinsics collection</title><style>
body {margin: 0; background: #111; color: #eee; font: 16px sans-serif; text-align: center}
img {max-width: 100%; max-height: calc(100vh - 60px)} button {font-size: 18px; margin: 8px; padding: 6px 30px}
</style></head><body><img id="grid"><br><button id="shot">Shot (Space)</button><span id="state"></span><script>
const grid = document.getElementById("grid"), state = document.getElementById("state");
const next = () => { grid.src = "/grid.jpg?" + Date.now(); };
grid.onload = () => { state.textContent = ""; setTimeout(next, 100); };     // ask for the next one only now
grid.onerror = () => { state.textContent = "no connection"; setTimeout(next, 1000); };
const shot = () => fetch("/shot", {method: "POST", headers: {"X-Shot": "1"}});
document.getElementById("shot").onclick = e => { e.target.blur(); shot(); };   // blur: Space must not click again
document.onkeydown = e => { if (e.code === "Space") { e.preventDefault(); if (!e.repeat) shot(); } };
next();
</script></body></html>"""


def run_web_page(cams: list[Camera], session: Session, shots: ShotCollector, tile_size: tuple[int, int]) -> None:
    """Serve the grid on 127.0.0.1 (only reachable on this PC or through an ssh tunnel) until Ctrl+C."""

    class Handler(BaseHTTPRequestHandler):
        def answer(self, code: int, kind: str = "text/plain", body: bytes = b"") -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.startswith("/grid.jpg"):
                grid = draw_grid(cams, status_line(cams, session), tile_size)
                jpeg = cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, WEB_JPEG_QUALITY])[1]
                self.answer(200, "image/jpeg", jpeg.tobytes())
            elif self.path == "/":
                self.answer(200, "text/html", WEB_PAGE.encode())
            else:
                self.answer(404)

        def do_POST(self) -> None:
            # The extra header keeps other web pages in the same browser from taking shots.
            if self.path != "/shot" or self.headers.get("X-Shot") != "1":
                self.answer(403)
                return
            session.start_shot(shots)
            self.answer(204)

        def log_message(self, *_: Any) -> None:
            """No log line per picture."""

    server = ThreadingHTTPServer(("127.0.0.1", WEB_PORT), Handler)
    server.daemon_threads = True
    print(f"🟢 page ready: http://127.0.0.1:{WEB_PORT}  (Space on the page = shot, Ctrl+C here = finish)\n"
          f"   from another computer first run there:  ssh -L {WEB_PORT}:127.0.0.1:{WEB_PORT} <user>@<this PC>",
          flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()


# --- 8. Main ---
def main() -> None:
    # --- Arguments name=value ---
    options = {"skip": "", "out": "", "view": "window", "tile": ""}
    for arg in sys.argv[1:]:
        key, equals, value = arg.partition("=")
        if key not in options or not equals:
            raise SystemExit(f"🔴 unknown argument '{arg}' (known: skip= out= view= tile=)")
        options[key] = value
    skip = set(options["skip"].replace(",", " ").split())
    unknown = skip - {str(n) for n in CARD_TYPES} - set(HELIOS_SERIALS)
    if unknown:
        raise SystemExit(f"🔴 skip={options['skip']}: unknown camera {' '.join(sorted(unknown))} "
                         f"(video numbers 0-15 or Helios serials)")
    if options["view"] not in ("window", "web"):
        raise SystemExit("🔴 view must be window or web")
    web = options["view"] == "web"
    tile_w, tile_h = (int(v) for v in (options["tile"] or ("320x240" if web else "640x480")).split("x"))
    default_folder = REPO_DIR / "data" / f"{datetime.now():%Y-%m-%d_%H-%M-%S}" / "images"
    folder = Path(options["out"]).resolve() if options["out"] else default_folder
    nodes = [n for n in CARD_TYPES if str(n) not in skip]
    serials = [s for s in HELIOS_SERIALS if s not in skip]
    if not serials:
        raise SystemExit("🔴 at least one Helios is needed: its stamps are the reference for the pulse")
    rate_hz = float(init_value(0, r'^card_external_signal_input_fps\s+"(\d+)"'))

    # A kill must also put the Helios settings back (same way as Ctrl+C).
    def interrupt(*_: Any) -> None:
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)

    # Lost ssh connection: the same, but the terminal is gone and printing to it would fail.
    def hangup(*_: Any) -> None:
        sys.stdout = sys.stderr = open(os.devnull, "w", encoding="utf-8")
        raise KeyboardInterrupt
    signal.signal(signal.SIGHUP, hangup)

    cams: list[Camera] = []
    devices: list[Any] = []
    settings: dict[str, dict[str, Any]] = {}
    shots = ShotCollector()
    stop = threading.Event()
    monitor: threading.Thread | None = None
    session: Session | None = None
    try:
        # --- Helios: open, remember the settings, configure ---
        print(f"opening {len(serials)} Helios (~15 s) ...", flush=True)
        devices = helios_ctl.open_cameras(serials)
        busy = [s for s, d in zip(serials, devices) if helios_ctl.taken(d)]
        if busy:
            raise SystemExit(f"🔴 Helios {' '.join(busy)}: another program uses it, nothing was changed")
        settings = {s: read_helios_settings(d) for s, d in zip(serials, devices)}
        prepare_helios(devices)

        # --- Start all streams, check the synchronization, only then create the session ---
        cams += [CardCamera(n, shots) for n in nodes]
        cams += [HeliosCamera(d, shots) for d in devices]
        wait_until_synchronized(cams, rate_hz)
        shots.names = [c.name for c in cams]
        session = Session(folder, cams, settings)
        print(f"session {folder}", flush=True)

        monitor = threading.Thread(target=monitor_sync, args=(cams, rate_hz, stop), daemon=True)
        monitor.start()
        (run_web_page if web else run_window)(cams, session, shots, (tile_w, tile_h))
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        # --- Stop everything, put the Helios settings back ---
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):  # a second one must not cut off the restore
            signal.signal(sig, signal.SIG_IGN)
        if session is not None:
            session.finish()
        stop.set()
        if monitor is not None:
            monitor.join()
        for cam in cams:
            cam.stop.set()
        for cam in cams:
            cam.close()
        for serial, device in zip(serials, devices):
            if serial in settings:
                restore_helios_settings(device, settings[serial])
        if devices:
            system.destroy_device()
    if session is not None:
        print(f"{session.saved} shot(s) saved in {folder}")


if __name__ == "__main__":
    main()
