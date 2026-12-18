"""Acquisition shared by the blind entry and the development operator."""

import math
import time

import numpy as np

from p5_io import write_json
from p5_solver import Reject, empty, from_height

SUCCESS = {"done", "finished", "complete", "completed", "success", "succeeded"}
TERMINAL = SUCCESS | {"failed", "error", "cancelled", "canceled", "stopped", "aborted"}
BUSY = {"running", "queued", "pending", "paused", "held", "stopping"}

SCAN_CONTROLS = (
    "mode",
    "scan_size",
    "aspect",
    "points",
    "lines",
    "scan_rate",
    "scan_angle",
    "phase_offset",
    "setpoint_ac",
    "gain",
    "drive_amp",
    "drive_freq",
    "frame",
)


def same(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (float, int)) and isinstance(b, (float, int)):
        return math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-20)
    return a == b


class Acquisition:
    """Run one requested measurement at a time. No settings writes or cleanup."""

    def __init__(self, twin):
        self.twin = twin
        self.blocked = False

    def block(self, message):
        self.blocked = True
        raise RuntimeError(message)

    def idle(self, minutes=0.0):
        if self.blocked:
            raise RuntimeError("session blocked, no further writes")
        if not math.isfinite(minutes) or minutes < 0:
            self.block("invalid idle wait")
        end = time.monotonic() + minutes * 60
        while True:
            try:
                runs = self.twin.runs()
                if not isinstance(runs, list):
                    raise TypeError
                statuses = [str(r["status"]).lower() for r in runs]
            except Exception:  # noqa: BLE001  Unknown client errors must block further writes.
                self.block("cannot verify run status")
            if any(s not in TERMINAL | BUSY for s in statuses):
                self.block("unknown run status")
            if not any(s in BUSY for s in statuses):
                return
            if time.monotonic() >= end:
                self.block("account is busy")
            time.sleep(min(3.0, max(0.0, end - time.monotonic())))

    def before(self):
        self.idle()

    def after(self, method, kwargs):
        """Development runs can add restoration checks here."""

    def acquire(self, method, folder, **kwargs):
        self.before()
        try:
            run = method(**kwargs)
            write_json(folder / "run.json", {"id": run.id})
            end = time.monotonic() + 3900
            while True:
                status = str(run.state()["status"]).lower()
                if status in TERMINAL:
                    break
                if status not in BUSY or time.monotonic() >= end:
                    self.block("run terminal status not confirmed")
                time.sleep(2.0)
        except BaseException:
            self.blocked = True
            raise
        self.after(method, kwargs)
        if status not in SUCCESS:
            raise RuntimeError("acquisition ended with status " + status)
        return run


def save_frame(run, folder, dx, dy, include_ac):
    """Save measured channels from one completed run, in both directions."""
    fields = [("Height", "height_m", "retrace_m")]
    if include_ac:
        fields.extend(
            [
                ("Amplitude", "amplitude_m", "retrace_amplitude_m"),
                ("Phase", "phase_deg", "retrace_phase_deg"),
            ]
        )
    arrays = {}
    for channel, forward, reverse in fields:
        arrays[forward] = np.asarray(run.image(channel, "Trace"), float)
        arrays[reverse] = np.asarray(run.image(channel, "Retrace"), float)
    np.savez_compressed(folder / "height.npz", **arrays, dx_m=dx, dy_m=dy)
    return arrays


def read_scan(twin):
    scan = twin.settings()["scan"]
    if scan.get("mode") != "AC Mode":
        raise Reject("current scan must be AC Mode")
    return {k: scan[k] for k in SCAN_CONTROLS if k in scan}


def assigned_image(guard, out, include_ac=False):
    """Return a height estimate and the verified controls, or None to block more runs."""
    before = read_scan(guard.twin)
    points, lines = int(before["points"]), int(before["lines"])
    w = float(before["scan_size"])
    left, right = map(float, str(before["aspect"]).split(":"))
    if (
        not np.isfinite([left, right, w]).all()
        or min(left, right, w) <= 0
        or not 16 <= points <= 1024
        or not 16 <= lines <= 512
    ):
        raise Reject("unsupported frame or missing scan geometry")
    dx, dy = w / points, w * right / left / lines
    folder = out / "image"
    folder.mkdir()
    write_json(folder / "scan.json", before)
    run = guard.acquire(guard.twin.image, folder, hold=False)
    arrays = save_frame(run, folder, dx, dy, include_ac)
    ht, hr = arrays["height_m"], arrays["retrace_m"]
    if any(a.shape != (lines, points) or not np.isfinite(a).all() for a in arrays.values()):
        return empty("incomplete frame, no additional acquisition"), None
    if not same(before, read_scan(guard.twin)):
        return empty("scan settings changed during imaging"), None
    image = from_height(ht, dx, dy, hr)
    write_json(folder / "estimate.json", image)
    return image, before


# ---------------------------------------------------------------------------
# Judged run (Dec 17): our own controls, and re-imaging when tracking is poor.
# Organisers: we pick setpoint and the other control parameters, not the scan
# size, and we may take our own images, curves and sweeps at test time.
# ---------------------------------------------------------------------------
JUDGE_FIXED = ("scan_size", "points", "lines", "aspect", "scan_angle", "mode", "frame")
SCAN_WRITES = ("gain", "scan_rate", "setpoint_ac", "phase_offset")
TUNE_WRITES = ("t_target", "t_percent")
# Lever from the drive frequency alone (no params read). Ranges around the twin presets.
LEVERS = (("AC240", 40e3, 100e3), ("AC160", 200e3, 450e3), ("AC55", 1.0e6, 2.5e6))
CRITICAL_GAIN = {"AC240": 45.0, "AC160": 50.0}   # v6 twin measurements (TWIN_CRITICAL_GAIN)
GAIN_START = 0.55                                 # fraction of the critical gain
# Imaging gain per lever: quiet on every sample tested on the twin (17 Dec; AC160 pre-rang at 30, AC240 at 34,
# AC55 was quiet up to 59). Without an entry the judges' gain would be kept, and a ringing image hides the tip.
IMAGE_GAIN = {"AC240": 24.75, "AC160": 24.0, "AC55": 40.0}
# Live twin sweep 2026-12-17 (AC240, lamellar 1 um, 256 x 32, setpoint 0.8 V): trace-retrace rms
# gain 10: 1.55 nm at 1 Hz, 0.81 nm at 0.5 Hz; gain 24.75: 1.00 nm at 1 Hz, 0.55 nm at 0.5 Hz;
# gain 33.75 (0.75 of critical) oscillated: 49 nm at 1 Hz, 48 nm at 0.5 Hz. So re-imaging only
# slows the scan and never raises the gain.
TIP_SPEED_START = 2.0e-6                          # m/s; lamellar at 2 um/s and gain 10 failed, so this
                                                  # is a start for the re-image ladder, not a proven cap
RATE_RANGE = (0.1, 2.0)                           # lines per second
MAX_IMAGE_SIM_S = 300.0                           # one image: lines / rate at most this
IMAGE_BUDGET_SIM_S = 600.0                        # all images together
MAX_IMAGES = 3
SETPOINT_BAND = (0.5, 0.9)                        # setpoint / free amplitude
SETPOINT_FRACTION = 0.8


def infer_lever(drive_freq):
    try:
        f = float(drive_freq)
    except (TypeError, ValueError):
        return None
    for name, lo, hi in LEVERS:
        if lo <= f <= hi:
            return name
    return None


def read_tune(twin):
    """Only the tune group (free amplitude target). Never params, tip or sample."""
    tune = twin.settings()["tune"]
    return {k: tune[k] for k in TUNE_WRITES if k in tune}


def write_scan(guard, values):
    bad = set(values) - set(SCAN_WRITES)
    if bad or set(values) & set(JUDGE_FIXED):
        raise RuntimeError("refusing to write scan keys " + ", ".join(sorted(bad)))
    guard.idle()
    guard.twin.set(scan=dict(values))     # the server's answer is not read


def write_tune(guard, values):
    bad = set(values) - set(TUNE_WRITES)
    if bad:
        raise RuntimeError("refusing to write tune keys " + ", ".join(sorted(bad)))
    guard.idle()
    guard.twin.set(tune=dict(values))


def clip_rate(rate, lines):
    floor = max(RATE_RANGE[0], lines / MAX_IMAGE_SIM_S)
    return float(min(RATE_RANGE[1], max(floor, rate)))


def first_controls(scan, tune, lever):
    """Controls for the first image. Returns only keys that change."""
    lines = int(scan["lines"])
    size = float(scan["scan_size"])
    out = {}
    if lever in IMAGE_GAIN:
        out["gain"] = IMAGE_GAIN[lever]
    elif lever in CRITICAL_GAIN:
        out["gain"] = round(GAIN_START * CRITICAL_GAIN[lever], 2)
    rate = TIP_SPEED_START / (2.0 * size)
    judges = float(scan.get("scan_rate", rate) or rate)
    out["scan_rate"] = round(clip_rate(min(rate, judges), lines), 4)
    free_v = tune.get("t_target")
    sp = scan.get("setpoint_ac")
    try:
        free_v, sp = float(free_v), float(sp)
        if free_v > 0 and not SETPOINT_BAND[0] <= sp / free_v <= SETPOINT_BAND[1]:
            out["setpoint_ac"] = round(SETPOINT_FRACTION * free_v, 4)
    except (TypeError, ValueError):
        pass
    return {k: v for k, v in out.items() if not same(scan.get(k), v)}


def next_controls(current, lever, lines):
    """Half the scan rate. The gain is not raised (0.75 of critical oscillated on the twin)."""
    out = {"scan_rate": round(clip_rate(0.5 * float(current["scan_rate"]), lines), 4)}
    return {k: v for k, v in out.items() if not same(current.get(k), v)}


def take_frame(guard, folder, include_ac=False):
    """One image with the present settings. Arrays in metres, or a Reject."""
    scan = read_scan(guard.twin)
    points, lines = int(scan["points"]), int(scan["lines"])
    w = float(scan["scan_size"])
    left, right = map(float, str(scan["aspect"]).split(":"))
    if (not np.isfinite([left, right, w]).all() or min(left, right, w) <= 0
            or not 16 <= points <= 1024 or not 16 <= lines <= 512):
        raise Reject("unsupported frame or missing scan geometry")
    dx, dy = w / points, w * right / left / lines
    folder.mkdir(parents=True)
    write_json(folder / "scan.json", scan)
    run = guard.acquire(guard.twin.image, folder, hold=False)
    arrays = save_frame(run, folder, dx, dy, include_ac)
    if any(a.shape != (lines, points) or not np.isfinite(a).all() for a in arrays.values()):
        raise Reject("incomplete frame")
    changed = not same(scan, read_scan(guard.twin))
    return dict(height=arrays["height_m"], retrace=arrays["retrace_m"], dx=dx, dy=dy,
                scan=scan, changed_during=changed, folder=folder)


def acquire_images(guard, out, lever, max_images=MAX_IMAGES, log=print, accept=None):
    """Set our controls, image, and re-image (at most max_images) until tracking passes.
    accept(frame) -> True ends the series early (the caller already has what it needs from this frame).
    Returns the best-tracking frame (or the accepted one) and a record of every image."""
    from p5_solver import tracking_mismatch_nm
    scan = read_scan(guard.twin)
    tune = read_tune(guard.twin)
    lines = int(scan["lines"])
    controls = first_controls(scan, tune, lever)
    record, frames, spent = [], [], 0.0
    current = dict(scan)
    for i in range(max_images):
        if controls:
            write_scan(guard, controls)
            current.update(controls)
        cost = lines / float(current["scan_rate"])
        if i and spent + cost > IMAGE_BUDGET_SIM_S:
            record.append(dict(image=i, skipped="time budget", projected_s=cost))
            break
        log(f"image {i + 1}: gain {current.get('gain')}, rate {current.get('scan_rate')} Hz, "
            f"setpoint {current.get('setpoint_ac')} V, about {cost:.0f} s of scan time")
        try:
            frame = take_frame(guard, out / f"image_{i + 1}")
        except Reject as exc:
            record.append(dict(image=i + 1, controls=dict(controls), error=str(exc)))
            break
        spent += cost
        mismatch, limit = tracking_mismatch_nm(frame["height"], frame["retrace"])
        relief = float(np.ptp(np.percentile(frame["height"] * 1e9, [2, 98])))
        entry = dict(image=i + 1, set=dict(controls), gain=current.get("gain"),
                     scan_rate=current.get("scan_rate"), setpoint_ac=current.get("setpoint_ac"),
                     mismatch_nm=mismatch, limit_nm=limit, relief_nm=relief,
                     passed=bool(mismatch is not None and mismatch <= limit),
                     settings_changed_during=frame["changed_during"])
        record.append(entry)
        frame.update(entry)
        frames.append(frame)
        log(f"  trace/retrace mismatch {mismatch:.2f} nm (limit {limit:.2f}), relief {relief:.1f} nm")
        if accept is not None:
            try:
                if accept(frame):
                    entry["accepted"] = frame["accepted"] = True
                    record[-1]["accepted"] = True
                    break
            except Exception:  # noqa: BLE001  an estimator error must not stop the acquisition
                pass
        if entry["passed"] or relief < 5.0:
            break       # tracked, or no relief for tracking to matter
        controls = next_controls(current, lever, lines)
        if not controls:
            break
    write_json(out / "images.json", dict(lever=lever, images=record, scan_time_s=spent))
    if not frames:
        return None, record
    best = min(frames, key=lambda f: (not f.get("accepted", False), not f["passed"],
                                      (f["mismatch_nm"] or 1e9) / max(f["limit_nm"] or 1, 1e-9)))
    return best, record
