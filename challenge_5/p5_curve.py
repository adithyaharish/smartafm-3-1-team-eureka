"""One AC approach curve after the images: shape, and radius inside the calibrated protocol.

Channels read: ZSensor, Amplitude, Phase (Deflection is legal but unused). The approach is
found from the ZSensor reversal alone. Calibration: 11 real AC240 curves at a 15 nm free
amplitude, drive at resonance, phase offset 0 (balanced_live_patched, see calibration.json).
"""

import numpy as np

from afm_client import _f32
from p5_acquire import read_tune, write_scan, write_tune
from p5_signal import approach_signature, predict, response

CURVE_CHANNELS = ("ZSensor", "Amplitude", "Phase")
CURVE_SETUP = {
    "force_dist": 30e-9,
    "velocity": 2e-7,
    "trig_ratio": 0.3,
    "sample_rate": 2000,
    "lpf": 1000,
    "dwell": 0.0,
}
CALIBRATED_LEVER = "AC240"
FREE_NM = 15.0
TUNE_TARGET_RANGE = (0.05, 5.0)     # V
EXTRAPOLATION = 0.05                # response units past the calibrated range still reported


def measured_curve(run):
    # The official Run.force_curve decodes every column. Use its endpoint and float
    # decoder, selecting only the allowed columns first.
    data = run.twin._call("GET", f"/api/runs/{run.id}/curve")["data"]
    return {k: _f32(data[k]).astype(float) for k in CURVE_CHANNELS}


def take_curve(guard, folder):
    folder.mkdir(parents=True)
    run = guard.acquire(guard.twin.force_curve, folder, **CURVE_SETUP)
    data = measured_curve(run)
    np.savez_compressed(folder / "measured.npz", **data)
    return data


def approach(data):
    z = np.asarray(data["ZSensor"], float) * 1e9
    a = np.asarray(data["Amplitude"], float) * 1e9
    p = np.asarray(data["Phase"], float)
    if not (z.shape == a.shape == p.shape and z.size >= 60 and np.isfinite(z).all()
            and np.isfinite(a).all() and np.isfinite(p).all()):
        raise ValueError("invalid curve arrays")
    turn = int(np.argmin(z))
    if turn < 30:
        raise ValueError("no approach segment before the ZSensor reversal")
    return z[:turn + 1], a[:turn + 1], p[:turn + 1]


def baseline(data):
    _, a, p = approach(data)
    n = max(8, len(a) // 20)
    return float(np.median(a[:n])), float(np.median(p[:n]))


def loose_response(data):
    """S/C in the 0.6-0.9 amplitude band, phase taken relative to the free phase.
    No requirement on the free amplitude, so it is only a shape cue."""
    _, a, p = approach(data)
    n = max(8, len(a) // 20)
    a0, p0 = np.median(a[:n]), np.median(p[:n])
    if a0 <= 0:
        raise ValueError("no free amplitude")
    r = a / a0
    c, s = response(p - p0 + 90, r)
    sel = (r >= .6) & (r < .9) & (np.abs(c) > .04)
    if sel.sum() < 12:
        raise ValueError("too few points in the 0.6-0.9 amplitude band")
    return float(np.median(s[sel] / c[sel])), float(np.mean(c[sel] > 0))


AC240_T_TARGET_V = 0.275             # 15 nm free amplitude at the twin's 54.5 nm/V (AC240)


def retune(guard, t_target_v):
    """Free amplitude target in volts, drive at resonance (t_percent 0), phase offset 0."""
    t_v = float(np.clip(t_target_v, *TUNE_TARGET_RANGE))
    write_tune(guard, {"t_target": t_v, "t_percent": 0.0})
    write_scan(guard, {"phase_offset": 0.0})
    guard.idle()
    guard.twin.tune(auto=True)          # its answer is not read
    return t_v


def calibrated_estimate(data, cal, log):
    sig = approach_signature(data)
    pred = predict(sig["response"], cal)
    lo = cal[pred["shape"]]["lo"] - EXTRAPOLATION
    hi = cal[pred["shape"]]["hi"] + EXTRAPOLATION
    within = lo <= sig["response"] <= hi
    return dict(status="estimated", calibrated=True, shape=pred["shape"],
                radius_nm=pred["radius_nm"] if within else None,
                response=sig["response"], beyond_training=pred["beyond_training"],
                confidence="medium" if not pred["beyond_training"] else "low",
                reason=("calibrated AC240 curve" if within
                        else "calibrated curve, response outside the radius range"),
                diagnostics=log)


def curve_estimate(guard, out, lever, cal):
    """Shape (and, inside the calibrated protocol, radius) from AC approach curves."""
    log = {}
    data = None
    if lever == CALIBRATED_LEVER:
        try:
            t_v = retune(guard, AC240_T_TARGET_V)
            data = take_curve(guard, out / "curve_1")
            a0, p0 = baseline(data)
            log["curve_1"] = dict(t_target_v=t_v, free_nm=a0, free_phase=p0)
            if abs(a0 - FREE_NM) > 0.3 and a0 > 0:
                t_v = retune(guard, t_v * FREE_NM / a0)       # measured sensitivity
                data = take_curve(guard, out / "curve_2")
                a0, p0 = baseline(data)
                log["curve_2"] = dict(t_target_v=t_v, free_nm=a0, free_phase=p0)
            return calibrated_estimate(data, cal, log)
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            log["calibrated_failed"] = str(exc)
    if data is None:
        data = take_curve(guard, out / "curve_loose")
    value, attractive = loose_response(data)
    shape = "punch" if value > cal["split"] else "sphere"
    log["attractive_fraction"] = attractive
    return dict(status="shape_only", calibrated=False, shape=shape, radius_nm=None,
                response=value, confidence="low",
                reason="uncalibrated curve shape (lever or protocol outside calibration)",
                diagnostics=log)
