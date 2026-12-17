"""Offline, experimental P5 readout for the archived AC240 operating point.

Measured inputs only. The calibration fit and labels are handled by p5_replay.py.
Angles describe visible walls. No true tip, profile or hidden force enters inference.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def checked(a, dim):
    a = np.asarray(a, float)
    require(a.ndim == dim and a.size and np.isfinite(a).all(), "invalid measured data")
    return a


def response(phi, r, phi0=90.0):
    # Both quadratures divided by the drive. This assumes phase lag in degrees.
    t, t0 = np.deg2rad(phi), np.deg2rad(phi0)
    return r * np.cos(t0) - np.cos(t), np.sin(t) - r * np.sin(t0)


def signature(h, b, a, ar, p, pr, free_nm=15.0, sp=0.8):
    """Aligned arrays in nm and degrees, phase offset zero and resonant drive."""
    h, b, a, ar, p, pr = [checked(z, 2) for z in (h, b, a, ar, p, pr)]
    require(all(z.shape == h.shape for z in (b, a, ar, p, pr)), "mismatched shapes")
    require(min(h.shape) >= 8 and min(a.min(), ar.min()) > 0, "short or invalid frame")
    mask = (
        (np.abs(h - b - np.median(h - b)) < 0.2)
        & (np.abs(a - free_nm * sp) < 0.25)
        & (np.abs(ar - free_nm * sp) < 0.25)
    )
    require(
        mask.sum() >= max(64, 0.15 * h.size) and np.mean(mask.any(axis=1)) > 0.7,
        "insufficient settled pixels",
    )
    x = ((p + pr) / 2)[mask]
    med = float(np.median(x))
    iad = float(np.median(np.abs(x - med)))
    mismatch = float(abs(np.median(p[mask]) - np.median(pr[mask])))
    c, s = response(med, sp)
    require(
        92 < med < 130 and c > 0.04 and s > 0 and iad < 2 and mismatch < 0.5,
        "phase outside calibration",
    )
    extreme = float(np.mean((a > 1.2 * free_nm) | (ar > 1.2 * free_nm)))
    return {
        "phase_deg": med,
        "phase_mad_deg": iad,
        "stable_pixels": int(mask.sum()),
        "phase_direction_gap_deg": mismatch,
        "stable_fraction": float(mask.mean()),
        "response": float(s / c),
        "extreme_fraction": extreme,
        "amplitude_peak_nm": float(max(np.max(a), np.max(ar))),
    }


def curve_signature(z, a, p):
    """AC240 near resonance, approach only, nm and degrees. No absolute height."""
    z, a, p = [checked(v, 1) for v in (z, a, p)]
    require(
        len(z) == len(a) == len(p) and len(z) >= 60 and z[0] > z[-1] and a.min() > 0, "bad approach"
    )
    n = max(8, len(a) // 20)
    a0, p0 = np.median(a[:n]), np.median(p[:n])
    require(
        14.6 < a0 < 15.4 and abs(p0 - 90) < 1 and np.ptp(a[:n]) < 0.5 and np.ptp(p[:n]) < 2,
        "requires a stable 15 nm free baseline near resonance",
    )
    r = a / a0
    c, s = response(p - p0 + 90, r)
    bands = []
    for lower, upper in ((0.60, 0.70), (0.70, 0.80), (0.80, 0.90)):
        sel = (r >= lower) & (r < upper) & (c > 0.04) & (s > 0)
        require(sel.sum() >= 6, "missing approach band")
        bands.append(float(np.median(s[sel] / c[sel])))
    return {
        "response": float(np.mean(bands)),
        "bands": bands,
        "free_nm": float(a0),
        "free_phase_deg": float(p0),
    }


def approach_signature(data):
    """Separate approach and return from the measured ZSensor reversal alone."""
    z, a, phase = (checked(data[k], 1) for k in ("ZSensor", "Amplitude", "Phase"))
    require(z.shape == a.shape == phase.shape, "different curve lengths")
    z, a = z * 1e9, a * 1e9
    turn = int(np.argmin(z))
    require(
        0.45 * len(z) < turn < 0.55 * len(z)
        and np.all(np.diff(z[: turn + 1]) < 0)
        and np.all(np.diff(z[turn:]) > 0)
        and max(abs(z[0] - z[turn] - 30), abs(z[-1] - z[turn] - 30)) < 1,
        "expected a single 30 nm approach and return",
    )
    return curve_signature(z[: turn + 1], a[: turn + 1], phase[: turn + 1])


def angle_mode(drops, ds):
    # Ignore the plateau. Look for the dominant repeated steep descent, rather
    # than a single largest slope that can come from a transient.
    w = np.degrees(np.arctan2(ds, drops))
    w0 = w[(w > 0) & (w < 55)]
    if w0.size < 24:
        return None
    hist = np.histogram(w0, np.arange(0, 90, 0.1) - 0.05)[0]
    hist = gaussian_filter1d(hist.astype(float), 5.0)
    peak = np.where((hist[1:-1] > hist[:-2]) & (hist[1:-1] > hist[2:]))[0] + 1
    use = peak[(peak / 10 > 5) & (peak / 10 < min(45, np.percentile(w, 2) + 10))]
    if not len(use):
        return None
    mode = use[np.argmax(hist[use])] / 10
    sel = abs(w - mode) < 1.0
    if sel.sum() < max(12, 0.005 * w.size) or np.mean(sel.any(axis=1)) < 0.25:
        return None
    return float(np.median(w[sel]))


def period(h, dx, dy):
    """Measure the repeating distance perpendicular to the grating in nm."""
    from p5_fold import frequency

    _, _, f, power, _ = frequency(h)
    pitch = float(1 / max(1e-12, np.hypot(f[0] / (h.shape[1] * dx), f[1] / (h.shape[0] * dy))))
    return pitch, power, f


def flank(h, b, dx, dy):
    """Height-only periodic flank candidate. Spacings and heights in nm."""
    h, b = checked(h, 2), checked(b, 2)
    require(
        h.shape == b.shape and min(h.shape) >= 8 and 0 < dx < 500 and 0 < dy < 500, "invalid grid"
    )
    relief = np.ptp(np.percentile(h, [2, 98]))
    if relief < 5:
        return {"reason": "flat or too little relief", "candidate_deg": None}
    pitch, power, f = period((h + b) / 2, dx, dy)
    ds = abs(f[0] / h.shape[1]) * pitch
    out = {"pitch_nm": pitch, "power": power, "candidate_deg": None}
    if power < 0.18 or abs(f[0]) < 2.15 or ds < 0.5 * dx or pitch < 7 * ds:
        return dict(out, reason="unresolved or weak period")
    tr, rt = -np.diff(h, axis=1), -np.diff(b[:, ::-1], axis=1)
    down = np.vstack([tr, rt])
    pooled, trace, retrace = (angle_mode(d, ds) for d in (down, tr, rt))
    agreement = trace is not None and retrace is not None and abs(trace - retrace) <= 2
    out.update(
        candidate_deg=pooled,
        trace_deg=trace,
        retrace_deg=retrace,
        direction_agreement=agreement,
        reason="apparent flank only, tip-limited imaging unproven"
        if agreement
        else "scan directions disagree or lack support",
    )
    return out


def predict(t, model):
    shape = "sphere" if t < model["split"] else "punch"
    fit = model[shape]
    est = float(np.exp(fit["slope"] * t + fit["intercept"]))
    return {
        "shape": shape,
        "radius_nm": est,
        "beyond_training": bool(t < fit["lo"] or t > fit["hi"]),
    }


def image_file(path):
    with np.load(path, allow_pickle=False) as a:
        h, b, dx, dy, amp, ar = (
            np.asarray(a[k], float) * 1e9
            for k in ("height_m", "retrace_m", "dx_m", "dy_m", "amplitude_m", "retrace_amplitude_m")
        )
        require(dx.ndim == dy.ndim == 0, "expected scalar pixel spacings")
        return h, b, float(dx), float(dy), amp, ar, a["phase_deg"], a["retrace_phase_deg"]


def analyze(path, calibration, *, probe, free_nm, sp, free_phase_deg, phase_offset_deg):
    # Caller supplies independently established acquisition conditions.
    require(
        probe == "AC240"
        and abs(free_nm - 15) < 0.15
        and abs(sp - 0.8) < 0.001
        and abs(free_phase_deg - 90) < 0.3
        and abs(phase_offset_deg) < 0.01,
        "unmatched probe, drive, free phase, offset or setpoint",
    )
    h, b, dx, dy, a, ar, p, pr = image_file(path)
    require(
        h.shape == (32, 256) and abs(dx * 256 - 1000) < 1 and abs(dy * 32 - 250) < 1,
        "unmatched image scale",
    )
    wall = flank(h, b, dx, dy)
    sig = signature(h, b, a, ar, p, pr, free_nm, sp)
    tmp = predict(sig["response"], calibration)
    reason = []
    if sig["extreme_fraction"] > 0:
        reason.append("amplitude excursion")
    if not wall.get("candidate_deg") or wall["power"] < 0.22:
        reason.append("insufficient periodic support")
    if "pitch_nm" in calibration:
        # Match the measured period in BOTH directions. Flank angle disagreement
        # affects any angle interpretation, not this phase-based radius check.
        for name, height in (("trace", h), ("retrace", b)):
            pitch, power, _ = period(height, dx, dy)
            wall[name + "_pitch_nm"] = pitch
            if abs(pitch - calibration["pitch_nm"]) > 2 or power < 0.22:
                reason.append(name + " period outside calibration")
    if tmp["beyond_training"] or not 10 <= tmp["radius_nm"] <= 45:
        reason.append("outside calibration support")
    return {
        "status": "withhold" if reason else "experimental",
        "warnings": reason,
        "shape": None if reason else tmp["shape"],
        "radius_nm": None if reason else tmp["radius_nm"],
        "half_angle_deg": None,
        "diagnostic_candidate": tmp,
        "flank": wall,
        "signature": sig,
    }


def main():
    app = argparse.ArgumentParser(description=__doc__)
    app.add_argument("image", type=Path)
    app.add_argument("--probe", required=True)
    for k in ("free-nm", "sp", "free-phase-deg", "phase-offset-deg"):
        app.add_argument("--" + k, type=float, required=True)
    args = vars(app.parse_args())
    try:
        cal = json.loads(Path(__file__).with_name("calibration.json").read_text())["image"]
        ans = analyze(args.pop("image"), cal, **args)
    except (KeyError, ValueError, OSError) as e:
        ans = {
            "status": "withhold",
            "warnings": [str(e)],
            "shape": None,
            "radius_nm": None,
            "half_angle_deg": None,
        }
    print(json.dumps(ans, indent=2, allow_nan=False))
    return 2 if ans["status"] == "withhold" else 0


if __name__ == "__main__":
    raise SystemExit(main())
