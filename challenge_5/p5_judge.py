"""P5 judging entry: estimate tip shape, radius and half-angle from the scan the judges set.

Set AFM_TWIN_KEY in the environment.
Run:  python p5_judge.py --live
Channels used: Height (images), ZSensor, Amplitude and Phase (curves). Never Truth,
MaxForce, MinForce or NormMean, and never the params, tip or sample settings.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from uuid import uuid4

from requests import RequestException

from afm_client import Twin
from p5_acquire import SCAN_WRITES, TUNE_WRITES, Acquisition, acquire_images, infer_lever, read_scan
from p5_curve import CURVE_SETUP, curve_estimate  # noqa: F401  (CURVE_SETUP re-exported for tests)
from p5_io import read_json, write_json
from p5_solver import AGREEMENT, PRIOR_RADIUS_NM, half_angle, ladder

URL = "https://smartafm.com"
TOP_KEYS = ("status", "shape", "radius_nm", "half_angle_deg", "half_angle_source", "confidence", "route", "reason")


def clean(value):
    """JSON-safe copy: numpy to Python, non-finite numbers to None, arrays to lists."""
    import math
    import numpy as np
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def log(message):
    print(message, file=sys.stderr, flush=True)


def prior_result(reason):
    angle, source = half_angle({})
    return dict(status="prior", shape="sphere", radius_nm=PRIOR_RADIUS_NM, half_angle_deg=angle,
                half_angle_source=source, confidence="prior", route="e_prior", reason=reason,
                warnings=[], diagnostics={})


def decide(image, curve):
    """Image ladder first; a calibrated curve sets shape and radius; an uncalibrated
    curve only fills a shape the image could not resolve."""
    res = {k: v for k, v in image.items()}
    warnings = list(image.get("warnings", []))
    if curve and curve.get("shape") in ("sphere", "punch"):
        same_shape = curve["shape"] == image["shape"]
        if curve.get("calibrated"):
            if not same_shape and image["route"] != "e_prior":
                warnings.append(f"image shape {image['shape']} replaced by the calibrated curve's "
                                f"{curve['shape']}")
            res["shape"] = curve["shape"]
            if curve.get("radius_nm") is not None:
                agree = (same_shape and image["confidence"] == "high"
                         and abs(curve["radius_nm"] / image["radius_nm"] - 1) <= AGREEMENT)
                res.update(status="estimated", radius_nm=float(curve["radius_nm"]),
                           confidence="high" if agree else curve["confidence"],
                           route="curve_calibrated" + ("+image" if agree else ""),
                           reason=curve["reason"] + (", image agrees" if agree else ""))
            else:
                warnings.append(curve["reason"] + ", radius from the image")
        elif image["route"].startswith(("d_", "e_")):
            res["shape"] = curve["shape"]
            warnings.append("shape from an uncalibrated curve")
        elif not same_shape:
            warnings.append(f"uncalibrated curve suggests {curve['shape']}, image kept")
    elif curve:
        warnings.append("curve: " + str(curve.get("reason")))
    res["warnings"] = warnings
    res["tip_radius_m"] = res["radius_nm"] * 1e-9
    res["methods"] = {"image": image, "curve": curve}
    return res


def judge(twin, out, take_curve=True, max_images=3):
    t0 = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    guard = Acquisition(twin)
    guard.idle()
    # Only restore controls touched by this protocol, including autotune changes.
    groups = {"scan": SCAN_WRITES + ("drive_freq", "drive_amp"), "tune": TUNE_WRITES}
    if take_curve:
        groups["force"] = tuple(CURVE_SETUP)
    settings = twin.settings()
    before = {g: {k: settings[g][k] for k in keys if k in settings[g]}
              for g, keys in groups.items() if g in settings}
    try:
        return estimate(guard, out, take_curve, max_images, t0)
    finally:
        try:
            current = twin.settings()
            restore = {g: {k: v for k, v in values.items() if current[g].get(k) != v}
                       for g, values in before.items()}
            if any(restore.values()):
                Acquisition(twin).idle()
                twin.set(**restore)
        except (RuntimeError, RequestException, KeyError, ValueError, TypeError, OSError):
            log("Warning: could not restore settings. Check SmartAFM before the next run.")


def estimate(guard, out, take_curve, max_images, t0):
    start = read_scan(guard.twin)
    write_json(out / "scan_given.json", start)
    lever = infer_lever(start.get("drive_freq"))
    log(f"P5: lever {lever or 'unknown'} (from drive frequency), scan {start.get('scan_size')} m, "
        f"{start.get('points')} x {start.get('lines')} px")
    frame, images = acquire_images(guard, out, lever, max_images=max_images, log=log)
    if frame is None:
        image = prior_result("no usable image")
    else:
        image = ladder(frame["height"], frame["dx"], frame["dy"], frame["retrace"])
        image["image_used"] = frame["image"]
        if frame.get("settings_changed_during"):
            image.setdefault("warnings", []).append("scan settings changed during the image used")
    image = clean(image)
    write_json(out / "image_estimate.json", image)
    log(f"image: {image['route']} -> {image['shape']} {image['radius_nm']:.1f} nm ({image['confidence']})")
    curve = None
    if take_curve:
        try:
            cal = read_json(Path(__file__).with_name("calibration.json"))["curve"]
            curve = clean(curve_estimate(guard, out, lever, cal))
            log(f"curve: {curve['shape']} ({'calibrated' if curve.get('calibrated') else 'uncalibrated'})"
                + (f", {curve['radius_nm']:.1f} nm" if curve.get("radius_nm") is not None else ""))
        except (OSError, KeyError, TypeError, ValueError, RuntimeError, RequestException) as exc:
            curve = dict(status="failed", shape=None, reason=str(exc))
            log("curve failed: " + str(exc))
    result = decide(image, curve)
    result["images"] = images
    result["lever_inferred"] = lever
    result["wall_time_s"] = round(time.monotonic() - t0, 1)
    result = clean(result)
    write_json(out / "p5_result.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--out", type=Path, default=Path("p5_run_" + uuid4().hex[:12]))
    parser.add_argument("--no-curve", action="store_true", help="images only, no AC approach curve")
    parser.add_argument("--max-images", type=int, default=3, choices=(1, 2, 3))
    parser.add_argument("--phase-curve", action="store_true", help=argparse.SUPPRESS)  # old flag, no effect
    args = parser.parse_args(argv)
    key = os.environ.get("AFM_TWIN_KEY", "").strip()
    if not key:
        print("Set AFM_TWIN_KEY in your environment.", file=sys.stderr)
        return 1
    try:
        result = judge(Twin(URL, key=key), args.out, take_curve=not args.no_curve,
                       max_images=args.max_images)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, RequestException) as exc:
        print("P5 stopped:", str(exc).replace(key, "[redacted]"), file=sys.stderr)
        return 1
    print(json.dumps({k: result.get(k) for k in TOP_KEYS}, allow_nan=False))
    log(f"Saved {args.out / 'p5_result.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
