"""P5 judging entry: estimate tip shape, radius and half-angle from the scan the judges set.

Paste the judges' key into API_KEY below (it takes priority over env AFM_TWIN_KEY).
Run:  python p5_judge.py --live
Channels used: Height (images), ZSensor, Amplitude and Phase (curves). Never Truth,
MaxForce, MinForce or NormMean, and never the params, tip or sample settings.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from uuid import uuid4

from requests import RequestException

from afm_client import Twin
from p5_acquire import (Acquisition, SCAN_WRITES, acquire_images, infer_lever, read_scan, read_tune, write_scan,
                        write_tune)
from p5_curve import CURVE_SETUP, curve_estimate  # noqa: F401  (CURVE_SETUP re-exported for tests)
from p5_io import read_json, write_json
from p5_solver import AGREEMENT, PRIOR_RADIUS_NM, half_angle, ladder
import p5_edges

# The judges replace this. Never commit a real key.
API_KEY = ""
URL = "https://smartafm.com"
TOP_KEYS = ("status", "shape", "radius_nm", "half_angle_deg", "confidence", "route", "reason")
# Catalogue tip radius of each probe as the twin loads it (Parameters > Lever & tip, defaults on choosing the
# probe; checked 17 Dec 2026). Used only when no image or curve route resolves the radius, in place of a
# single 25 nm prior; the lever itself is inferred from the drive frequency, so no tip setting is read.
LEVER_PRIOR_RADIUS_NM = {"AC240": 25.0, "AC160": 7.0, "AC55": 7.0}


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


# Force-curve response (dissipative / conservative, S/C): what it says about the shape, and how firmly.
# Twin, 17 Dec, eight known tips: spheres 0.06 to 0.50, punches 0.89 to 1.15, and one sphere (10 nm, 30 deg, on
# TipCheck) at 0.81. So only a clear value decides the shape; between the two limits the image decides.
SC_SPHERE_BELOW = 0.60
SC_PUNCH_ABOVE = 0.90
RADIUS_AGREE = 0.35       # image and calibrated curve are averaged when their radii agree this closely


def curve_shape(curve):
    """('sphere' | 'punch' | None, firm) from a curve result: firm when the response is clear of the
    undecided band."""
    if not curve or curve.get("shape") not in ("sphere", "punch"):
        return None, False
    r = curve.get("response")
    try:
        r = float(r)
    except (TypeError, ValueError):
        return curve["shape"], False
    if r <= SC_SPHERE_BELOW:
        return "sphere", True
    if r >= SC_PUNCH_ABOVE:
        return "punch", True
    return curve["shape"], False


def decide_edges(edges, curve, lever, fallback):
    """Combine the edge-profile image estimate with the force curve.

    Shape: the image when its profile settles it; otherwise a firm curve; otherwise the image's better fit.
    Radius: the image's radius for that shape. On gratings a calibrated curve of the same shape that agrees
    within RADIUS_AGREE is averaged in (geometric mean): the two are independent measurements. Where they
    disagree the image stands: its radius is geometry, the curve's is a calibration made on lamellar samples
    (it read a 45 nm sphere as 12 nm on the blazed sample).
    Half-angle: the image's (measured where the flank is in the image, else the catalogue 20 deg).
    With no image estimate (flat or smooth surface): a calibrated curve, else the lever's catalogue tip."""
    warnings = []
    c_shape, c_firm = curve_shape(curve)
    c_radius = curve.get("radius_nm") if (curve and curve.get("calibrated")) else None
    if edges and edges.get("status") == "estimated":
        shape, basis = edges["shape"], edges.get("shape_basis", "none")
        alt = edges.get("radius_alt") or {}
        if c_shape and c_shape != shape:
            if c_firm and (basis != "profile") and c_shape in alt:
                warnings.append(f"image alone reads {shape}; the force curve (S/C {curve.get('response'):.2f}) "
                                f"says {c_shape} and the image cannot tell the two apart here")
                shape = c_shape
            else:
                warnings.append(f"force curve suggests {c_shape} (S/C {curve.get('response')}), image kept")
        radius = float(edges["radius_nm"] if shape == edges["shape"] else alt[shape])
        route, conf = "g_edges", edges.get("confidence", "low")
        reason = edges.get("reason", "tip profile from image edges")
        if (c_radius is not None and c_shape == shape and edges.get("sample_class") == "grooves"
                and abs(math.log(float(c_radius) / radius)) <= math.log(1.0 + RADIUS_AGREE)):
            radius = math.sqrt(radius * float(c_radius))
            route, conf = "g_edges+curve", "high"
            reason += f"; calibrated curve agrees ({float(c_radius):.1f} nm), geometric mean taken"
        elif c_radius is not None and c_shape == shape:
            warnings.append(f"calibrated curve reads {float(c_radius):.1f} nm; image radius kept "
                            f"({'different sample class' if edges.get('sample_class') != 'grooves' else 'they disagree'})")
        if shape != edges["shape"] and conf == "high":
            conf = "medium"
        res = dict(status="estimated", shape=shape, radius_nm=radius,
                   half_angle_deg=float(edges["half_angle_deg"]), half_angle_source=edges["half_angle_source"],
                   confidence=conf, route=route, reason=reason, sample_class=edges.get("sample_class"))
    elif c_radius is not None and c_shape:
        res = dict(status="estimated", shape=c_shape, radius_nm=float(c_radius),
                   half_angle_deg=float(fallback.get("half_angle_deg", 20.0)),
                   half_angle_source=fallback.get("half_angle_source", "catalogue"),
                   confidence=curve.get("confidence", "medium"), route="curve_calibrated",
                   reason=curve.get("reason", "calibrated curve") + "; no edge in the image")
    else:
        res = {k: fallback[k] for k in ("status", "shape", "radius_nm", "half_angle_deg", "half_angle_source",
                                        "confidence", "route", "reason") if k in fallback}
        if c_shape and (c_firm or fallback.get("route", "").startswith(("d_", "e_"))):
            if c_shape != res.get("shape"):
                warnings.append("shape from the force curve")
            res["shape"] = c_shape
        if lever in LEVER_PRIOR_RADIUS_NM and str(res.get("route", "")).startswith("e_"):
            res["radius_nm"] = LEVER_PRIOR_RADIUS_NM[lever]
    res["warnings"] = warnings
    res["tip_radius_m"] = float(res["radius_nm"]) * 1e-9
    res["methods"] = {"edges": edges, "image_ladder": fallback, "curve": curve}
    return res


def decide(image, curve):
    """(v1, kept for the old replay scripts) Image ladder first; a calibrated curve sets shape and radius; an
    uncalibrated curve only fills a shape the image could not resolve."""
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
                res.update(radius_nm=float(curve["radius_nm"]),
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
    start = read_scan(twin)
    write_json(out / "scan_given.json", start)
    lever = infer_lever(start.get("drive_freq"))
    log(f"P5: lever {lever or 'unknown'} (from drive frequency), scan {start.get('scan_size')} m, "
        f"{start.get('points')} x {start.get('lines')} px")
    tune0 = read_tune(twin)                     # the lever as the judges left it: put back at the end
    edges_seen = {}

    def edges_of(fr):
        e = p5_edges.estimate(fr["height"] * 1e9, fr["retrace"] * 1e9, fr["dx"] * 1e9, fr["dy"] * 1e9)
        edges_seen[str(fr.get("folder"))] = e
        return e

    def good_enough(fr):                        # a clear edge profile needs no slower repeat of the image
        e = edges_of(fr)
        return e.get("status") == "estimated" and e.get("confidence") in ("high", "medium")

    frame, images = acquire_images(guard, out, lever, max_images=max_images, log=log, accept=good_enough)
    edges = None
    if frame is None:
        image = prior_result("no usable image")
    else:
        try:
            edges = edges_seen.get(str(frame.get("folder"))) or edges_of(frame)
        except Exception as exc:  # noqa: BLE001  the edge estimate must never stop the run
            edges = dict(status="none", reason="edge estimator failed: " + str(exc))
        if edges.get("status") == "estimated":
            image = prior_result("superseded by the edge-profile estimate")
        else:
            try:
                image = ladder(frame["height"], frame["dx"], frame["dy"], frame["retrace"])
            except Exception as exc:  # noqa: BLE001  an answer is always written
                image = prior_result("image ladder failed: " + str(exc))
        image["image_used"] = frame["image"]
        if frame.get("settings_changed_during"):
            image.setdefault("warnings", []).append("scan settings changed during the image used")
    if image.get("route") == "e_prior" and lever in LEVER_PRIOR_RADIUS_NM:
        image["radius_nm"] = LEVER_PRIOR_RADIUS_NM[lever]
        image["reason"] = f"{image.get('reason', 'prior')}; catalogue radius of the {lever} probe"
    image = clean(image)
    edges = clean(edges) if edges else None
    write_json(out / "image_estimate.json", dict(edges=edges, ladder=image))
    if edges and edges.get("status") == "estimated":
        log(f"image edges ({edges.get('sample_class')}): {edges['shape']} {edges['radius_nm']:.1f} nm, half-angle "
            f"{edges['half_angle_deg']:.1f} deg ({edges['half_angle_source']}), {edges['confidence']}")
    else:
        log(f"image edges: {(edges or {}).get('reason', 'none')}; ladder: {image['route']} -> {image['shape']} "
            f"{image['radius_nm']:.1f} nm ({image['confidence']})")
    curve = None
    if take_curve:
        try:
            cal = read_json(Path(__file__).with_name("calibration.json"))["curve"]
            curve = clean(curve_estimate(guard, out, lever, cal))
            log(f"curve: {curve['shape']} ({'calibrated' if curve.get('calibrated') else 'uncalibrated'})"
                + (f", {curve['radius_nm']:.1f} nm" if curve.get("radius_nm") is not None else ""))
        except Exception as exc:  # noqa: BLE001  the curve is optional evidence: an answer is always written
            curve = dict(status="failed", shape=None, reason=str(exc))
            log("curve failed: " + str(exc))
    result = decide_edges(edges, curve, lever, image)
    # leave the instrument as it was found: the judges' scan controls, their tune target, and a fresh tune
    try:
        back = {k: start[k] for k in SCAN_WRITES if k in start}
        if back:
            write_scan(guard, back)
        if tune0:
            write_tune(guard, tune0)
        guard.idle()
        guard.twin.tune(auto=True)              # its answer is not read
        result["restored"] = True
    except Exception as exc:  # noqa: BLE001
        result["restored"] = False
        result.setdefault("warnings", []).append("could not restore the scan and tune settings: " + str(exc))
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
    key = API_KEY.strip() or os.environ.get("AFM_TWIN_KEY", "").strip()
    if not key:
        print("Paste the key into API_KEY in p5_judge.py or set AFM_TWIN_KEY.", file=sys.stderr)
        return 1
    try:
        result = judge(Twin(URL, key=key), args.out, take_curve=not args.no_curve,
                       max_images=args.max_images)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, RequestException) as exc:
        print("P5 stopped:", str(exc).replace(key, "[redacted]"), file=sys.stderr)
        return 1
    print(json.dumps({k: result.get(k) for k in TOP_KEYS}, allow_nan=False))
    print("Saved", args.out / "p5_result.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
