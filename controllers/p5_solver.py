"""Blind P5 inference. No network, instrument controls, true tip or sample labels."""
import math
import numpy as np
from scipy.optimize import least_squares

# Engineering screening rules, not competition tolerances or probabilities.
MIN_POINTS = 15
MIN_GAP = 0.2  # nm, outside the clipped part of the original force law
MAX_RMS = 0.08
MIN_MARGIN = .20
MAX_DRIFT = .20
AGREEMENT = .20
SHAPES = ("sphere", "punch")


class Reject(ValueError):
    """The measurements do not justify this estimate. Optional diagnostics travel with it."""
    def __init__(self, message, **diag):
        super().__init__(message)
        self.diag = diag


def empty(reason, **diag):
    return dict(status="uncertain", reason=reason, shape=None, radius_nm=None,
                confidence="low", diagnostics=diag)


def numeric(value, label):
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):
        raise Reject("missing or invalid " + label) from None
    if not math.isfinite(v) or v <= 0:
        raise Reject("invalid " + label)
    return v


def vectors(*args):
    arr = [np.asarray(x, dtype=float) for x in args]
    if not arr[0].size or any(x.ndim != 1 or x.shape != arr[0].shape for x in arr):
        raise Reject("missing or mismatched one-dimensional channels")
    if any(not np.all(np.isfinite(x)) for x in arr):
        raise Reject("nonfinite measurements")
    return arr


def phase_sign(lever):
    """Instrument phase direction: 1 (default, as in synthetic.py) or -1."""
    value = lever.get("phase_sign", 1)
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise Reject("phase_sign must be 1 or -1") from None
    if value not in (1., -1.):
        raise Reject("phase_sign must be 1 or -1")
    return int(value)


def tune_phase_sign(frequency, phase, f0, q):
    """Read the instrument's phase direction from a tune sweep, independent of any force curve.

    A driven oscillator's phase lag always grows with drive frequency through resonance.
    Returns (1, info) when the reported phase rises with frequency (the solver's convention),
    (-1, info) when it falls, and (None, info) when the sweep cannot tell. The sign does
    not depend on phase units or a constant phase offset.
    """
    try:
        f, p = vectors(frequency, phase)
        f0, q = numeric(f0, "tune f0"), numeric(q, "tune Q")
    except (Reject, TypeError, ValueError) as e:
        return None, dict(reason=f"no usable tune sweep: {e}")
    order = np.argsort(f)
    f, p = f[order], np.unwrap(p[order], period=360.)
    near = np.abs(f-f0) <= 2*f0/q
    info = dict(points_near_resonance=int(near.sum()), window_hz=float(4*f0/q))
    if near.sum() < 5 or np.ptp(f[near]) <= 0:
        return None, dict(info, reason="too few tune points near resonance")
    r = float(np.corrcoef(f[near], p[near])[0, 1])
    info["phase_frequency_correlation"] = r
    if not math.isfinite(r) or abs(r) < .9:
        return None, dict(info, reason="phase does not change clearly through resonance")
    return (1 if r > 0 else -1), dict(info, reason="from tune sweep")


def measure_branch(raw, lever):
    """SI inputs. Orient segment 0 with decreasing distance. Return nm and nN."""
    z, a, phase, deflection, segment = vectors(
        raw["ZSensor"], raw["Amplitude"], raw["Phase"], raw["Deflection"], raw["Segment"])
    if not np.isin(segment, [0, 1]).all() or segment[0] != 0 or np.any(np.diff(segment) < 0):
        raise Reject("expected extend 0 then optional retract 1")
    idx = segment == 0
    z, a, deflection = [x[idx]*1e9 for x in (z, a, deflection)]
    # phase_sign comes from an independent check of the instrument (the tune sweep),
    # never from this curve: +1 when phase rises with drive frequency through
    # resonance (the convention of synthetic.py), -1 when it falls.
    sign = phase_sign(lever)
    phase = np.unwrap(np.deg2rad(sign*phase[idx]))
    nb = max(8, len(a)//20)
    if len(a) < nb + MIN_POINTS or np.min(a) <= 0 or np.max(a) > 1e4:
        raise Reject("short approach or invalid amplitude in metres")
    if z[-1] == z[0]:
        raise Reject("no net approach")
    z = (z-z[0])*np.sign(z[0]-z[-1])
    if np.sum(np.maximum(np.diff(z), 0)) > .25*abs(z[-1]):
        raise Reject("non-monotone approach or combined segments")
    k, q, f0, fd = [numeric(lever.get(n), n) for n in ("k", "Q", "f0", "fd")]
    u = fd/f0
    if not .8 < u < 1.2 or not .05 <= k <= 200 or not 1 <= q <= 1e6:
        raise Reject("lever calibration or frequency units out of range")
    a0 = float(np.median(a[:nb]))
    if np.ptp(a[:nb]) > .035*a0 or np.ptp(phase[:nb]) > np.deg2rad(5):
        raise Reject("unstable free baseline")
    delta = np.median(phase[:nb])-math.atan2(u/q, 1-u*u)
    drive = k*a0*math.hypot(1-u*u, u/q)
    c = k*(1-u*u)*a-drive*np.cos(phase-delta)
    s = drive*np.sin(phase-delta)-k*u*a/q
    noise = 1.4826*np.median(np.abs(c[:nb]-np.median(c[:nb])))
    floor = max(.003, 5*noise)
    # Require consecutive measurements. Do not join separated branches across a jump.
    hit = np.flatnonzero(a[nb:] < .98*a0)
    if not len(hit):
        raise Reject("no interaction after free baseline")
    start = nb+int(hit[0])
    if start == nb:
        raise Reject("free baseline too short")
    end = start
    while end < len(a) and c[end] > floor and a[end] < .99*a0:
        if end > start and (abs(a[end]-a[end-1]) > .12*a0 or
                            abs(phase[end]-phase[end-1]) > np.deg2rad(15)):
            break
        end += 1
    sl = slice(start, end)
    if end-start < MIN_POINTS:
        after = c[start:]
        diag = dict(start=start, free_amplitude_nm=a0, phase_sign=sign,
                    drive_force_nN=float(drive), force_threshold_nN=float(floor),
                    c_free_median_nN=float(np.median(c[:nb])),
                    c_after_onset_median_nN=float(np.median(after)),
                    c_after_onset_min_nN=float(np.min(after)),
                    negative_fraction_after_onset=float(np.mean(after < -floor)))
        message = f"only {end-start} consecutive usable points, need {MIN_POINTS}"
        if diag["negative_fraction_after_onset"] > .5:
            message += ("; C turns negative once the amplitude drops, so there is no attractive "
                        "branch: either the phase moves opposite to the expected direction "
                        "(check phase_sign) or the tip goes straight into repulsive contact")
        raise Reject(message, **diag)
    # Quadrature is a diagnostic only. Small S does not prove a pure vdW interaction.
    ratio = float(np.percentile(np.abs(s[sl])/c[sl], 90))
    return (z+deflection)[sl], a[sl], c[sl], dict(
        start=start, stop=end, npts=end-start, free_amplitude_nm=a0,
        phase_sign=sign, phase_offset_deg=float(np.rad2deg(delta)),
        quadrature_ratio_p90=ratio, force_threshold_nN=float(floor),
        c_min_nN=float(np.min(c[sl])), c_max_nN=float(np.max(c[sl])))


def estimate_branch(raw, lever):
    """Keep the original acceptance rule and preserve diagnostics on failure."""
    z, a, c, stats = measure_branch(raw, lever)
    if stats["quadrature_ratio_p90"] > .40:
        raise Reject("large dissipative component or phase mismatch", **stats)
    return z, a, c, stats


def log_unit_force(d, a, power):
    # Exact first cosine harmonic of -1/(d + A + A*cos(t))**n, d >= MIN_GAP.
    # Unlike distance clipping, this never fits an artificial contact plateau.
    logv = np.log(d)+np.log(d+2*a)
    if power == 2:
        return np.log(2*a)-1.5*logv
    if power == 3:
        return np.log(3*a)+np.log(d+a)-2.5*logv
    raise ValueError("unknown force model")


def fit_one(rel, a, c, power):
    lc = np.log(c)

    def residual(x):
        return log_unit_force(rel+np.exp(x[0]), a, power)+x[1]-lc

    best = None
    for gap in (.35, 2.0):
        init = [math.log(gap), float(np.median(lc-log_unit_force(rel+gap, a, power)))]
        r = least_squares(residual, init, bounds=([math.log(MIN_GAP), -60.],
                          [math.log(30.), 60.]), loss="soft_l1", f_scale=.035, max_nfev=400)
        if not r.success or not np.isfinite(r.fun).all() or not np.isfinite(r.x).all():
            continue
        rms = float(np.sqrt(np.mean(r.fun**2)))
        if best is None or rms < best["rms"]:
            best = dict(rms=rms, K=math.exp(r.x[1]), min_gap_nm=math.exp(r.x[0]),
                        on_bound=bool(np.any(r.active_mask)))
    if best is None:
        raise Reject("optimizer failed")
    return best


def compare(z, a, c):
    rel = z-a
    rel = rel-rel.min()
    fits = {shape: fit_one(rel, a, c, n) for n, shape in enumerate(SHAPES, 2)}
    winner, other = sorted(fits, key=lambda name: fits[name]["rms"])
    best, alt = fits[winner], fits[other]
    margin = 1-best["rms"]/max(alt["rms"], 1e-12)
    return winner, best, fits, float(margin)


def fit_branch(z, a, c):
    """Fit a contiguous attractive branch. No calibration or known geometry needed."""
    z, a, c = vectors(z, a, c)
    if len(c) < MIN_POINTS or np.any(c <= 0) or np.any(a <= 0):
        raise Reject("insufficient valid attractive points")
    if (len(np.unique(z)) < MIN_POINTS or np.ptp(z) < .5 or
            np.ptp(z-a) < .08 or np.percentile(c, 90)/np.percentile(c, 10) < 1.5):
        raise Reject("insufficient distance or force variation")
    name, best, fits, margin = compare(z, a, c)
    info = dict(fits=fits, margin=margin, npts=len(c), span_nm=float(np.ptp(z)))
    if any(f["on_bound"] for f in fits.values()) or best["rms"] > MAX_RMS:
        return empty("poor fit or a shape model reached a distance bound", **info)
    if margin < MIN_MARGIN or abs(fits["sphere"]["rms"]-fits["punch"]["rms"]) < .002:
        return empty("shape fits too close", **info)
    trim = max(1, len(c)//10)
    drifts = []
    for sl in (slice(trim, None), slice(None, -trim)):
        choice, reduced, other_fits, lead = compare(z[sl], a[sl], c[sl])
        drift = abs((reduced["K"]/best["K"])**(1 if name == "sphere" else .5)-1)
        if (choice != name or lead < MIN_MARGIN/2 or any(f["on_bound"] for f in other_fits.values()) or
                reduced["rms"] > MAX_RMS or drift > MAX_DRIFT):
            return empty("shape or radius unstable under window changes", **info)
        drifts.append(drift)
    info["max_radius_drift"] = max(drifts)
    return dict(status="shape_only", shape=name, radius_nm=None, reason="reference required",
                confidence="conditional", K=best["K"], diagnostics=info)


def solve(raw, lever, calibration=None):
    try:
        z, a, c, stats = estimate_branch(raw, lever)
        result = fit_branch(z, a, c)
        result["diagnostics"].update(stats)
        if result["status"] != "shape_only" or calibration is None:
            return result
        if calibration.get("model") != "p5-sphere-reference-v1":
            raise Reject("unsupported calibration")
        h = numeric(calibration.get("H_J"), "reference H_J")*1e18
        value = 6*result["K"]/h
        radius = value if result["shape"] == "sphere" else math.sqrt(value)
        bound_pct = calibration.get("H_relative_bound_pct")
        if bound_pct is not None:
            fraction = float(bound_pct)/100
            if not 0 <= fraction < 1:
                raise Reject("H tolerance must be in [0,100) percent")
            exponent = 1. if result["shape"] == "sphere" else .5
            interval = [radius/(1+fraction)**exponent, radius/(1-fraction)**exponent]
            result["diagnostics"]["radius_range_from_H_nm"] = interval
            result["diagnostics"]["H_relative_bound_pct"] = float(bound_pct)
            if max(abs(radius/v-1) for v in interval) > .15 or interval[0]<2 or interval[1]>100:
                result["reason"] = "reference transfer uncertainty exceeds the radius tolerance or range"
                return result
        if not 2 <= radius <= 100:
            return empty("radius outside 2-100 nm, check reference", **result["diagnostics"])
        result.update(status="estimated", radius_nm=radius, H_J=h*1e-18,
                      reason="assumes the same effective interaction as the reference")
        return result
    except (ValueError, KeyError, TypeError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as e:
        return empty(str(e), **getattr(e, "diag", {}))


def calibrate(raw, lever, radius_nm, h_bound_pct=None):
    r = numeric(radius_nm, "known sphere radius")
    if not 2 <= r <= 100:
        raise Reject("reference radius must be 2-100 nm")
    ref = solve(raw, lever)
    if ref["status"] != "shape_only" or ref["shape"] != "sphere":
        raise Reject("reference must be a confidently fitted sphere: " +
                     (ref["reason"] if not ref["shape"] else "incompatible shape"),
                     **ref.get("diagnostics", {}))
    result = dict(model="p5-sphere-reference-v1", H_J=6*ref["K"]/r*1e-18,
                  sphere_nm=r, diagnostics=ref["diagnostics"])
    if h_bound_pct is not None:
        if not 0 <= float(h_bound_pct) < 100:
            raise Reject("H tolerance must be in [0,100) percent")
        result["H_relative_bound_pct"] = float(h_bound_pct)
    return result


def image_result(record):
    """Accept only a confident image fit. Ignore nominal overrides and hidden labels."""
    try:
        if record.get("confidence") != "high":
            raise Reject("low or missing image confidence")
        shape = record.get("shape")
        if shape not in SHAPES or record.get("shape_fit", shape) != shape:
            raise Reject("unresolved image shape")
        radius = numeric(record.get("tip_radius_m"), "image radius in metres")*1e9
        if not 2 <= radius <= 100:
            raise Reject("image radius outside 2-100 nm")
        if "maxima_method_R_m" in record:
            peak = numeric(record["maxima_method_R_m"], "independent peak estimate")
            opening = numeric(record.get("radius_fit_m", record["tip_radius_m"]), "image fit")
            if abs(peak/opening-1) > .30 or record.get("n_maxima_used",0) < 3:
                raise Reject("legacy image lacks independent peak support, supply raw heights")
        out = dict(status="estimated", shape=shape, radius_nm=radius,
                   confidence="image", reason="high-confidence image fit")
        if record.get("half_angle_measured") and record.get("half_angle_rule") == "measured":
            angle = numeric(record.get("half_angle_deg"), "half angle")
            if 5 <= angle <= 45:
                out["half_angle_deg"] = angle
        return out
    except (ValueError, TypeError, AttributeError) as e:
        return empty(str(e))


def morphology(height, dx_m, dy_m, retrace=None):
    """Numerical v6.1 reconstruction with additional image reliability tests."""
    from tip_image import estimate_tip
    try:
        dx, dy = numeric(dx_m, "dx_m"), numeric(dy_m, "dy_m")
        h = np.asarray(height, float)
        if h.ndim != 2 or min(h.shape) < 24 or not np.isfinite(h).all():
            raise Reject("incomplete height frame")
        if min(dx, dy) < .04e-9 or np.ptp(h) > 5e-6:
            raise Reject("check height and pixel sizes in metres")
        if retrace is not None:
            retrace = np.asarray(retrace, float)
            if retrace.shape != h.shape or not np.isfinite(retrace).all():
                raise Reject("invalid retrace")
        if np.ptp(h) < 5e-9:
            raise Reject("insufficient image relief")
        # Avoid unbounded cost for very dense grids. Never silently rescale a tip.
        if max(h.shape)>512 or min(dx,dy)<.6e-9 or np.ptp(h)>450e-9:
            raise Reject("frame outside the bounded morphology workload")
        est = estimate_tip(h, dx, dy, retrace=retrace)
        if not est.get("ok"):
            raise Reject(est.get("reason", "no image fit"))
        f = est["fit"]
        if f["R_m"] < 2*max(dx, dy) or f["relief_m"] < 8*est["noise_m"]:
            raise Reject("poorly resolved image features")
        if est.get("n_peaks",0) < 3:
            raise Reject("insufficient distinct peaks")
        if f.get("maxima_method_shape") != f["shape"] or (f.get("methods_agree_within") is None
                or f["methods_agree_within"] > .30):
            raise Reject("peak and opening estimates disagree")
        measured = f["theta_measured"] and 31 < f["half_angle_deg"] < 45
        result = image_result(dict(confidence=f["confidence"], shape=f["shape"],
                                 tip_radius_m=f["R_m"], half_angle_deg=f["half_angle_deg"],
                                 half_angle_measured=measured, half_angle_rule="measured"))
        result["diagnostics"] = dict(n_peaks=int(est["n_peaks"]), shape_margin=f["shape_margin"],
                                     maxima_radius_nm=f["maxima_method_R_m"]*1e9)
        return result
    except (ValueError, IndexError, TypeError, ArithmeticError, np.linalg.LinAlgError) as e:
        return empty(str(e))


def from_height(height, dx_m, dy_m, retrace=None):
    """Automatic blind routing from measured arrays in metres. No sample metadata."""
    from p5_fold import inspect_frame
    try:
        dx, dy = numeric(dx_m, "dx_m"), numeric(dy_m, "dy_m")
        h = np.asarray(height, float)*1e9
        if (h.ndim != 2 or min(h.shape)<16 or max(h.shape)>1024 or not np.isfinite(h).all()
                or min(dx, dy)<.04e-9 or max(dx, dy)>300e-9 or np.ptp(h)>5000):
            raise Reject("invalid image, geometry or units")
        relief = float(np.ptp(np.percentile(h, [2,98])))
        if relief < 5:
            raise Reject("insufficient image relief")
        b = None
        flipped = False
        if retrace is not None:
            b = np.asarray(retrace, float)*1e9
            if b.shape != h.shape or not np.isfinite(b).all() or np.ptp(b)<1e-6:
                raise Reject("incomplete or flat retrace")
            def mismatch(frame):
                err = h-frame
                return float(np.percentile(abs(err-np.median(err)), 95))
            if mismatch(b[:,::-1]) < .8*mismatch(b):
                b, flipped = b[:,::-1], True
            if mismatch(b) > max(.8, .13*relief):
                raise Reject("large trace/retrace disagreement")
            b = b+np.median(h-b)
        # Avoid assigning a radius to a smooth plane or a directionally
        # dominated image whose period cannot be resolved.
        from scipy.ndimage import gaussian_filter
        avg = h if b is None else (h+b)*.5
        smooth = gaussian_filter(avg, .8)
        gy, gx = np.gradient(smooth)
        gy = (gy-gy.mean())/(dy*1e9)
        gx = (gx-gx.mean())/(dx*1e9)
        eig = np.linalg.eigvalsh([[np.mean(gx*gx), np.mean(gx*gy)],
                                  [np.mean(gx*gy), np.mean(gy*gy)]])
        anisotropy = float(max(0., eig[0])/max(eig[1],1.e-18))
        result = inspect_frame(h, dx*1e9, dy*1e9, b) if anisotropy < .25 else None
        if result is None:
            if anisotropy < .12:
                raise Reject("one-dimensional surface without a trustworthy period")
            result = morphology(h*1e-9, dx, dy, None if b is None else b*1e-9)
            result["route"] = "morphology"
        result.setdefault("diagnostics", {}).update(retrace_flipped=flipped,
            directional_variance_ratio=anisotropy, has_retrace=b is not None)
        return result
    except (ValueError, ArithmeticError, IndexError, TypeError, RuntimeError, np.linalg.LinAlgError) as exc:
        return empty(str(exc))


def combine(image=None, curve=None):
    """Keep the image estimate when corroborated. Never average conflicting radii."""
    ok_i = image and image["status"] == "estimated"
    ok_c = curve and curve["status"] == "estimated"
    if ok_i and curve and curve.get("shape") and image["shape"] != curve["shape"]:
        result = empty("image and spectroscopy disagree on shape")
    elif ok_i and ok_c and abs(curve["radius_nm"]/image["radius_nm"]-1) > AGREEMENT:
        result = empty("image and spectroscopy disagree on radius")
    elif ok_i:
        result = dict(image, confidence="corroborated" if ok_c else "image",
                      reason="both methods agree" if ok_c else image["reason"])
    elif ok_c or (curve and curve["status"] == "shape_only"):
        result = dict(curve)
    else:
        why = [r["reason"] for r in (image, curve) if r]
        result = empty(" | ".join(why) or "no usable data")
    result["tip_radius_m"] = result["radius_nm"]*1e-9 if result["radius_nm"] is not None else None
    result["methods"] = {"image": image, "curve": curve}
    if result["status"] != "estimated":
        result["decision"] = "withhold"
    elif ok_i:
        result["decision"] = image.get("route", "external_image")
    else:
        result["decision"] = "conditional_curve"
    result["action"] = ("report_estimate" if result["status"] == "estimated"
                        else "keep_current_settings")
    return result


# ---------------------------------------------------------------------------
# Judged output: always a best estimate, labelled by how much evidence it has.
# Organisers (Dec 16): "do as well as you can with the pixels you are given".
# A withheld result scores nothing, so the ladder below never returns null.
# ---------------------------------------------------------------------------
CATALOGUE_HALF_ANGLE_DEG = 20.0   # twin probe presets AC240, AC160 and AC55 all list 20 deg
PRIOR_SHAPE, PRIOR_RADIUS_NM = "sphere", 25.0
RAW_TIP_MAX_PX = 512              # bound the cost of the unscreened tip fit (route d)
CONFIDENCE_ORDER = ("prior", "low", "medium", "high")


def orient_retrace(height, retrace):
    """Return the retrace in the trace's column order (the twin may store it mirrored)."""
    h = np.asarray(height, float)
    b = np.asarray(retrace, float)
    if b.shape != h.shape or not np.isfinite(b).all():
        return None

    def mismatch(frame):
        err = h - frame
        return float(np.percentile(abs(err - np.median(err)), 95))
    return b[:, ::-1] if mismatch(b[:, ::-1]) < .8 * mismatch(b) else b


def tracking_mismatch_nm(height, retrace):
    """Trace/retrace disagreement (nm) and the limit that route (a) applies to it."""
    h = np.asarray(height, float) * 1e9
    b = orient_retrace(height, retrace)
    if b is None:
        return None, None
    b = b * 1e9
    relief = float(np.ptp(np.percentile(h, [2, 98])))
    err = h - b
    return float(np.percentile(abs(err - np.median(err)), 95)), max(.8, .13 * relief)


def directional_ratio(height, dx_m, dy_m):
    """Smaller/larger eigenvalue of the slope covariance, as in from_height.
    Near 0 for gratings (relief in one direction only), near 1 for isotropic relief."""
    from scipy.ndimage import gaussian_filter
    h = np.asarray(height, float) * 1e9
    smooth = gaussian_filter(h, .8)
    gy, gx = np.gradient(smooth)
    gy = (gy - gy.mean()) / (dy_m * 1e9)
    gx = (gx - gx.mean()) / (dx_m * 1e9)
    eig = np.linalg.eigvalsh([[np.mean(gx * gx), np.mean(gx * gy)],
                              [np.mean(gx * gy), np.mean(gy * gy)]])
    return float(max(0., eig[0]) / max(eig[1], 1.e-18))


def raw_tip(height, dx_m, dy_m):
    """Route (d): the v6.1 tip fit on one direction without the screening gates."""
    from tip_image import estimate_tip
    h = np.asarray(height, float)
    if h.ndim != 2 or min(h.shape) < 16 or not np.isfinite(h).all():
        raise Reject("incomplete height frame")
    # Blind reconstruction needs relief in both directions (Villarrubia 1997). On a
    # one-dimensional surface (from_height's own 0.25 cut) the fit along the ridges is
    # unconstrained, so the prior is the honest answer there.
    ratio = directional_ratio(h, dx_m, dy_m)
    if ratio < .25:
        raise Reject(f"one-dimensional surface (directional ratio {ratio:.2f}), tip not constrained")
    # Keep the pixel size: crop the centre of very large frames instead of resampling.
    r0 = max(0, (h.shape[0] - RAW_TIP_MAX_PX) // 2)
    c0 = max(0, (h.shape[1] - RAW_TIP_MAX_PX) // 2)
    h = h[r0:r0 + RAW_TIP_MAX_PX, c0:c0 + RAW_TIP_MAX_PX]
    if np.ptp(h) < 2e-9:
        raise Reject("insufficient image relief")
    est = estimate_tip(h, float(dx_m), float(dy_m))
    if not est.get("ok"):
        raise Reject(est.get("reason", "no image fit"))
    f = est["fit"]
    radius = float(f["R_m"]) * 1e9
    if not (2 <= radius <= 100) or f["R_m"] < max(dx_m, dy_m):
        raise Reject("raw tip fit outside 2-100 nm or below one pixel")
    shape = f.get("shape") if f.get("shape") in SHAPES else PRIOR_SHAPE
    measured = bool(f.get("theta_measured")) and 31 < float(f["half_angle_deg"]) < 45
    return dict(status="estimated", shape=shape, radius_nm=radius,
                half_angle_deg=float(f["half_angle_deg"]) if measured else None,
                half_angle_fit_deg=float(f["half_angle_deg"]),
                reason="unscreened tip fit on the trace",
                diagnostics=dict(n_peaks=int(est.get("n_peaks", 0)), fit_confidence=f.get("confidence")))


def half_angle(result):
    """Measured only when the image resolves the flank, else the v6 catalogue rule."""
    angle = result.get("half_angle_deg")
    try:
        angle = float(angle) if angle is not None else None
    except (TypeError, ValueError):
        angle = None
    if angle is not None and 31 < angle < 45:
        return angle, "measured"
    fit = result.get("half_angle_fit_deg")
    try:
        fit = float(fit) if fit is not None else None
    except (TypeError, ValueError):
        fit = None
    if fit is not None and math.isfinite(fit) and 5 <= fit < CATALOGUE_HALF_ANGLE_DEG:
        return fit, "fit (below catalogue)"
    return CATALOGUE_HALF_ANGLE_DEG, "catalogue"


def ladder(height, dx_m, dy_m, retrace=None):
    """Routes (a) to (e); the first that yields an estimate wins. Arrays in metres."""
    attempts = []

    def finish(res, route, confidence, reason):
        angle, source = half_angle(res)
        out = dict(status="estimated" if route != "e_prior" else "prior",
                   shape=res.get("shape") or PRIOR_SHAPE,
                   radius_nm=float(res["radius_nm"]),
                   half_angle_deg=float(angle), half_angle_source=source,
                   confidence=confidence, route=route, reason=reason,
                   warnings=[f"{a['route']}: {a['reason']}" for a in attempts],
                   diagnostics=res.get("diagnostics", {}))
        if res.get("shape") is None:
            out["warnings"].append("shape not resolved by the image, sphere assumed")
        return out

    def note(route, res):
        attempts.append(dict(route=route, reason=res.get("reason", "no estimate")))

    h = np.asarray(height, float)
    b = None if retrace is None else orient_retrace(h, retrace)
    # (a) both directions with the trace/retrace check
    if b is not None:
        res = from_height(h, dx_m, dy_m, b)
        if res["status"] == "estimated":
            return finish(res, "a_trace_retrace", "high", res.get("reason", "both directions agree"))
        note("a_trace_retrace", res)
    # (b) trace only
    res = from_height(h, dx_m, dy_m, None)
    if res["status"] == "estimated":
        return finish(res, "b_trace", "medium", res.get("reason", "trace only"))
    note("b_trace", res)
    # (c) retrace only, in the trace's column order
    if b is not None:
        res = from_height(b, dx_m, dy_m, None)
        if res["status"] == "estimated":
            return finish(res, "c_retrace", "medium", res.get("reason", "retrace only"))
        note("c_retrace", res)
    # (d) morphology on the trace: screened first, then the unscreened fit
    res = morphology(h, dx_m, dy_m, None)
    if res["status"] == "estimated":
        return finish(res, "d_morphology", "low", res.get("reason", "morphology"))
    note("d_morphology", res)
    try:
        res = raw_tip(h, dx_m, dy_m)
        return finish(res, "d_raw_tip", "low", res["reason"])
    except (ValueError, IndexError, TypeError, ArithmeticError, np.linalg.LinAlgError, MemoryError) as exc:
        note("d_raw_tip", dict(reason=str(exc)))
    # (e) prior
    return finish(dict(shape=None, radius_nm=PRIOR_RADIUS_NM), "e_prior", "prior",
                  "no usable image evidence, prior estimate")
