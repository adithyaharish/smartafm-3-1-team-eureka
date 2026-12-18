"""p5_edges.py -- tip shape, radius and half-angle from the sharp edges of one image (Height only).

Principle (no training data, no sample parameters read): a sample edge that is sharper and steeper than
the tip is a tip characteriser, because the image there is the tip turned upside down.

  * Grooves with sharp upper corners (lamellar, stiff/soft): at depth s below the top, the imaged groove
    is narrower than the true groove by twice the tip's half-width w(s) at height s above its apex.
    The image gives the groove width at every depth, the pitch gives the true groove width (half the
    pitch, the twin's standard duty), so  w(s) = (pitch / 2 - W_groove(s)) / 2  is the tip profile.
  * Sharp peaks and ridges (TipCheck spikes, blazed ridges): the drop of the image over a lateral
    distance u from a peak is the tip's height profile t(u). The sharpest peaks bound the tip.

Both give a measured tip profile. Two tip models are fitted to it:
    sphere: a spherical cap of radius R that runs tangentially into a cone of half-angle alpha
    punch:  a flat end of radius R with a cone flank of half-angle alpha (what the twin's punch images as)
Shape is the better-fitting model, radius and half-angle are its parameters. The half-angle is only
reported as measured when the flank is actually in the data (deep enough feature, see `angle_resolved`).

Inputs are the Height trace and retrace of an image and its pixel sizes. Nothing else is read.
numpy only.
"""
from __future__ import annotations

import math

import numpy as np

TWIN_PITCH_NM = 200.0          # the twin's grating pitch; used only when the image holds less than two periods
ANGLE_PRIOR_DEG = 20.0         # catalogue half-angle of the twin's probes (centre of the angle prior)
R_GRID = np.concatenate([np.arange(2.0, 30.0, 0.5), np.arange(30.0, 60.0, 1.0), np.arange(60.0, 151.0, 2.5)])
A_GRID = np.arange(5.0, 45.5, 0.5)


# ------------------------------------------------------------------------------------------------
# tip models
# ------------------------------------------------------------------------------------------------
def tip_t(u, shape, R, ang_deg):
    """Height of the tip surface above its apex at lateral offset u (same length unit as R)."""
    a = math.radians(ang_deg)
    u = np.abs(np.asarray(u, float))
    if shape == "punch":
        return np.where(u <= R, 0.0, (u - R) / math.tan(a))
    uc = R * math.cos(a)
    cap = R - np.sqrt(np.maximum(R * R - np.minimum(u, uc) ** 2, 0.0))
    return np.where(u <= uc, cap, R * (1 - math.sin(a)) + (u - uc) / math.tan(a))


def tip_w(s, shape, R, ang_deg):
    """Half-width of the tip at height s above its apex."""
    a = math.radians(ang_deg)
    s = np.maximum(np.asarray(s, float), 0.0)
    if shape == "punch":
        return R + s * math.tan(a)
    s0 = R * (1 - math.sin(a))
    cap = np.sqrt(np.maximum(2 * R * np.minimum(s, s0) - np.minimum(s, s0) ** 2, 0.0))
    return np.where(s <= s0, cap, R * math.cos(a) + (s - s0) * math.tan(a))


def fit_profile(kind, xs, ys, sig, angle_sd=10.0):
    """Fit both tip models to a measured profile. kind 'w': ys = half-width at heights xs; kind 't': ys =
    height at lateral offsets xs. sig: 1-sigma of ys (scalar or array). A weak prior keeps the half-angle
    near the catalogue value where the data do not reach the flank. Returns one dict per shape."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    sig = np.broadcast_to(np.asarray(sig, float), ys.shape)
    f = tip_w if kind == "w" else tip_t
    out = {}
    for shape in ("sphere", "punch"):
        cost = np.empty((R_GRID.size, A_GRID.size))
        for i, R in enumerate(R_GRID):
            for j, a in enumerate(A_GRID):
                cost[i, j] = float(np.sum(((ys - f(xs, shape, R, a)) / sig) ** 2))
        data = cost.copy()
        cost = cost + ((A_GRID[None, :] - ANGLE_PRIOR_DEG) / angle_sd) ** 2
        i, j = np.unravel_index(int(np.argmin(cost)), cost.shape)
        # how well the data alone pin the angle and the radius: width of the region within 1 of the data minimum
        prof_a = data.min(axis=0)
        ok_a = A_GRID[prof_a <= prof_a.min() + 1.0]
        prof_r = cost.min(axis=1)
        ok_r = R_GRID[prof_r <= prof_r.min() + 1.0]
        out[shape] = {"shape": shape, "radius_nm": float(R_GRID[i]), "half_angle_deg": float(A_GRID[j]),
                      "cost": float(cost[i, j]), "chi2_per_point": float(data[i, j] / max(ys.size, 1)),
                      "angle_lo": float(ok_a.min()), "angle_hi": float(ok_a.max()),
                      "radius_lo": float(ok_r.min()), "radius_hi": float(ok_r.max()),
                      "angle_data_only": float(A_GRID[int(np.argmin(prof_a))])}
    return out


# ------------------------------------------------------------------------------------------------
# helpers on profiles
# ------------------------------------------------------------------------------------------------
def _crossings(x, y, level):
    d = y - level
    idx = np.where(d[:-1] * d[1:] < 0)[0]
    if idx.size == 0:
        return np.array([]), np.array([])
    xs = x[idx] + (x[idx + 1] - x[idx]) * (-d[idx]) / (d[idx + 1] - d[idx])
    return xs, np.sign(d[idx + 1] - d[idx])


def _row_profile(img):
    m = img - np.median(img, axis=1, keepdims=True)
    return np.median(m, axis=0)


def _oned_share(img):
    """Share of the image variance carried by its row-median profile (1 for a grating along y). The scatter
    about the profile is measured robustly, so a few glitch pixels do not hide a grating."""
    m = img - np.median(img, axis=1, keepdims=True)
    prof = np.median(m, axis=0)
    resid = m - prof[None, :]
    v_res = (1.4826 * float(np.median(np.abs(resid - np.median(resid))))) ** 2
    v_prof = float(np.var(prof))
    return v_prof / (v_prof + v_res) if v_prof + v_res > 0 else 0.0


def _mode_level(v, width=1.0):
    """Most populated height level of v (nm): centre of the fullest bin, refined by the median around it."""
    v = np.asarray(v, float)
    if v.size < 3:
        return float(np.median(v))
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < width:
        return float(np.median(v))
    h, e = np.histogram(v, bins=max(3, int(math.ceil((hi - lo) / (0.5 * width)))))
    c = 0.5 * (e[int(np.argmax(h))] + e[int(np.argmax(h)) + 1])
    near = v[np.abs(v - c) <= width]
    return float(np.median(near)) if near.size else float(c)


def classify(height, retrace):
    """'flat', 'grooves' (rectangular grating), 'ridges' (sawtooth), 'smooth' (sinusoid-like), 'spikes' or
    'unknown', with the numbers the decision used. Height in nm."""
    lo_img = np.minimum(height, retrace)                    # one-direction glitches and parachuting read high
    p1, p99 = np.percentile(lo_img, [1, 99])
    relief = float(p99 - p1)
    info = {"relief_nm": relief, "oned_share": _oned_share(lo_img)}
    if relief < 3.0:
        return "flat", info
    if info["oned_share"] >= 0.6:
        p = _row_profile(lo_img)
        lo, hi = np.percentile(p, [0.5, 99.5])
        r = hi - lo
        info["profile_relief_nm"] = float(r)
        if r < 3.0:
            return "flat", info
        plateau = float(np.mean((p > hi - 0.15 * r) | (p < lo + 0.15 * r)))
        sl = np.gradient(p)
        steep = np.abs(sl) > 0.25 * np.percentile(np.abs(sl), 99)
        up, down = float(np.mean(sl[steep] > 0)) if steep.any() else 0.5, 0.0
        down = 1.0 - up
        # sawtooth: most pixels ride one gentle facet, so the slope distribution has one narrow mode away from 0
        med = float(np.median(sl))
        mad = float(np.median(np.abs(sl - med)))
        one_facet = abs(med) > 3.0 * max(mad, 1e-9) and abs(med) * p.size > 0.5 * r
        info.update(plateau_share=plateau, facet_slope_px=med, facet_spread=mad)
        if plateau >= 0.6 and not one_facet:
            return "grooves", info
        if one_facet:
            return "ridges", info
        return "smooth", info
    # two-dimensional relief: sharp peaks?
    rows = lo_img
    peaks = (rows[:, 1:-1] > rows[:, :-2]) & (rows[:, 1:-1] > rows[:, 2:]) & \
            (rows[:, 1:-1] > np.percentile(rows, 60, axis=1, keepdims=True))
    info["peaks_per_row"] = float(peaks.sum() / rows.shape[0])
    if relief >= 15.0 and info["peaks_per_row"] >= 2.0:
        return "spikes", info
    return "unknown", info


# ------------------------------------------------------------------------------------------------
# grooves: tip half-width from groove widths
# ------------------------------------------------------------------------------------------------
def groove_profile(p, dx):
    """Measured tip half-width w at depths s below the top of a groove profile p (nm, one scan direction).
    Returns dict(s, w, pitch, pitch_measured, depth, wedged) or None."""
    x = np.arange(p.size) * dx
    lo = float(np.percentile(p, 0.5))
    top = _mode_level(p[p > 0.5 * (lo + float(np.percentile(p, 90)))])     # the top plateau, not its overshoot
    r = top - lo
    if r < 4.0:
        return None
    mid = top - 0.5 * r
    xs, sg = _crossings(x, p, mid)
    falls, rises = xs[sg < 0], xs[sg > 0]
    if falls.size == 0 or rises.size == 0:
        return None
    # the apparent bottom of each groove: its lowest point between a fall and the next rise
    bots = []
    for xf in falls:
        nxt = rises[rises > xf]
        if nxt.size:
            seg = p[(x >= xf) & (x <= nxt[0])]
            if seg.size:
                bots.append(float(seg.min()))
    if not bots:
        return None
    bot = float(np.median(bots))
    depth = top - bot
    same = np.sort(np.r_[np.diff(falls), np.diff(rises)])
    pitch_measured = same.size >= 1
    pitch = float(np.median(same)) if pitch_measured else TWIN_PITCH_NM
    s_levels = np.arange(3.0, 0.9 * depth, max(1.5, depth / 16.0))
    if s_levels.size < 3:
        s_levels = np.linspace(0.25 * depth, 0.85 * depth, 3)
    s_out, w_out = [], []
    for s in s_levels:
        cx, cs = _crossings(x, p, top - s)
        widths = [cx[i + 1] - cx[i] for i in range(cx.size - 1) if cs[i] < 0 and cs[i + 1] > 0]
        if widths:
            s_out.append(float(s))
            w_out.append(0.5 * (0.5 * pitch - float(np.median(widths))))
    # the first levels sit in the corner overshoot when they read wider than the level below them: drop them
    while len(w_out) > 3 and w_out[0] > w_out[1] + 0.5:
        s_out, w_out = s_out[1:], w_out[1:]
    if len(s_out) < 3:
        return None
    # a tip too wide to reach the bottom wedges in the groove: the dip ends in a point, not in a floor
    cx, cs = _crossings(x, p, bot + 0.12 * depth)
    floor = [cx[i + 1] - cx[i] for i in range(cx.size - 1) if cs[i] < 0 and cs[i + 1] > 0]
    wedged = bool((np.median(floor) if floor else 0.0) < 2.5 * dx)
    return {"s": np.array(s_out), "w": np.array(w_out), "pitch": pitch, "pitch_measured": bool(pitch_measured),
            "depth": float(depth), "wedged": wedged}


def grooves_tip(height, retrace, dx):
    """Tip from a rectangular grating image. Trace and retrace are measured separately (a pure lag moves
    both walls of a groove the same way, so widths survive it) and averaged."""
    got = [g for g in (groove_profile(_row_profile(img), dx) for img in (height, retrace)) if g]
    if not got:
        return None
    n = min(g["s"].size for g in got)
    s = np.mean([g["s"][:n] for g in got], axis=0)
    w = np.mean([g["w"][:n] for g in got], axis=0)
    spread = float(np.mean(np.abs(got[0]["w"][:n] - got[-1]["w"][:n]))) if len(got) == 2 else 0.0
    wedged = any(g["wedged"] for g in got)
    if wedged:                                    # the narrow dip is rounded by the loop: keep its upper part
        keep = s <= max(0.65 * min(g["depth"] for g in got), s[min(2, n - 1)])
        s, w = s[keep], w[keep]
    keep = w > 0.25 * dx
    s, w = s[keep], w[keep]
    if s.size < 3:
        return None
    sig = 1.2 + 0.35 * dx + 0.5 * spread            # nm: edge location, pixel size, trace/retrace disagreement
    fits = fit_profile("w", s, w, sig, angle_sd=10.0)
    return {"fits": fits, "s": s, "w": w, "sigma_nm": float(sig), "wedged": bool(wedged),
            "pitch_nm": float(np.mean([g["pitch"] for g in got])),
            "pitch_measured": all(g["pitch_measured"] for g in got),
            "depth_nm": float(np.mean([g["depth"] for g in got])), "tr_spread_nm": spread,
            "span_nm": float(s.max() - s.min()), "wall_px": float((w.max() - w.min()) / dx)}


# ------------------------------------------------------------------------------------------------
# peaks: tip height profile from the drop beside the sharpest peaks
# ------------------------------------------------------------------------------------------------
def peak_drops(rows, dx, n_u=10, quantile=98.0, top_frac=1.0, min_count=8, flat_tol=0.4):
    """t_est(u) beside the peaks of an image: for every prominent local maximum of every row, the monotone
    drop of the profile at u pixels to either side of the centre of its (possibly flat) top. Peaks are
    ranked by height (top_frac keeps the highest ones: rows that pass close to a spike's axis), and the given
    quantile of the drops over the kept peaks is returned.
    Returns (u_nm, t_nm, flat_nm): flat_nm is the 95th percentile of the flat-top widths of the kept peaks."""
    us = np.arange(1, n_u + 1)
    peaks = []
    for row in rows:
        mx = np.where((row[1:-1] >= row[:-2]) & (row[1:-1] > row[2:]))[0] + 1
        if mx.size == 0:
            continue
        mx = mx[row[mx] > np.percentile(row, 60)]
        for i in mx:
            j0 = i                                   # a flat top (a flat-ended tip on a spike): anchor at its centre
            while j0 > 0 and row[i] - row[j0 - 1] < flat_tol:
                j0 -= 1
            c = i - (i - j0) // 2
            for side in (-1, 1):
                d = []
                for u in us:
                    j = c + side * int(u)
                    if j < 0 or j >= row.size:
                        break
                    if u > 1 and row[j] > row[j - side] + 0.3:       # the descent ended (next feature)
                        break
                    d.append(row[c] - row[j])
                peaks.append((float(row[c]), d, (i - j0 + 1) * dx))
    if not peaks:
        return np.array([]), np.array([]), 0.0
    hs = np.array([p[0] for p in peaks])
    thr = np.quantile(hs, 1.0 - top_frac) if top_frac < 1.0 else -np.inf
    sel = [p for p in peaks if p[0] >= thr]
    u_out, t_out = [], []
    for k, u in enumerate(us):
        v = [p[1][k] for p in sel if len(p[1]) > k]
        if len(v) >= min_count:
            u_out.append(u * dx)
            t_out.append(float(np.percentile(v, quantile)))
    return np.array(u_out), np.array(t_out), float(np.percentile([p[2] for p in sel], 95))


def slope_ceiling(height, retrace, dx):
    """Half-angle from the steepest sustained flank (degrees from the tip axis): an image cannot be steeper
    than the tip's flank, and on spikes sharper than the tip it is exactly as steep. The cleaner of the two
    scan directions is used (a glitch only ever adds steeper pixels). Returns (angle_deg, slope)."""
    best = None
    for img in (height, retrace):
        s = np.abs(img[:, 2:] - img[:, :-2]) / (2.0 * dx)
        lo, hi = np.percentile(s, [99.0, 99.8])
        sel = s[(s >= lo) & (s <= hi)]
        v = float(np.median(sel)) if sel.size else float(lo)
        best = v if best is None else min(best, v)
    return (math.degrees(math.atan(1.0 / best)) if best and best > 0 else None), best


def peaks_tip(height, retrace, dx, dy=None):
    """Tip from sharp peaks (TipCheck). The half-angle is the slope ceiling. The radius comes from the drop
    beside the peaks, read two ways because the rows of an image rarely pass through a spike's axis:
      * a blunt tip (cap wider than the row spacing): every row near a spike cuts the spherical cap, and an
        off-axis cut of a sphere looks sharper, so the highest peaks (rows nearest the axis) and their median
        drop are used;
      * a sharp tip: off-axis rows cut the cone and look blunter, so the sharpest peaks are used.
    Of the two scan directions the less sharp one is kept: a glitch can only make a peak look sharper."""
    dy = dy or dx
    ang, slope = slope_ceiling(height, retrace, dx)
    have_ang = ang is not None and 5.0 <= ang <= 45.0
    a_use = ang if have_ang else ANGLE_PRIOR_DEG

    def profile(**kw):
        res = [peak_drops(img, dx, **kw) for img in (height, retrace)]
        res = [r for r in res if r[0].size >= 4]
        if not res:
            return None
        n = min(r[0].size for r in res)
        return res[0][0][:n], np.min([r[1][:n] for r in res], axis=0), float(np.mean([r[2] for r in res]))

    def radius(u, t, shape):
        sig = 0.9 + 0.08 * t
        costs = [float(np.sum(((t - tip_t(u, shape, R, a_use)) / sig) ** 2)) for R in R_GRID]
        k = int(np.argmin(costs))
        return float(R_GRID[k]), float(costs[k] / max(t.size, 1))

    sharp = profile(quantile=98.0, top_frac=1.0)
    axis = profile(quantile=50.0, top_frac=0.15)
    if sharp is None:
        return None
    u, t, flat = sharp
    R_sharp, chi_sharp = radius(u, t, "sphere")
    regime, R, chi = "sharpest peaks", R_sharp, chi_sharp
    if axis is not None:
        R_axis, chi_axis = radius(axis[0], axis[1], "sphere")
        if R_axis >= 1.5 * dy:                                   # the cap is wider than the row spacing
            regime, R, chi, (u, t, flat) = "highest peaks", R_axis, chi_axis, axis
    out = {"u": u, "t": t, "drop_nm": float(t.max()), "slope_ceiling_deg": ang, "slope": slope, "regime": regime,
           "radius_sphere_nm": R, "chi2_per_point": chi, "flat_top_nm": flat,
           "radius_sharpest_nm": R_sharp, "angle_used_deg": a_use, "have_angle": bool(have_ang)}
    # a flat end shows as flat tops much wider than a sphere of the fitted radius would leave
    sphere_flat = 2.0 * math.sqrt(2.0 * R * 0.4) + dx
    out["punch"] = bool(flat >= max(4.0 * dx, 24.0) and flat >= 2.5 * sphere_flat)
    out["radius_punch_nm"] = float(0.5 * flat) if out["punch"] else radius(u, t, "punch")[0]
    return out


# ------------------------------------------------------------------------------------------------
# ridges (sawtooth): how much of the groove depth the tip loses
# ------------------------------------------------------------------------------------------------
def _dilate(z, t_kernel):
    k = (t_kernel.size - 1) // 2
    pad = np.pad(z, k, mode="wrap")
    out = np.full(z.size, -np.inf)
    for j in range(t_kernel.size):
        out = np.maximum(out, pad[j:j + z.size] - t_kernel[j])
    return out


def ridges_tip(height, retrace, dx, fine=0.5):
    """Tip radius from a sawtooth grating. The gentle facet is imaged faithfully (its slope is read off the
    image), the ridge is sharp, and the tip cannot reach the foot of the steep face: the peak-to-valley
    height the image shows, compared with pitch x tan(facet angle), says how blunt the tip is.
    Assumes the steep face is steeper than the tip's flank (true for the twin's blazed sample)."""
    p = 0.5 * (_row_profile(height) + _row_profile(retrace))
    sl = np.gradient(p) / dx
    facet = float(np.median(sl))
    for _ in range(4):                                   # the facet's own slope: the mode, by a shrinking window
        near = sl[np.abs(sl - facet) <= 0.12 * abs(facet)]
        if near.size < 8:
            break
        facet = float(np.median(near))
    if abs(facet) < 0.03:
        return None
    ac = np.correlate(p - p.mean(), p - p.mean(), "full")[p.size - 1:]
    lag0 = max(3, int(round(40.0 / dx)))
    if ac.size <= lag0 + 3:
        return None
    k = int(np.argmax(ac[lag0:p.size // 2])) + lag0
    periods = p.size / k
    # parabolic refinement of the period, then the fundamental of the profile for a sub-pixel pitch
    if 1 <= k < ac.size - 1:
        d = ac[k - 1] - 2 * ac[k] + ac[k + 1]
        k = k + (0.5 * (ac[k - 1] - ac[k + 1]) / d if d != 0 else 0.0)
    pitch = float(k * dx) if periods >= 2 else TWIN_PITCH_NM
    if periods >= 2 and abs(pitch - TWIN_PITCH_NM) < 0.06 * TWIN_PITCH_NM:
        pitch = TWIN_PITCH_NM                           # within pixel error of the twin's pitch
    seen = float(np.percentile(p, 99.5) - np.percentile(p, 0.5))
    true_h = pitch * abs(facet)
    if seen >= 0.985 * true_h or seen < 0.2 * true_h:
        return {"facet_slope": facet, "pitch_nm": pitch, "seen_nm": seen, "true_nm": true_h, "fits": None}
    n = int(round(pitch / fine))
    xf = np.arange(n) * fine
    saw = abs(facet) * xf
    block = max(1, int(round(dx / fine)))

    def seen_by(shape, R, ang=ANGLE_PRIOR_DEG):
        half = int(math.ceil(min(max(3.0 * R, 40.0), pitch) / fine))
        u = np.arange(-half, half + 1) * fine
        img = _dilate(saw, tip_t(u, shape, R, ang))
        vals = []
        for ph in range(0, block, max(1, block // 4)):                 # pixels average over their width
            r = np.roll(img, ph)[: (n // block) * block].reshape(-1, block).mean(axis=1)
            vals.append(r.max() - r.min())
        return float(np.mean(vals))

    fits = {}
    for shape in ("sphere", "punch"):
        pv = np.array([seen_by(shape, R) for R in R_GRID])
        i = int(np.argmin(np.abs(pv - seen)))
        # +-1 nm on the seen height as the radius range
        ok = R_GRID[np.abs(pv - seen) <= 1.0]
        fits[shape] = {"shape": shape, "radius_nm": float(R_GRID[i]), "half_angle_deg": ANGLE_PRIOR_DEG,
                       "miss_nm": float(pv[i] - seen),
                       "radius_lo": float(ok.min()) if ok.size else float(R_GRID[i]),
                       "radius_hi": float(ok.max()) if ok.size else float(R_GRID[i])}
    # a flat end rests on the ridge: the ridge top is then a plateau about two radii wide
    tops = []
    q = p if facet > 0 else p[::-1]
    mx = np.where((q[1:-1] >= q[:-2]) & (q[1:-1] > q[2:]) & (q[1:-1] > np.percentile(q, 90)))[0] + 1
    for i in mx:
        j = i
        while j > 0 and q[i] - q[j - 1] < 0.6:
            j -= 1
        tops.append((i - j) * dx)
    plateau = float(np.median(tops)) if tops else 0.0
    return {"facet_slope": facet, "pitch_nm": pitch, "seen_nm": seen, "true_nm": true_h, "fits": fits,
            "plateau_nm": plateau}


# ------------------------------------------------------------------------------------------------
# the estimate
# ------------------------------------------------------------------------------------------------
def angle_resolved(fit, depth_seen_nm, dx):
    """The flank is in the data when the feature is deeper than the cap by a few pixels of wall, and the
    data alone confine the angle."""
    R, a = fit["radius_nm"], math.radians(fit["half_angle_deg"])
    cap = 0.0 if fit["shape"] == "punch" else R * (1 - math.sin(a))
    flank = depth_seen_nm - cap
    return bool(flank >= 8.0 and flank * math.tan(a) >= 2.0 * dx and fit["angle_hi"] - fit["angle_lo"] <= 14.0)


def _radius_at(kind, xs, ys, shape, ang, lower_half=False):
    """Best radius for a given shape and half-angle. lower_half (groove walls, spheres): only the deeper half
    of the wall, where the flank rests on the corner; the upper part sits in the corner overshoot of the loop
    and read 4 to 6 nm wide or narrow on the twin."""
    f = tip_w if kind == "w" else tip_t
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if lower_half and xs.size >= 6:
        keep = xs >= 0.5 * (xs.min() + xs.max())
        xs, ys = xs[keep], ys[keep]
    costs = [float(np.sum((ys - f(xs, shape, R, ang)) ** 2)) for R in R_GRID]
    return float(R_GRID[int(np.argmin(costs))])


def estimate(height_nm, retrace_nm, dx_nm, dy_nm=None):
    """Tip estimate from one image. Returns a dict:
       status 'estimated' | 'none', sample_class, shape, radius_nm, half_angle_deg, half_angle_source
       ('measured' | 'measured, shrunk to catalogue' | 'catalogue'), shape_confident, radius_alt (the radius
       under the other shape), confidence ('high' | 'medium' | 'low'), reason, evidence."""
    H, B = np.asarray(height_nm, float), np.asarray(retrace_nm, float)
    out = {"status": "none", "shape": None, "radius_nm": None, "half_angle_deg": None,
           "half_angle_source": "catalogue", "shape_confident": False, "confidence": "low", "evidence": {}}
    if H.ndim != 2 or H.shape != B.shape or min(H.shape) < 8 or not (np.isfinite(H).all() and np.isfinite(B).all()):
        out["reason"] = "no usable image"
        return out
    cls, info = classify(H, B)
    out["sample_class"], out["evidence"]["classify"] = cls, info
    ev = out["evidence"]

    def keep(g):
        ev.update({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in g.items()})

    if cls in ("flat", "smooth", "unknown"):
        out["reason"] = f"{cls} surface: no edge sharper than the tip in this image"
        return out

    if cls == "grooves":
        g = grooves_tip(H, B, dx_nm)
        if not g:
            out["reason"] = "grooves seen but their walls could not be measured"
            return out
        keep(g)
        sp, pu = g["fits"]["sphere"], g["fits"]["punch"]
        flat_ok = pu["radius_nm"] >= max(12.0, 3.0 * dx_nm)
        punch = flat_ok and pu["cost"] < sp["cost"] - 4.0 and pu["cost"] < 0.6 * sp["cost"]
        sphere = sp["cost"] < pu["cost"] - 4.0 and sp["cost"] < 0.6 * pu["cost"]
        best, other = (pu, sp) if punch else (sp, pu)
        out["shape_confident"] = bool(punch or sphere)
        ang, src = ANGLE_PRIOR_DEG, "catalogue"
        if angle_resolved(best, float(g["s"].max()), dx_nm):
            # walls measured on the twin read the angle to about +-7 deg: meet the catalogue value half-way
            ang, src = 0.5 * (best["half_angle_deg"] + ANGLE_PRIOR_DEG), "measured, shrunk to catalogue"
        out.update(status="estimated", shape=best["shape"], half_angle_deg=float(ang), half_angle_source=src,
                   radius_nm=_radius_at("w", g["s"], g["w"], best["shape"], ang, lower_half=best["shape"] == "sphere"),
                   radius_alt={other["shape"]: _radius_at("w", g["s"], g["w"], other["shape"], ang,
                                                          lower_half=other["shape"] == "sphere")},
                   shape_basis="profile" if (punch or sphere) else "none")
        rel = (best["radius_hi"] - best["radius_lo"]) / max(2.0 * best["radius_nm"], 1e-9)
        px = out["radius_nm"] / dx_nm
        out["confidence"] = ("high" if best["chi2_per_point"] < 2.0 and rel < 0.25 and px >= 3 and g["pitch_measured"]
                             else "medium" if best["chi2_per_point"] < 6.0 and px >= 1.5 else "low")
        out["radius_range_nm"] = [best["radius_lo"], best["radius_hi"]]
        out["reason"] = (f"groove walls give the tip profile ({g['s'].size} depths, pitch {g['pitch_nm']:.0f} nm"
                         f"{'' if g['pitch_measured'] else ' assumed'}): {best['shape']} fits, chi2/pt "
                         f"{best['chi2_per_point']:.2f}")
        return out

    if cls == "spikes":
        g = peaks_tip(H, B, dx_nm, dy_nm)
        if not g:
            out["reason"] = "peaks seen but no peak profile could be measured"
            return out
        keep(g)
        punch = g["punch"]
        R = g["radius_punch_nm"] if punch else g["radius_sphere_nm"]
        ang = g["angle_used_deg"]
        cap = 0.0 if punch else R * (1 - math.sin(math.radians(ang)))
        flank_seen = g["have_angle"] and g["drop_nm"] - cap >= 10.0   # the image left the cap: the ceiling is the flank
        # a sharp peak image is a sphere unless flat tops are resolved; a small flat end images like a sphere
        small = g["radius_punch_nm"] < max(12.0, 3.0 * dx_nm)
        out.update(status="estimated", shape="punch" if punch else "sphere", radius_nm=float(R),
                   radius_alt={("sphere" if punch else "punch"): g["radius_sphere_nm"] if punch else g["radius_punch_nm"]},
                   shape_confident=bool(punch or small), shape_basis="profile" if punch else ("small" if small else "none"),
                   half_angle_deg=float(ang) if flank_seen else ANGLE_PRIOR_DEG,
                   half_angle_source="measured" if flank_seen else "catalogue")
        out["confidence"] = "medium" if (g["chi2_per_point"] < 4.0 and R / dx_nm >= 1.5) else "low"
        out["reason"] = (f"{g['regime']} give the tip profile: {out['shape']} of {R:.1f} nm, chi2/pt "
                         f"{g['chi2_per_point']:.2f}; steepest flank {g['slope']:.2f} nm/nm")
        return out

    # ridges
    g = ridges_tip(H, B, dx_nm)
    if not g or not g.get("fits"):
        out["reason"] = "sawtooth seen but the tip reaches the valley floor: no radius from this image"
        if g:
            keep({k: v for k, v in g.items() if k != "fits"})
        return out
    keep(g)
    sp, pu = g["fits"]["sphere"], g["fits"]["punch"]
    punch = g["plateau_nm"] >= max(20.0, 3.0 * dx_nm) and abs(g["plateau_nm"] - 2 * pu["radius_nm"]) < pu["radius_nm"]
    best, other = (pu, sp) if punch else (sp, pu)
    out.update(status="estimated", shape=best["shape"], radius_nm=best["radius_nm"],
               radius_alt={other["shape"]: other["radius_nm"]}, shape_confident=bool(punch),
               shape_basis="profile" if punch else "none",
               half_angle_deg=ANGLE_PRIOR_DEG, half_angle_source="catalogue",
               confidence="medium" if best["radius_nm"] / dx_nm >= 2 else "low",
               radius_range_nm=[best["radius_lo"], best["radius_hi"]])
    out["reason"] = (f"sawtooth: the image shows {g['seen_nm']:.1f} nm of a {g['true_nm']:.1f} nm ridge height "
                     f"(pitch {g['pitch_nm']:.0f} nm x facet slope {abs(g['facet_slope']):.3f}); the loss gives the radius")
    return out
