"""Image-only P5 morphology from the team v6.1 evaluator, detached from the twin runner."""
import math

import numpy as np


# ----------------------------------------------------------------------------
# Tip models: the twin's two shapes, axially symmetric (see profile_model below)
# ----------------------------------------------------------------------------
def tip_model(X, Y, R, theta, shape="sphere"):
    """Tip height z(X, Y) (same units as X, Y, R); theta = cone half-angle (rad)."""
    return profile_model(np.hypot(X, Y), R, theta, shape)


# ----------------------------------------------------------------------------
# 1. blind shape estimate from image maxima
# ----------------------------------------------------------------------------
def noise_sigma(I):
    """Pixel noise from the fast-scan differences (robust: median absolute deviation)."""
    d = np.diff(I, axis=1)
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / math.sqrt(2))


def despike(I, n_sigma=6.0, min_jump=2e-9, passes=2, half=2):
    """Remove scan glitches: short bursts on single lines where the height jumps by many nm
    (seen on the twin when a punch tip snaps onto a grain). A pixel that differs from the
    median of itself and the same pixel on the `half` lines above and below by more than
    max(n_sigma * noise, min_jump) is replaced by that median. Real features are smooth
    over several lines at these pixel sizes, so they are left alone (a sphere apex of
    R >= 7 nm drops < 0.7 nm over two 1.6 nm lines). Returns (I, n_fixed)."""
    I = np.array(I, float)
    n_fixed = 0
    ny = I.shape[0]
    for _ in range(passes):
        P = np.pad(I, ((half, half), (0, 0)), mode="edge")
        med = np.median(np.stack([P[k:k + ny] for k in range(2 * half + 1)]), axis=0)
        bad = np.abs(I - med) > max(n_sigma * noise_sigma(I), min_jump)
        if not bad.any():
            break
        I[bad] = med[bad]
        n_fixed += int(bad.sum())
    return I, n_fixed


def remove_point_spikes(I, n_sigma=6.0, min_jump=1.5e-9, passes=2):
    """Remove one-pixel spikes on locally flat ground (twin, punch tip: the apex pixel of a
    grain under the flat end jumps up in both scan directions). A pixel counts as a spike if
    it stands above the MEDIAN of its 8 neighbours by more than max(n_sigma * noise, min_jump)
    while the median of the ring of 16 pixels two steps out is at nearly the same height
    (less than 30 % of the jump). Medians, because the glitches come with dips next to them
    in the fast direction. A real sharp apex keeps falling from the first ring to the
    second, so it is left alone. Returns (I, n_fixed)."""
    I = np.array(I, float)
    ny, nx = I.shape
    n_fixed = 0
    sig = noise_sigma(I)
    for _ in range(passes):
        P = np.pad(I, 2, mode="edge")
        ring1, ring2 = [], []
        for a in range(-2, 3):
            for b in range(-2, 3):
                if a == 0 and b == 0:
                    continue
                sh = P[2 + a:2 + a + ny, 2 + b:2 + b + nx]
                (ring1 if max(abs(a), abs(b)) == 1 else ring2).append(sh)
        r1 = np.median(np.stack(ring1), axis=0)
        r2 = np.median(np.stack(ring2), axis=0)
        jump = I - r1
        bad = (jump > max(n_sigma * sig, min_jump)) & (np.abs(r1 - r2) < 0.3 * jump)
        if not bad.any():
            break
        I[bad] = r1[bad]
        n_fixed += int(bad.sum())
    return I, n_fixed


def merge_trace_retrace(Ht, Hr, n_sigma=8.0, min_jump=3e-9, max_gap=8):
    """Average trace and retrace, except at scan glitches. On the twin a punch tip landing on
    a grain apex corrupts ~3 lines there: bursts of 20-55 nm up in one scan direction and dips
    of 5-10 nm in both. Where the two directions differ by more than
    max(n_sigma * robust spread, min_jump), the pixels (grown by 1 line and 2 points) are
    refilled by linear interpolation down the column from the clean lines above and below
    (gaps up to max_gap lines; longer ones keep the lower of the two values).
    Returns (image, n_pixels_replaced)."""
    Ht = np.asarray(Ht, float)
    Hr = np.asarray(Hr, float)
    d = Ht - Hr
    off = float(np.nanmedian(d))
    d = d - off
    s = 1.4826 * float(np.nanmedian(np.abs(d)))
    bad = np.abs(d) > max(n_sigma * s, min_jump)
    grown = bad.copy()
    for k in (1,):
        grown[k:, :] |= bad[:-k, :]; grown[:-k, :] |= bad[k:, :]
    g2 = grown.copy()
    for k in (1, 2):
        g2[:, k:] |= grown[:, :-k]; g2[:, :-k] |= grown[:, k:]
    grown = g2
    Hr2 = Hr + off
    out = 0.5 * (Ht + Hr2)
    if not grown.any():
        return out, 0
    low = np.minimum(Ht, Hr2)
    ny = out.shape[0]
    rows = np.arange(ny)
    for j in np.nonzero(grown.any(axis=0))[0]:
        m = grown[:, j]
        good = ~m
        if good.sum() < 2:
            out[m, j] = low[m, j]
            continue
        filled = np.interp(rows, rows[good], out[good, j])
        # gap length per masked pixel: only short gaps are interpolated
        lab = np.cumsum(np.r_[0, np.diff(m.astype(int)) == 1])
        for g in np.unique(lab[m]):
            idx = np.nonzero(m & (lab == g))[0]
            if len(idx) <= max_gap and idx[0] > 0 and idx[-1] < ny - 1:
                out[idx, j] = filled[idx]
            else:
                out[idx, j] = low[idx, j]
    return out, int(grown.sum())


def find_peaks(I, half=3, min_prom=None, border=0):
    """Strict local maxima of I over a (2*half+1)^2 neighbourhood that stand above it by at
    least min_prom (default: 3 x the pixel noise), away from the border."""
    ny, nx = I.shape
    pad = np.pad(I, half, mode="edge")
    mx = np.full(I.shape, -np.inf)
    mn = np.full(I.shape, np.inf)
    for a in range(-half, half + 1):
        for b in range(-half, half + 1):
            if a == 0 and b == 0:
                continue
            sh = pad[half + a: half + a + ny, half + b: half + b + nx]
            np.maximum(mx, sh, out=mx)
            np.minimum(mn, sh, out=mn)
    if min_prom is None:
        min_prom = 3 * noise_sigma(I)
    ok = (I > mx) & (I - mn > min_prom)
    if border:
        ok[:border, :] = ok[-border:, :] = False
        ok[:, :border] = ok[:, -border:] = False
    return np.argwhere(ok)


def snap_peak(I, i, j, w=2, tol=None, reach=40):
    """Apex pixel of the maximum at (i, j).
    - Flat top (a punch tip on a sharp grain images it as a plateau as wide as its flat
      end): the centre of the plateau, i.e. the centroid of the connected pixels within
      `tol` of the maximum. Only the centre is an apex contact; any other plateau pixel
      would make the bound too sharp on one side.
    - Rounded top: the pixel nearest the vertex of a paraboloid fitted to the (2w+1)^2
      pixels around it (noise can make a neighbour of the apex the highest pixel)."""
    ny, nx = I.shape
    if tol is not None and tol > 0:
        i0, i1 = max(0, i - reach), min(ny, i + reach + 1)
        j0, j1 = max(0, j - reach), min(nx, j + reach + 1)
        near = I[i0:i1, j0:j1] >= I[i, j] - tol
        # connected component of `near` that contains (i, j) (4-neighbour flood fill)
        comp = np.zeros_like(near)
        comp[i - i0, j - j0] = True
        for _ in range(2 * reach):
            grown = comp.copy()
            grown[1:, :] |= comp[:-1, :]; grown[:-1, :] |= comp[1:, :]
            grown[:, 1:] |= comp[:, :-1]; grown[:, :-1] |= comp[:, 1:]
            grown &= near
            if np.array_equal(grown, comp):
                break
            comp = grown
        if comp.sum() >= 13:                    # wider than a rounded apex at this tol: plateau
            yy, xx = np.nonzero(comp)
            return i0 + int(np.rint(yy.mean())), j0 + int(np.rint(xx.mean()))
    if i - w < 0 or j - w < 0 or i + w >= ny or j + w >= nx:
        return i, j
    win = I[i - w:i + w + 1, j - w:j + w + 1]
    y, x = np.mgrid[-w:w + 1, -w:w + 1]
    A = np.stack([np.ones(x.size), x.ravel(), y.ravel(), x.ravel() ** 2, y.ravel() ** 2, (x * y).ravel()], 1)
    c = np.linalg.lstsq(A, win.ravel(), rcond=None)[0]
    H = np.array([[2 * c[3], c[5]], [c[5], 2 * c[4]]])
    g = np.array([c[1], c[2]])
    try:
        if not np.all(np.linalg.eigvalsh(H) < 0):
            return i, j
        sx, sy = -np.linalg.solve(H, g)
    except np.linalg.LinAlgError:
        return i, j
    if abs(sx) > 1.5 or abs(sy) > 1.5:
        return i, j
    return i + int(np.rint(sy)), j + int(np.rint(sx))


def _ray_parents(K):
    """For each offset of the (2K+1)^2 grid: the offset one step closer to the apex along
    the same ray, the step length (px), and the order of offsets by distance."""
    DI, DJ = np.mgrid[-K:K + 1, -K:K + 1]
    rho = np.hypot(DI, DJ)
    f = np.where(rho > 0, np.maximum(rho - 1, 0) / np.where(rho > 0, rho, 1), 0)
    PI = np.rint(DI * f).astype(int) + K
    PJ = np.rint(DJ * f).astype(int) + K
    step = np.hypot(DI + K - PI, DJ + K - PJ)
    order = np.argsort(rho.ravel(), kind="stable")
    return DI, DJ, PI, PJ, step, order


def _convex_cut(r, K, par, tol):
    """Keep r(o) along each ray from the apex while the profile stays convex (the slope
    does not drop below half the previous slope, within the noise tol). NaN elsewhere."""
    _, _, PI, PJ, step, order = par
    n = 2 * K + 1
    ok = np.zeros((n, n), bool)
    sl = np.zeros((n, n))
    ok[K, K] = True
    for idx in order[1:]:
        a, b = divmod(int(idx), n)
        pa, pb = PI[a, b], PJ[a, b]
        if not ok[pa, pb] or not np.isfinite(r[a, b]):
            continue
        s = (r[a, b] - r[pa, pb]) / step[a, b]
        if s >= 0.5 * sl[pa, pb] - tol / step[a, b]:
            ok[a, b] = True
            sl[a, b] = max(s, 0.0)
    return np.where(ok, r, np.nan)


def blind_shape(I, K, peaks=None, max_peaks=400, rank=2, snap=True, convex=True, half=None):
    """Estimated z on the (2K+1)^2 offset grid (pixels; offset o = (di, dj)) from image
    maxima. Returns (z, n_peaks); z[K, K] = 0, NaN where nothing is known."""
    sig = noise_sigma(I)
    if peaks is None:
        # maxima that stand high in the image: TipCheck grain apexes, grating ridges and
        # the rims of grating lines (roughness maxima on their tops). On a flat image all
        # maxima count (roughness grains sharper than the tip still show its apex).
        lo = float(np.percentile(I, 5))
        relief = float(np.percentile(I, 99.5)) - lo
        half = max(3, K // 2) if half is None else half
        peaks = find_peaks(I, half=half, border=half + 2)
        if len(peaks) and relief > 20 * noise_sigma(I):
            hgt = I[peaks[:, 0], peaks[:, 1]] - lo
            peaks = peaks[hgt > 0.5 * relief]
    if len(peaks) == 0:
        return None, 0
    if len(peaks) > max_peaks:   # the highest are most likely apex contacts on sharp features
        peaks = peaks[np.argsort(-I[peaks[:, 0], peaks[:, 1]])[:max_peaks]]
    par = _ray_parents(K)
    DI, DJ = par[0], par[1]
    ny, nx = I.shape
    P = np.pad(np.asarray(I, float), K, mode="constant", constant_values=np.nan)   # outside: unknown
    reps = []
    for i, j in peaks:
        a, b = snap_peak(I, int(i), int(j), tol=3 * sig) if snap else (int(i), int(j))
        if a < 2 or b < 2 or a >= ny - 2 or b >= nx - 2:
            continue
        r = I[a, b] - P[a + K - DI, b + K - DJ]      # z(o) >= I(s) - I(s - o)
        if convex:
            r = _convex_cut(r, K, par, 3 * sig * math.sqrt(2))
        reps.append(r)
    if not reps:
        return None, 0
    reps = np.array(reps)
    cnt = np.sum(np.isfinite(reps), axis=0)
    srt = np.sort(np.where(np.isfinite(reps), reps, -np.inf), axis=0)
    k = min(rank, len(reps))
    z = srt[-k]
    z = np.where((cnt >= k) & np.isfinite(z), z, np.nan)
    z[K, K] = 0.0
    return z, len(reps)


# ----------------------------------------------------------------------------
# 2. fit radius and half-angle (one-sided: the estimate is a lower bound)
# ----------------------------------------------------------------------------
SHAPES = ("sphere", "punch")       # the twin's tip shapes (Parameters/Lever & tip/tip_shape)


def profile_model(r, R, th, shape="sphere"):
    """Height of an axially symmetric tip at distance r from its axis (m).
    sphere: apex sphere of radius R joined tangentially to a cone of half-angle th.
    punch : flat end of radius R, then a cone of half-angle th."""
    if shape == "punch":
        return np.maximum(r - R, 0.0) / math.tan(th)
    rt = R * math.cos(th)
    return np.where(r <= rt, R - np.sqrt(np.maximum(R * R - r * r, 0.0)),
                    R * (1 - math.sin(th)) + (r - rt) / math.tan(th))


def radial_envelope(z, dx, dy):
    """Upper envelope of the estimate against the distance from the apex: per 1-pixel-wide
    ring, the offset with the largest bound (its exact radius and value). The twin's tips
    are axially symmetric, so the tightest bound in any direction holds in all directions;
    this lets a grating (edges in one direction only) or a few sharp grains still give the
    whole profile, and keeps loose bounds in other directions out of the fit."""
    K = z.shape[0] // 2
    DI, DJ = np.mgrid[-K:K + 1, -K:K + 1]
    r = np.hypot(DJ * dx, DI * dy)
    w = min(dx, dy)
    ring = np.rint(r / w).astype(int)
    out_r, out_z = [], []
    for b in range(1, K + 1):
        m = (ring == b) & np.isfinite(z)
        if not m.any():
            continue
        k = np.argmax(np.where(m, z, -np.inf))
        out_r.append(r.ravel()[k]); out_z.append(z.ravel()[k])
    return np.array(out_r), np.array(out_z)


def fit_tip(z, dx, dy, sigma=0.1e-9, loose=0.5e-9, floor=None, R_range=(1e-9, 100e-9),
            th_range_deg=(3.0, 45.0)):
    """Radius, half-angle and shape from the radial envelope of the estimate z (m).

    The envelope is a LOWER bound on the tip profile (the tip is at least this sharp), tight
    only where the sample was sharper than the tip. So:
    1. RADIUS from the apex rings alone (r <= 0.7 R: inside the apex sphere for any half-angle
       up to 45 deg): one-sided loss per ring, d = bound - model, (d / sigma)^2 if d > 0 (model
       below a lower bound: impossible) and log(1 + (d / loose)^2) if d < 0 (the bound may be
       loose). Rings far out on the flank do not pull the radius (on blunt samples such as the
       twin's TipCheck, whose facets are ~30 deg from vertical, they show the sample, not the tip).
    2. HALF-ANGLE = the bluntest cone that stays above every ring of the envelope (within
       2 sigma), given that radius: the standard outer bound of blind reconstruction. It is the
       true half-angle where the sample has steeper flanks than the tip, otherwise the sample's.
    3. SHAPE: sphere (sphere-capped cone) or punch (flat end of radius R, then the cone). The
       punch radius is where the bound stops being flat; the half-angle as in 2. Both fits are
       then compared on the same rings near the apex (bound below tol + 4 nm); the punch is
       chosen only if it explains them clearly better (loss < 0.7 x the sphere's).
    Returns the best fit as a dict and the fits of both shapes."""
    re, ze = radial_envelope(z, dx, dy)
    if floor is None:
        floor = 2 * sigma
    known = ze > floor
    tol = 2 * sigma

    def theta_max(R, shape):
        """Bluntest half-angle (rad) whose profile stays above all rings (within tol)."""
        lo, hi = math.radians(th_range_deg[0]), math.radians(th_range_deg[1])
        if np.all(ze - profile_model(re, R, hi, shape) <= tol):
            return hi
        if np.any(ze - profile_model(re, R, lo, shape) > tol):
            return lo
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if np.all(ze - profile_model(re, R, mid, shape) <= tol):
                lo = mid
            else:
                hi = mid
        return lo

    def apex_loss(R, shape, r_apex):
        m = re <= r_apex
        if m.sum() < 2:
            return float("inf")
        th = theta_max(R, shape)
        d = ze[m] - profile_model(re[m], R, th, shape)
        pen = np.where(d > 0, (d / sigma) ** 2, np.log1p((d / loose) ** 2))
        # rings outside the apex: only the hard side (model below a bound) counts
        dout = ze[~m] - profile_model(re[~m], R, th, shape)
        pen_out = np.where(dout > tol, ((dout - tol) / sigma) ** 2, 0.0)
        return float((np.sum(pen) + np.sum(pen_out)) / m.sum())

    def common_loss(R, th, shape, h_c):
        """For choosing the shape: both models on the same rings (bound below h_c),
        saturating on both sides, plus the hard side beyond the tolerance."""
        m = ze <= h_c
        if m.sum() < 2:
            return float("inf")
        d = ze[m] - profile_model(re[m], R, th, shape)
        lc = max(loose, 2 * sigma)
        pen = np.log1p((d / lc) ** 2) + np.where(d > tol, ((d - tol) / sigma) ** 2, 0.0)
        return float(np.mean(pen))

    def punch_fit():
        """Flat end: the bound stays flat (within tol) out to the edge of the flat end, then
        rises along the cone. R = where the flat part ends, refined with the common loss."""
        k = 0
        while k < len(re) and ze[k] <= tol:
            k += 1
        if k == 0:
            r_cross = 0.5 * re[0] if len(re) else 0.0
        elif k >= len(re):
            r_cross = float(re[-1])
        else:
            r0, r1, z0, z1 = re[k - 1], re[k], ze[k - 1], ze[k]
            r_cross = float(r0 + (tol - z0) / max(z1 - z0, 1e-15) * (r1 - r0))
        h_c = tol + 4e-9
        best = None
        for R in np.linspace(max(0.2e-9, 0.6 * r_cross), max(0.5e-9, 1.1 * r_cross), 41):
            th = theta_max(R, "punch")
            e = common_loss(R, th, "punch", h_c)
            if best is None or e < best[0]:
                best = (e, float(R), th)
        return best[1], best[2], r_cross

    fits = []
    Rg = np.exp(np.linspace(math.log(R_range[0]), math.log(R_range[1]), 60))
    for shape in SHAPES:
        if shape == "punch":
            R, th, r_cross = punch_fit()
            d = ze - profile_model(re, R, th, shape)
            tight = known & (np.abs(d) < 2 * loose + tol)
            fits.append({"shape": shape, "R_m": R, "half_angle_deg": float(np.degrees(th)), "loss": float("nan"),
                         "r_apex_m": r_cross, "n_apex_rings": int(np.sum(re <= r_cross)),
                         "rms_tight_m": float(np.sqrt(np.mean(d[tight] ** 2))) if tight.any() else float("nan"),
                         "n_flank_tight": int(np.sum(tight & (re > 1.15 * R))),
                         "max_height_known_m": float(ze[known].max()) if known.any() else 0.0})
            continue
        # the apex region depends on R itself: iterate from a wide guess
        r_apex = re[min(len(re) - 1, 3)] if len(re) else 0.0
        R = None
        for _ in range(4):
            losses = [apex_loss(Rk, shape, r_apex) for Rk in Rg]
            k = int(np.argmin(losses))
            # refine on a fine log grid around the best
            fine = np.exp(np.linspace(math.log(Rg[max(k - 1, 0)]), math.log(Rg[min(k + 1, len(Rg) - 1)]), 41))
            fl = [apex_loss(Rk, shape, r_apex) for Rk in fine]
            R = float(fine[int(np.argmin(fl))])
            new_r = max(0.7 * R, re[1] if len(re) > 1 else 0.0) if shape == "sphere" else max(1.2 * R, re[1])
            if abs(new_r - r_apex) < 0.5 * min(dx, dy):
                r_apex = new_r
                break
            r_apex = new_r
        th = theta_max(R, shape)
        e = apex_loss(R, shape, r_apex)
        d = ze - profile_model(re, R, th, shape)
        tight = known & (np.abs(d) < 2 * loose + tol)
        rb = R * math.cos(th) if shape == "sphere" else R
        fits.append({"shape": shape, "R_m": R, "half_angle_deg": float(np.degrees(th)), "loss": e,
                     "r_apex_m": float(r_apex), "n_apex_rings": int(np.sum(re <= r_apex)),
                     "rms_tight_m": float(np.sqrt(np.mean(d[tight] ** 2))) if tight.any() else float("nan"),
                     "n_flank_tight": int(np.sum(tight & (re > 1.15 * rb))),
                     "max_height_known_m": float(ze[known].max()) if known.any() else 0.0})
    # shape: both fits on the same rings near the apex (bound below tol + 4 nm)
    h_c = tol + 4e-9
    for f in fits:
        f["loss"] = common_loss(f["R_m"], math.radians(f["half_angle_deg"]), f["shape"], h_c)
    best = dict(fits[0])
    if fits[1]["loss"] < 0.7 * fits[0]["loss"]:
        best = dict(fits[1])
    best["theta_measured"] = bool(best["n_flank_tight"] >= 4 and best["half_angle_deg"] < th_range_deg[1] - 0.5)
    best["sides"] = 0                      # kept for older readers: the twin has no pyramids
    best["envelope_r_m"] = re.tolist()
    best["envelope_z_m"] = ze.tolist()
    return best, fits



# ----------------------------------------------------------------------------
# 3. ALL-PIXEL test (v4, 2026-12-15): the bluntest tip that leaves the image unchanged
# ----------------------------------------------------------------------------
# An image made by a tip t is unchanged by a grey-scale OPENING with t (erode, then dilate):
# I = h (+) t  implies  (I (-) t) (+) t = I. It is also unchanged by any SHARPER tip of the
# same family (a sphere-capped cone of radius R is a sphere-capped cone of radius R' < R
# dilated by a ball), but a tip BLUNTER than the true one cannot reproduce the image's
# sharpest corners, and the opening cuts them off. So the mean residual I - opening(I, t_R)
# stays at the noise level while R is below the true radius and rises steeply above it.
# The radius is the knee of that curve (two-segment fit). This uses every pixel: grating
# edges, step corners, grain apexes and sharp roughness, not only image maxima (which is why
# it works on gratings where the maxima method does not). Same principle as Villarrubia's
# blind reconstruction (J. Res. NIST 102:425, 1997), restricted to the twin's two tip
# families. Shape: each family (sphere, punch; both with a sharp 5 deg cone so that only the
# end of the tip matters) gives its knee; the family whose knee tip leaves the smaller
# residual explains the image better. Half-angle: the knee of the residual against the cone
# angle at that radius, if the residual rises at all (it needs sample features taller than
# the rounded end).
# Checked 2026-12-15: real twin lamellar grating (10 nm deep), sphere 25 nm -> 24.7 nm;
# twin TipCheck punch 25 nm -> 24.7 / 25.5 nm (punch chosen); twin TipCheck sphere 25 nm ->
# 30.6 nm (the effective tip of gentle attractive imaging, as the maxima method); simulated
# TipCheck, 8 random tips 7-35 nm: median radius error 3 %. Smooth samples (sinusoidal
# grating, flat) carry little tip information: the result is then flagged low confidence.

def axisym_offsets(R, th, shape, dx, dy, zcap):
    """Offsets (di, dj) and heights z (m) of an axisymmetric tip where z <= zcap."""
    if shape == "punch":
        rmax = R + zcap * math.tan(th)
    else:
        rt, zt = R * math.cos(th), R * (1 - math.sin(th))
        rmax = math.sqrt(max(0.0, 2 * R * zcap - zcap * zcap)) if zcap <= zt else rt + (zcap - zt) * math.tan(th)
    Ki, Kj = int(rmax / dy) + 1, int(rmax / dx) + 1
    DI, DJ = np.mgrid[-Ki:Ki + 1, -Kj:Kj + 1]
    z = profile_model(np.hypot(DI * dy, DJ * dx), R, th, shape)
    m = z <= zcap
    return DI[m], DJ[m], z[m]


def _shift_op(I, di, dj, z, op, sign):
    """out(y) = op over offsets o of [I(y + o) + sign * z(o)]; pixels outside the image are ignored."""
    ny, nx = I.shape
    K = int(max(np.abs(di).max(), np.abs(dj).max()))
    fill = np.inf if op is np.minimum else -np.inf
    P = np.full((ny + 2 * K, nx + 2 * K), fill)
    P[K:K + ny, K:K + nx] = I
    out = np.full(I.shape, fill)
    for a, b, h in zip(di, dj, z):
        op(out, P[K + a:K + a + ny, K + b:K + b + nx] + sign * h, out=out)
    return out


def opening_residual(I, R, th, shape, dx, dy, zcap, border):
    """Mean of I - opening(I, tip) inside the border (m)."""
    di, dj, z = axisym_offsets(R, th, shape, dx, dy, zcap)
    E = _shift_op(I, di, dj, z, np.minimum, +1.0)       # erosion: best upper bound of the surface
    O = _shift_op(E, -di, -dj, z, np.maximum, -1.0)     # dilate it again = image that tip would give
    return float((I - O)[border:-border, border:-border].mean())


def knee_fit(x, c):
    """Continuous two-segment line fit; returns (break x, slope before, slope after)."""
    x = np.asarray(x, float)
    c = np.asarray(c, float)
    best = None
    for k in range(2, len(x) - 2):
        X = np.c_[np.ones_like(x), x, np.maximum(x - x[k], 0)]
        coef, *_ = np.linalg.lstsq(X, c, rcond=None)
        sse = float(((X @ coef - c) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, x[k], coef)
    _, b, coef = best
    return float(b), float(coef[1]), float(coef[1] + coef[2])


def _family_radius(I, dx, dy, shape, zcap, border, Rmin=1e-9, Rmax=100e-9, n=36):
    th = math.radians(5.0)
    Rs = np.geomspace(Rmin, Rmax, n)
    c = []
    for R in Rs:
        c.append(opening_residual(I, R, th, shape, dx, dy, zcap, border))
        if len(c) > 8 and c[-1] > max(30 * max(c[0], 1e-12), 3e-9):   # far past the knee
            break
    Rs, c = Rs[:len(c)], np.array(c)
    b, _, _ = knee_fit(Rs, c)
    m = Rs <= 2.2 * b
    if m.sum() >= 6:
        b, _, _ = knee_fit(Rs[m], c[m])
    Rf = np.linspace(0.75 * b, 1.3 * b, 12)                 # refine around the knee
    cf = np.array([opening_residual(I, R, th, shape, dx, dy, zcap, border) for R in Rf])
    keep_lo, keep_hi = Rs < 0.75 * b, (Rs > 1.3 * b) & (Rs <= 2.2 * b)
    xs = np.r_[Rs[keep_lo], Rf, Rs[keep_hi]]
    cs = np.r_[c[keep_lo], cf, c[keep_hi]]
    o = np.argsort(xs)
    xs, cs = xs[o], cs[o]
    b, s1, s2 = knee_fit(xs, cs)
    return {"R_m": b, "residual_at_knee_m": float(np.interp(b, xs, cs)), "slope_ratio": s2 / max(s1, 1e-30),
            "curve_R_m": xs.tolist(), "curve_residual_m": cs.tolist()}


def opening_estimate(I, dx, dy, sigma, border=None, th_grid_deg=np.arange(5.0, 46.0, 2.5)):
    """Radius, shape and half-angle from the all-pixel opening test (see the block comment)."""
    zcap = float(np.percentile(I, 99.5) - np.percentile(I, 0.5)) + 2e-9
    border = border or max(8, int(0.06 * min(I.shape)))
    fam = {s: _family_radius(I, dx, dy, s, zcap, border) for s in SHAPES}
    shape = min(fam, key=lambda s: fam[s]["residual_at_knee_m"])
    R = fam[shape]["R_m"]
    c = np.array([opening_residual(I, R, math.radians(t), shape, dx, dy, zcap, border) for t in th_grid_deg])
    th, _, _ = knee_fit(th_grid_deg, c)
    rise = float(c[-1] - c[0])
    measured = rise > max(10 * sigma, 0.5e-9)
    other = [s for s in SHAPES if s != shape][0]
    margin = fam[other]["residual_at_knee_m"] / max(fam[shape]["residual_at_knee_m"], 1e-15)
    return {"R_m": R, "shape": shape, "half_angle_deg": th, "theta_measured": bool(measured),
            "theta_residual_rise_m": rise, "shape_margin": float(margin), "relief_m": zcap - 2e-9,
            "families": {s: {k: v for k, v in fam[s].items()} for s in SHAPES}}


def estimate_tip(I, dx, dy, K=None, h_max=60e-9, half=None, retrace=None, despike_lines=False, use_opening=True):
    """Whole pipeline on a height image I (m) with pixel sizes dx, dy (m). Give the retrace
    image too (retrace=...) so scan glitches can be removed (merge_trace_retrace).
    despike_lines: extra line-to-line glitch filter for a single image (may clip the apex
    image of very sharp tips, so off by default)."""
    n_spikes = 0
    if retrace is not None:
        I, n_spikes = merge_trace_retrace(I, retrace)
    I, n3 = remove_point_spikes(np.asarray(I, float))
    n_spikes += n3
    if despike_lines:
        I, n2 = despike(np.asarray(I, float))
        n_spikes += n2
    I = I - np.median(I)
    sig = noise_sigma(I)
    if K is None:
        K = int(min(40, max(6, math.ceil(h_max * math.tan(math.radians(40)) / min(dx, dy)))))
    # (a) maxima method (v3): tight on sharp isolated features (TipCheck), kept as a cross-check
    z, n = blind_shape(I, K, half=half)
    peak_fit, fits = (None, [])
    if z is not None:
        peak_fit, fits = fit_tip(z, dx, dy, sigma=max(0.1e-9, 2 * sig))
    if not use_opening:
        if peak_fit is None:
            return {"ok": False, "reason": "no image maxima found"}
        return {"ok": True, "method": "maxima", "n_peaks": n, "K_px": K, "fit": peak_fit, "all_fits": fits,
                "shape_m": z, "noise_m": sig, "dx_m": dx, "dy_m": dy, "n_spikes_fixed": n_spikes}
    # (b) all-pixel opening test (v4): primary, works on gratings and steps too
    op = opening_estimate(I, dx, dy, sig)
    fit = dict(op)
    fit.update({"rms_tight_m": float("nan"), "n_flank_tight": 0, "sides": 0})
    agree = None
    if peak_fit is not None and peak_fit["shape"] == op["shape"]:
        agree = abs(peak_fit["R_m"] - op["R_m"]) / op["R_m"]
    # confidence: shape clearly preferred and the image has features taller than ~5 nm
    conf = "high" if (op["shape_margin"] > 1.3 and op["relief_m"] > 5e-9) else "low"
    fit["confidence"] = conf
    fit["maxima_method_R_m"] = None if peak_fit is None else peak_fit["R_m"]
    fit["maxima_method_shape"] = None if peak_fit is None else peak_fit["shape"]
    fit["methods_agree_within"] = agree
    return {"ok": True, "method": "opening", "n_peaks": n, "K_px": K, "fit": fit, "all_fits": fits,
            "peak_fit": peak_fit, "shape_m": z if z is not None else np.full((2 * K + 1, 2 * K + 1), np.nan),
            "noise_m": sig, "dx_m": dx, "dy_m": dy, "n_spikes_fixed": n_spikes}
