"""Height-only period folding, adapted from the team's p5_fold_test.
Inputs: registered height images in nm. No instrument, sample labels or truth channels.
A symmetric trapezoid's wall slope and a cone's slope cannot always be separated.
Fit the shallower observable slope directly. A punch has a flat plateau of unknown
width, so its radius is not a free parameter in the linear-edge alternative.
"""
import numpy as np
from scipy.optimize import least_squares, minimize, minimize_scalar
from scipy.signal.windows import tukey

MAX_POINTS = 4200
MIN_WAVES = 2.15


def frequency(h):
    """Estimate the grating vector in cycles across the frame, including slant."""
    ny, nx = h.shape
    yy, xx = np.mgrid[:ny, :nx]
    x, y = (xx+.5)/nx-.5, (yy+.5)/ny-.5
    z = h - h.mean()
    z = z - np.mean(z*x)/np.mean(x*x)*x - np.mean(z*y)/np.mean(y*y)*y
    win = tukey(ny, .5)[:, None]*tukey(nx, .5)
    # Use a window for the frequency estimate only. Fit the original pixel coordinates.
    zw = z*win
    fft = np.abs(np.fft.rfft2(zw, s=(ny*2, nx*2), axes=(0, 1)))
    iy, ix = np.unravel_index(np.argmax(fft), fft.shape)
    f = np.array([ix/2, np.fft.fftfreq(ny*2)[iy]*ny])
    # A single dominant orientation must also explain a substantial part of the frame.
    if np.linalg.norm(f) < 1:
        return x, y, f, 0., 0.
    idx = np.arange(z.size)
    if idx.size > 24000:
        idx = np.random.default_rng(83).choice(idx, 24000, replace=False)
    coords = np.stack((x.ravel()[idx], y.ravel()[idx]))
    weights = zw.ravel()[idx]
    scale = np.sum(np.abs(weights)) or 1.

    def objective(v):
        arg = -2j*np.pi*(v[0]*coords[0] + v[1]*coords[1])
        ph = weights*np.exp(arg)/scale
        val = ph.sum()
        grad = -2j*np.pi*(coords*ph).sum(axis=1)
        return -abs(val)**2, -2*np.real(grad*val.conjugate())

    opt = minimize(objective, f, method="L-BFGS-B", jac=True, bounds=list(zip(f-.55, f+.55)))
    if opt.success:
        f = opt.x
    a = np.exp(-2j*np.pi*(x*f[0]+y*f[1]))
    c = np.sum(zw*a)
    power = 2*abs(c)**2/max(float(np.sum(win)*np.sum(z*z*win)), 1e-12)
    return x, y, f, float(min(1., power)), float(-np.angle(c)/(2*np.pi))


def profile(params, x, y, width, height, curved):
    """Dilation of a periodic trapezoid. Coordinates in centred frame fractions."""
    fx, fy, centre, halfwidth, depth, theta, top, sx, sy = params[:9]
    pitch = 1/np.hypot(fx/width, fy/height)
    t = fx*x+fy*y-centre
    d = np.maximum(0., (np.abs(t-np.rint(t))-halfwidth)*pitch)
    th = np.radians(theta)
    if curved:
        radius = params[9]
        rc = radius*np.cos(th)
        rise = radius - np.sqrt(np.maximum(radius**2-np.minimum(d, rc)**2, 0.))
        rise += np.maximum(d-rc, 0.)/np.tan(th)
    else:
        rise = d/np.tan(th)
    return top + sx*x + sy*y - np.minimum(depth, rise)


def fit_surface(x, y, z, width, height, f, phase, noise, curved, prior=None):
    floor, top = np.percentile(z, [3, 97])
    relief = max(.1, top-floor)
    pitch = 1/np.hypot(f[0]/width, f[1]/height)
    span = max(3., .6*relief)
    lo = [f[0]-.55, f[1]-.55, phase-.2, .002, .70*relief, 1., top-span, -span, -span]
    hi = [f[0]+.55, f[1]+.55, phase+.2, .485, 1.5*relief, 66., top+span, span, span]
    if curved:
        lo.append(.5)
        hi.append(130.)
    # The measured width near the top already includes some corner rounding.
    # Compensate for each initial radius instead of initiating all at the same width.
    band = max(.06*relief, 2*noise)
    high_fraction = np.mean(z >= top-band)
    starts = []
    if prior is not None:
        starts.append(prior)
    else:
        for r, angle in ([(4., 12.), (16., 28.), (40., 15.), (82., 32.)] if curved
                         else [(0., 18.), (0., 45.)]):
            b = min(band, r*(1-np.sin(np.radians(angle))))
            rounding = np.sqrt(max(0., 2*r*b-b*b))+(band-b)*np.tan(np.radians(angle))
            hw = max(.012, .5*high_fraction-rounding/pitch)
            starts.append([*f, phase, hw, relief, angle, top, 0., 0.] + ([r] if curved else []))

    def residual(p):
        return profile(p, x, y, width, height, curved)-z

    best = None
    for start in starts:
        p = np.clip(start, np.add(lo, 1e-7), np.subtract(hi, 1e-7))
        # Broad first fit permits recovery when a starting edge misses its wall.
        for loss, size in (("linear", 1.), ("soft_l1", max(.15, noise*2))):
            sol = least_squares(residual, p, bounds=(lo, hi), loss=loss, f_scale=size,
                                x_scale="jac", max_nfev=95, ftol=1e-8, xtol=1e-8)
            p = sol.x
        if sol.success and np.isfinite(sol.cost) and (best is None or sol.cost < best.cost):
            best = sol
    if best is None:
        raise ValueError("no converged edge model")
    return best


def inspect_frame(h, dx, dy, retrace=None):
    """Return None for nonperiodic images. Periodic rejections must not fall through
    to morphology, which can misinterpret the grating's duty as a punch radius."""
    average = h if retrace is None else (h+retrace)*.5
    x, y, f, power, phase = frequency(average)
    if power < .22:
        return None
    ny, nx = h.shape
    width, height = dx*nx, dy*ny
    cycles = float(np.linalg.norm(f))
    pitch = float(1/max(1e-18, np.hypot(f[0]/width, f[1]/height)))
    diagnostic = dict(fundamental_power=power, cycles=cycles, pitch_nm=pitch)
    def reject(why):
        return dict(status="uncertain", shape=None, radius_nm=None, route="periodic",
                    confidence="low", reason=why, diagnostics=diagnostic)

    if cycles < MIN_WAVES or np.hypot(f[0]/nx, f[1]/ny) > 1/7:
        return reject("too few periods or too few pixels per period")
    if retrace is not None:
        diff = h-retrace
        noise = float(.7413*np.median(np.abs(diff-np.median(diff))))
    else:
        noise = .1
    diagnostic["noise_nm"] = noise
    # Keep memory and runtime bounded, maintaining coverage on both axes.
    # Separate spatial subsets for fitting and checking. Use different directions
    # as well as different pixels for the validation when retrace is available.
    idx = np.random.default_rng(79).permutation(h.size)
    n = min(MAX_POINTS, len(idx)//2)
    a, b = idx[:n], idx[n:2*n]
    def data(i, frame):
        return x.ravel()[i], y.ravel()[i], frame.ravel()[i]
    params = (width, height, f, phase, noise)
    train = data(a, h)
    check = data(b, retrace if retrace is not None else h)
    sphere = fit_surface(*train, *params, True)
    linear = fit_surface(*train, *params, False)
    refit = fit_surface(*check, *params, True, prior=sphere.x)
    depth = float(sphere.x[4])
    r = float(sphere.x[9])
    r2 = float(refit.x[9])

    # Register at most half a projected pixel of constant directional lag.
    # Learn the offset on the training coordinates only. The same offset applies
    # to both model families. Large shifts or distortions should still fail.
    shift = 0.
    if retrace is not None:
        max_phase = .50*np.hypot(f[0]/nx, f[1]/ny)
        def alignment(delta):
            cp = sphere.x.copy()
            cp[2] += delta
            diff = profile(cp, train[0], train[1], width, height, True)-retrace.ravel()[a]
            return np.mean(np.abs(diff-np.median(diff)))
        reg = minimize_scalar(alignment, method="bounded", bounds=(-max_phase,max_phase))
        if reg.success and reg.fun < .97*alignment(0.):
            shift = float(reg.x)
    diagnostic["registration_nm"] = shift*pitch

    def errors(p, curved):
        p = p.copy()
        p[2] += shift
        predicted = profile(p, check[0], check[1], width, height, curved)
        delta = check[2]-predicted
        delta = delta-np.median(delta)
        return float(np.sqrt(np.mean(np.minimum(np.abs(delta), .35*depth)**2)))

    es = errors(sphere.x, True)
    el = errors(linear.x, False)
    diagnostic.update(curved_holdout_nm=es, linear_holdout_nm=el, depth_nm=depth,
                      radius_candidates_nm=[r, r2], slope_angle_deg=float(sphere.x[5]),
                      slant_deg=float(np.degrees(np.arctan2(sphere.x[1]/height, sphere.x[0]/width))))
    if min(es, el) > min(.12*depth, max(.45, .025*depth, 3*noise)):
        return reject("held-out profile error too high for a trapezoid")
    # Linear edges can be an unresolved small sphere. Record possible punch evidence
    # without a numeric punch radius or an overconfident shape call.
    if es > .78*el or el-es < max(.025, noise*.25):
        diagnostic["edge_type"] = "linear or unresolved rounding"
        return reject("no distinct spherical rounding, punch radius confounded with ridge width")
    if not (2 <= r <= 100 and 2 <= r2 <= 100) or abs(r2-r) > .15*min(r, r2):
        return reject("unstable or out-of-range radius")
    for sol, samples in ((sphere, train), (refit, check)):
        p = sol.x
        if np.any(sol.active_mask[[0, 1, 2, 3, 4, 9]]):
            return reject("geometry or radius reached a bound")
        # Distinct sampled positions are required even if many rows repeat.
        u = samples[0]*p[0]+samples[1]*p[1]-p[2]
        dist = (np.abs(u-np.rint(u))-p[3])/np.hypot(p[0]/width, p[1]/height)
        cap = min(p[9]*(1-np.sin(np.deg2rad(p[5]))), p[4])
        reach = np.sqrt(max(0., 2*p[9]*cap-cap**2))
        sel = (dist > 0) & (dist < reach)
        occupied = np.unique(np.floor(8*dist[sel]/max(reach, 1e-12))).size
        values = profile(p, samples[0], samples[1], width, height, True)
        drop = p[6]+p[7]*samples[0]+p[8]*samples[1]-values
        if np.mean(dist < 0) < .05:
            return reject("no resolved top plateau")
        # A blunt tip cannot always reach the groove floor. In that case only
        # accept radius evidence from well-sampled curvature on BOTH shoulders.
        if np.mean(drop > .995*p[4]) < .035:
            diagnostic["groove_floor_unresolved"] = True
            inside = sel & (drop <= .85*np.max(drop))
            sides = u-np.rint(u)
            for direction in (-1, 1):
                arm = inside & (direction*sides > 0)
                if (np.sum(arm) < 16 or np.ptp(drop[arm]) < max(2., 8*noise) or
                        len(np.unique(np.round(dist[arm], 1))) < 6):
                    return reject("groove floor missing and too little corner curvature")
        if occupied < 4 or sel.sum() < 15 or cap < max(.8, 5*noise):
            return reject("insufficient independent samples of the rounded corner")
    diagnostic["edge_type"] = "resolved rounded corner"
    return dict(status="estimated", shape="sphere", radius_nm=(r+r2)/2,
                confidence="image", route="periodic", diagnostics=diagnostic,
                reason="rounded edges verified on held-out pixels")
