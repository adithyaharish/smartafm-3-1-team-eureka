"""
gain_tuner.py -- Problem 4 (self-tuning feedback), v3: the lag-law tuner.
Pure numpy + standard library. Reads ONLY Height, Amplitude and Phase (Trace and Retrace).

Tune the loop's TIME CONSTANT, not its gain number
--------------------------------------------------
A loop that is too slow makes the trace trail the surface one way and the retrace the other way. That
trail (the lag) is the loop's time constant, and for integral feedback it falls exactly as 1/gain:

        lag x gain = C          (the lag law: constant for one probe, setpoint and sample)

One line at ANY gain therefore predicts the lag at every other gain before it is scanned. The tuner aims
at a lag in microseconds (176 us: where the twin's good locks sat, 0.085-0.10 px at 1 Hz / 256 points)
and never picks a gain whose predicted lag is below a floor (156 us; the twin rang at 105-121 us). It
finds the stability ceiling without ringing. Published tuners (vendor guides; Bruker, Veeco and Keysight
patents; Kohl et al. 2016) raise the gain until the loop oscillates, then back off.

A. Per line (`diagnose`), observable channels only, every number dimensionless or in time:
   * lag: trace - retrace projected on the slope of the coherent height (sub-pixel), with its t-statistic.
   * scan-reversal spectroscopy (cross-check of the lag): the retrace is the same surface seen through the
     loop's time-reverse, so  Trace(k) x conj(Retrace(k)) = |Surface(k)|^2 x T(jkv)^2.  Its phase is twice
     the closed-loop phase at every spatial frequency the sample excites, whatever the (unknown) surface.
     The low-band phase slope is the loop lag, free of edge overshoot.
   * integrator identity: with integral feedback the Height channel is the time-integral of the amplitude
     error, dZ = -Ki e dt. Regressing the pixel-to-pixel height change on the error measures Ki in 1/s
     (what the software gain number means on this instrument) from any line, even one far too slow to
     track; with the lag it gives kappa = dA/dz, the tip-sample interaction slope, line by line.
   * ringing evidence: residual-dominated incoherent pixel noise, the lag law collapsing (lag x gain far
     below its reference), the identity breaking down (fast oscillation aliases between pixels), a
     residual blow-up against lines at lower gain.
B. Control (`GainTuner`), on the gain directly with every threshold in time or as a ratio:
   * measured line: target = C / lag_target (C corrected for the ~20 % low-gain bias seen on the twin),
     never above C / lag_floor or a learned ceiling. One jump, one check, lock.
   * line too slow to measure: identity jump to 1 / (Ki per unit x kappa_max x lag_target), a gain that
     cannot be faster than the target for any physical interaction slope (kappa <= kappa_max); a fixed
     x30 if the identity does not hold on this instrument.
   * featureless line: the identity bound certifies that the gain cannot be ringing; without it, one
     probe at a third of the gain rules hidden ringing out.
   * invariant guard: lag x gain must not grow with gain. A rise of more than x1.3 above its value at a
     lower gain is overshoot read as lag (twin: lamellar at 200 nm, TipCheck peaks): step back and cap.
   * ringing: back to the best verified gain and lock (a cut to a third if none); the lag at the
     ringing gain raises the floor for the rest of the run.
   * locked: two-sided CUSUM on ln(lag x gain): a faster loop is re-targeted down at once, a slower one
     up (re-checked by the invariant guard); lag x gain and residual rising together is overshoot.
C. Guards: unreadable lines hold the gain; phase regime flips hold it (setpoint, not gain); a retrace in
   reverse pixel order is detected; the gain always stays inside the caller's limits (twin.schema()).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

__all__ = ["LineDiag", "diagnose", "GainTuner", "TunerConfig", "RISK"]

DT_PX_DEFAULT = 1.0 / 512.0          # 1 Hz, 256 points: used only if the caller gives no pixel time


# ================================================================================================
# A. Diagnostics
# ================================================================================================
@dataclass
class LineDiag:
    ok: bool = False                # enough finite data to judge this line
    e_amp: float = float("nan")     # RMS(A - A_sp) / A_sp, trace and retrace
    e_tr: float = float("nan")      # std(H_T - H_R) / robust height scale
    trr: float = float("nan")       # std(H_T - H_R), in the data's height unit
    err: float = float("nan")       # RMS(A - A_sp), in the data's amplitude unit
    lag_px: float = float("nan")    # loop lag in pixels from the trace-retrace fit (> 0: lagging)
    lag_t: float = float("nan")     # t-statistic of that fit (|lag| / standard error)
    lag_xc_px: float = float("nan") # lag from the trace-retrace cross-correlation peak (large lags)
    heavy_lag: bool = False         # the cross-correlation shows a clear trace/retrace shift
    xc_peak: float = float("nan")
    xc_zero: float = float("nan")
    srs_lag_px: float = float("nan")  # scan-reversal spectroscopy: lag from the low-band cross-phase slope
    srs_coh: float = float("nan")     # ... its weighted trace/retrace coherence (0..1)
    id_kdt: float = float("nan")    # integrator identity: Ki x pixel time (height change per unit error)
    id_r2: float = float("nan")     # ... share of the height changes it explains (1 = exact)
    amp_in_m: bool = False          # the Amplitude channel is in metres (the identity bound needs it)
    err_coh: float = float("nan")   # correlation of trace and retrace amplitude errors
    untracked: bool = False         # the topography sits in the error channel (loop far too slow)
    reversed_retrace: bool = False  # the retrace arrived in reverse pixel order and was flipped
    lag_share: float = float("nan") # share of the trace-retrace difference explained by lag
    res: float = float("nan")       # std of the lag-free (incoherent) trace-retrace residual
    res_share: float = float("nan") # res / trr
    noise_hd: float = float("nan")  # white-noise sigma of H_T - H_R (from second differences)
    struct: float = float("nan")    # res / noise_hd: ~1 for a noise-limited line, >> 1 for edge overshoot
    amp_hf: float = float("nan")    # share of amplitude-error energy in the top half of the band
    inc_hf: float = float("nan")    # incoherent share of the high-frequency height energy
    r_ring: float = float("nan")    # single-line ringing index 0..1 (sqrt(amp_hf inc_hf) res_share)
    p_para: float = float("nan")    # parachuting index 0..1
    phase_flip: float = float("nan")  # share of pixels where the phase jumps across 90 deg
    rough: float = float("nan")     # robust height scale used for e_tr

    def as_dict(self):
        return {k: v for k, v in asdict(self).items() if not k.startswith("_")}


def _finite(x):
    """Float array with NaNs linearly filled; None when fewer than 60 % of values are finite."""
    a = np.asarray(x, dtype=float).ravel()
    if a.size == 0:
        return None
    ok = np.isfinite(a)
    if ok.mean() < 0.6:
        return None
    if not ok.all():
        idx = np.arange(a.size)
        a = np.interp(idx, idx[ok], a[ok])
    return a


def _detrend(x):
    t = np.arange(x.size, dtype=float)
    t -= t.mean()
    d = float(np.dot(t, t))
    slope = float(np.dot(t, x - x.mean())) / d if d > 0 else 0.0
    return x - x.mean() - slope * t


def _hf_energy(x, lo):
    """(energy above lo x Nyquist, total energy without DC) of a detrended, Hann-windowed line."""
    x = _detrend(np.asarray(x, float))
    X = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2
    k0 = max(1, int(round(lo * (X.size - 1))))
    return float(X[k0:].sum()), float(X[1:].sum())


def _robust_scatter(x):
    """Noise sigma from second differences (median-based: edges and steps barely move it)."""
    d2 = np.diff(np.asarray(x, float), 2)
    if d2.size < 3:
        return 0.0
    return float(1.4826 * np.median(np.abs(d2 - np.median(d2))) / math.sqrt(6.0))


def _xc_shift(a, b, max_shift):
    """Shift s (pixels, sub-pixel) that best maps b onto a (a(x) ~ b(x - s)), peak and zero-shift
    normalised correlations. FFT cross-correlation of detrended, zero-padded lines."""
    a = _detrend(a)
    b = _detrend(b)
    n = a.size
    na, nb = float(np.dot(a, a)), float(np.dot(b, b))
    if na <= 0 or nb <= 0:
        return 0.0, 0.0, 0.0
    m = 1 << int(math.ceil(math.log2(2 * n)))
    c = np.fft.irfft(np.fft.rfft(a, m) * np.conj(np.fft.rfft(b, m)), m) / math.sqrt(na * nb)
    lags = np.r_[np.arange(0, max_shift + 1), np.arange(-max_shift, 0)]
    vals = np.r_[c[:max_shift + 1], c[m - max_shift:]]
    k = int(np.argmax(vals))
    s = float(lags[k])
    if 0 < abs(lags[k]) < max_shift:                       # parabolic sub-pixel refinement
        i = k
        left = vals[i - 1] if i - 1 >= 0 else vals[-1]
        right = vals[(i + 1) % vals.size]
        den = left - 2 * vals[i] + right
        if den < 0:
            s += 0.5 * (left - right) / den
    return s, float(vals[k]), float(c[0])


def _smooth3(x):
    if x.size < 3:
        return x.copy()
    y = x.copy()
    y[1:-1] = 0.25 * x[:-2] + 0.5 * x[1:-1] + 0.25 * x[2:]
    return y


def srs_lag(h_tr, h_rt, smooth=3, lo_frac=0.25):
    """Scan-reversal spectroscopy. Trace and retrace are the same surface H(k) seen through the closed loop
    T and its time-reverse conj(T):  Y_T = H T,  Y_R = H conj(T),  so  Y_T conj(Y_R) = |H|^2 T^2  and the
    cross-phase is 2 x the closed-loop phase at each spatial frequency k (rad/pixel), independent of H.
    A pure lag L gives cross-phase -2 k L. Returns (L in pixels from the coherence-weighted phase slope over
    the lowest lo_frac of the band, the weighted coherence). Bins are smoothed over `smooth` neighbours so
    that the coherence means something on a single line."""
    a, b = _detrend(np.asarray(h_tr, float)), _detrend(np.asarray(h_rt, float))
    n = a.size
    if n < 16:
        return float("nan"), 0.0
    w = np.hanning(n)
    A, B = np.fft.rfft(a * w), np.fft.rfft(b * w)
    ker = np.ones(smooth) / smooth
    S = np.convolve(A * np.conj(B), ker, "same")
    Pa = np.convolve(np.abs(A) ** 2, ker, "same")
    Pb = np.convolve(np.abs(B) ** 2, ker, "same")
    coh = np.abs(S) ** 2 / np.maximum(Pa * Pb, 1e-300)
    j = np.arange(S.size)
    k = 2.0 * np.pi * j / n
    psi = np.angle(S)

    def fit(jlo, jhi, d0):
        sel = (j >= jlo) & (j <= jhi)
        if sel.sum() < 2:
            return float("nan"), 0.0
        r = np.angle(np.exp(1j * (psi[sel] + 2.0 * k[sel] * d0)))      # unwrap around the coarse lag
        wt = np.abs(S[sel]) * coh[sel]
        sw = float(wt.sum())
        if not sw > 0:
            return float("nan"), 0.0
        d = d0 - float(np.sum(wt * k[sel] * r)) / (2.0 * float(np.sum(wt * k[sel] ** 2)))
        return d, float(np.sum(wt * coh[sel]) / sw)

    jn = S.size - 1
    d0, _ = fit(1, 3, 0.0)
    d0 = d0 if math.isfinite(d0) else 0.0
    jhi = max(3, int(lo_frac * jn))
    if d0 > 0:
        jhi = min(jhi, max(3, int(n / (8.0 * d0))))          # keep 2 k L < pi / 2 (no wrapping)
    return fit(1, jhi, d0)


def identity_fit(h_tr, h_rt, e_tr, e_rt):
    """Integrator identity. Integral feedback: dZ/dt = -Ki e. With pixel values, Z[p+1] - Z[p] ~ -Ki dt_px
    (e[p] + e[p+1]) / 2 along the trace; the retrace (stored in trace pixel order) runs the other way in
    time. Returns (Ki dt_px, R^2). R^2 near 1 means the Height channel is the integrated error and the loop
    is resolved by the pixels; it collapses when the loop rings faster than the pixel rate (aliasing)."""
    hT, hR, eT, eR = (np.asarray(v, float) for v in (h_tr, h_rt, e_tr, e_rt))
    if hT.size < 8:
        return float("nan"), float("nan")
    dz = np.r_[np.diff(hT), -np.diff(hR)]
    em = np.r_[0.5 * (eT[1:] + eT[:-1]), 0.5 * (eR[1:] + eR[:-1])]
    dzc, emc = dz - dz.mean(), em - em.mean()
    den, tot = float(np.dot(emc, emc)), float(np.dot(dzc, dzc))
    if not (den > 0 and tot > 0):
        return float("nan"), float("nan")
    kdt = -float(np.dot(dzc, emc)) / den
    r = dzc + kdt * emc
    return kdt, 1.0 - float(np.dot(r, r)) / tot


HF_LO = 0.55        # top 45 % of the Nyquist band counts as high frequency


def diagnose(h_tr, h_rt, a_tr, a_rt, p_tr=None, p_rt=None, setpoint=None, free_amplitude=None,
             setpoint_ratio=None, trim=0.04) -> LineDiag:
    """Dimensionless diagnostics of one scan line from observable channels only.
    Heights and amplitudes may be in any unit (m, nm, V); phase in degrees if given.
    setpoint: amplitude setpoint in the Amplitude channel's unit (ignored when implausible, e.g. a
    value in volts next to an amplitude in metres; then the line's mean amplitude is used, which
    the integral loop holds at the setpoint over a trace + retrace cycle).
    free_amplitude: free amplitude in the same unit, or setpoint_ratio = A_sp / A_free.
    trim: fraction of pixels dropped at each end (turnaround and settings-change transients)."""
    d = LineDiag()
    hT, hR, aT, aR = (_finite(v) for v in (h_tr, h_rt, a_tr, a_rt))
    if any(v is None for v in (hT, hR, aT, aR)):
        return d
    n = min(hT.size, hR.size, aT.size, aR.size)
    k = int(max(1, round(trim * n))) if n >= 32 else 0
    if n - 2 * k < 8:
        return d
    hT, hR, aT, aR = hT[k:n - k], hR[k:n - k], aT[k:n - k], aR[k:n - k]
    p_tr = None if p_tr is None or np.size(p_tr) < n else np.asarray(p_tr, float)[k:n - k]
    p_rt = None if p_rt is None or np.size(p_rt) < n else np.asarray(p_rt, float)[k:n - k]
    n = n - 2 * k
    # orientation guard: the retrace must be stored in the trace's pixel order. Flip only when the
    # reversed retrace matches far better than the best shifted direct match (a lagging loop shifts it)
    hd0, hr0 = _detrend(hT), _detrend(hR)
    nrm = float(np.linalg.norm(hd0) * np.linalg.norm(hr0))
    if nrm > 0:
        c_rev = float(np.dot(hd0, hr0[::-1])) / nrm
        c_dir = _xc_shift(hT, hR, max(2, n // 4))[1] if c_rev > 0.8 else 1.0
        if c_rev > 0.8 and c_rev > c_dir + 0.2:
            hR, aR = hR[::-1].copy(), aR[::-1].copy()
            p_rt = None if p_rt is None else p_rt[::-1].copy()
            d.reversed_retrace = True

    # --- amplitude domain ----------------------------------------------------------------------
    a_mean = float(np.mean(np.r_[aT, aR]))
    d.amp_in_m = bool(1e-11 < abs(a_mean) < 1e-6)
    sp = float(setpoint) if setpoint is not None and np.isfinite(setpoint) else float("nan")
    if not (sp > 0 and a_mean > 0 and 0.5 < sp / a_mean < 2.0):
        sp = a_mean                                 # integral action: mean A = A_sp over the cycle
    if free_amplitude is None and setpoint_ratio is not None and 0.05 < float(setpoint_ratio) < 0.99:
        free_amplitude = sp / float(setpoint_ratio)
    if not sp > 0:
        return d
    eT, eR = aT - sp, aR - sp
    d.err = float(np.sqrt(np.mean(np.r_[eT, eR] ** 2)))
    d.e_amp = d.err / sp
    sT, sR = float(np.std(eT)), float(np.std(eR))
    d.err_coh = float(np.dot(_detrend(eT), _detrend(eR)) / (eT.size * sT * sR)) if sT > 0 and sR > 0 else 0.0
    # a loop that tracks leaves small, mirrored errors (trace and retrace meet edges from opposite
    # sides); a loop far too slow leaves the topography itself, the same in both directions
    noise_e = 0.5 * (_robust_scatter(eT) + _robust_scatter(eR))
    d.untracked = bool(d.err_coh > 0.5 and d.e_amp > 0.02 and min(sT, sR) > 3.0 * max(noise_e, 1e-300))
    hfT, totT = _hf_energy(eT, HF_LO)
    hfR, totR = _hf_energy(eR, HF_LO)
    d.amp_hf = float((hfT + hfR) / (totT + totR)) if totT + totR > 0 else 0.0
    d.untracked = bool(d.untracked and d.amp_hf < 0.4)   # a slow loop leaves low-frequency error
    # integrator identity (needs no setpoint: both series are centred)
    d.id_kdt, d.id_r2 = identity_fit(hT, hR, eT, eR)

    # --- height domain: coherent mean, incoherent difference, lag fit --------------------------
    hc = 0.5 * (hT + hR)
    hd = hT - hR
    hd = hd - hd.mean()
    g = np.gradient(_smooth3(hc))
    gg = float(np.dot(g, g))
    noise = _robust_scatter(hd)
    ridge = n * (0.5 * noise) ** 2                   # slopes buried in noise do not set the lag
    beta = float(np.dot(hd, g) / (gg + ridge)) if gg + ridge > 0 else 0.0
    r = hd - beta * g
    r = r - r.mean()
    d.trr = float(np.std(hd))
    d.res = float(np.std(r))
    d.noise_hd = float(noise)
    d.struct = float(d.res / noise) if noise > 0 else float("inf")
    d.lag_px = -0.5 * beta
    se = d.res / math.sqrt(gg) if gg > 0 else float("inf")
    d.lag_t = abs(beta) / se if se > 0 else (float("inf") if beta != 0 else 0.0)
    # large lags (several pixels, beyond the linear fit): trace ~ retrace shifted by 2L
    s, c_pk, c_0 = _xc_shift(hT, hR, max(2, n // 4))
    d.lag_xc_px = 0.5 * s
    d.xc_peak, d.xc_zero = c_pk, c_0
    heavy_xc = bool(s >= 2.0 and c_pk >= 0.5 and c_pk - c_0 >= 0.1)
    reg_lag = d.lag_px
    lag_part = abs(beta) * float(np.std(g))
    if d.trr > 0:
        d.lag_share = float(min(1.0, lag_part / d.trr))
        d.res_share = float(min(1.0, d.res / d.trr))
    else:
        d.lag_share, d.res_share = 0.0, 1.0
    q75, q25 = np.percentile(hc, [75, 25])
    d.rough = float(max(q75 - q25, 3.0 * noise, 1e-30))
    d.e_tr = d.trr / d.rough
    hf_r, _ = _hf_energy(r, HF_LO)
    hf_c, _ = _hf_energy(hc, HF_LO)
    d.inc_hf = float(hf_r / (hf_r + hf_c)) if hf_r + hf_c > 0 else 0.0
    d.r_ring = float(math.sqrt(max(d.amp_hf, 0.0) * max(d.inc_hf, 0.0)) * d.res_share)
    # a large trace/retrace shift is a real lag only when the slope fit agrees, the amplitude error is
    # slow and the fit explains part of the difference (ringing can fake a shift; real lag does all three)
    d.heavy_lag = bool(heavy_xc and reg_lag >= max(0.25 * d.lag_xc_px, 0.5)
                       and d.amp_hf < 0.5 and d.res_share < 0.9)
    if d.heavy_lag:
        d.lag_px = max(d.lag_px, d.lag_xc_px)
    d.srs_lag_px, d.srs_coh = srs_lag(hT, hR)

    # --- parachuting: amplitude well above the setpoint on downhill edges (scan direction) -----
    if free_amplitude is not None and np.isfinite(free_amplitude) and free_amplitude > sp:
        thr = 0.5 * (float(free_amplitude) - sp)
    else:
        thr = max(4.0 * 1.4826 * float(np.median(np.abs(np.r_[eT, eR]))), 1e-3 * sp)
    gs = np.sign(g) * (np.abs(g) > 2.0 * max(noise, 1e-300))
    down_T, down_R = gs < 0, gs > 0                  # trace runs left->right, retrace right->left
    up_T, up_R = gs > 0, gs < 0
    hi_T, hi_R = eT > thr, eR > thr
    n_down = max(1, int(down_T.sum() + down_R.sum()))
    n_up = max(1, int(up_T.sum() + up_R.sum()))
    f_down = (np.sum(hi_T & down_T) + np.sum(hi_R & down_R)) / n_down
    f_up = (np.sum(hi_T & up_T) + np.sum(hi_R & up_R)) / n_up
    d.p_para = float(np.clip(f_down - f_up, 0.0, 1.0))

    # --- phase: jumps across 90 deg (attractive/repulsive flips) -------------------------------
    flips = []
    for p in (p_tr, p_rt):
        pp = _finite(p) if p is not None else None
        if pp is not None and pp.size > 2:
            s = pp - 90.0
            jump = np.abs(np.diff(pp)) > 20.0
            flips.append(float(np.mean((s[:-1] * s[1:] < 0) & jump)))
    d.phase_flip = float(np.mean(flips)) if flips else 0.0

    d.ok = bool(np.isfinite([d.e_amp, d.trr, d.res, d.res_share]).all())
    return d


# ================================================================================================
# B. Controller
# ================================================================================================
@dataclass
class TunerConfig:
    # what to aim at, in TIME (instrument facts; they carry over between scan rates and point counts)
    lag_target_s: float = 176e-6    # closed-loop lag to aim at (twin, 17 Dec: good locks 0.085-0.10 px x 1.953 ms)
    lag_floor_s: float = 156e-6     # never choose a gain whose predicted lag is below this (twin rang at 105-121 us)
    floor_gap: float = 1.45         # after ringing at lag L: floor >= floor_gap x L (twin: good / ringing lag ~1.5)
    lock_band: float = 1.12         # target within this ratio of the present gain: stay and lock
    # jumps
    jump_cap: float = 30.0          # largest up-step from a measured lag
    blind_step: float = 30.0        # up-step for an untracked line when the identity is not usable
    kappa_max: float = 1.25         # identity jump: interaction slope dA/dz taken as at most this
    id_r2_min: float = 0.95         # the identity is used only on lines it explains this well
    lowgain_bias: float = 1.20      # lag x gain reads this much high when the loop is far too slow (twin)
    bias_lo_px: float = 0.5         # ... no correction below this lag (pixels at the reference pixel time)
    bias_hi_px: float = 1.5         # ... full correction above this lag
    max_lag_px: float = 20.0        # a lag beyond this is not trusted (the linear fit breaks down)
    lag_t_min: float = 4.0          # a lag is measured only when the fit is this many standard errors from 0
    srs_cap: float = 1.10           # below a pixel of lag, targeting uses at most srs_cap x the scan-reversal lag
    ref_lag_px: float = 1.5         # invariant-guard references: lag at most this (reference pixels) ...
    ref_t: float = 6.0              # ... and a fit at least this many standard errors from 0
    alpha_real: float = 0.5         # after a guard step-back: lag x gain ~ gain^alpha between the two gains;
                                    # alpha below this means the lag law holds there and the alarm was false
    suspect_share: float = 0.6      # a lag-like line with this residual share (or an implausible kappa) and no
    kappa_min: float = 0.04         # ... verified line at a lower gain is checked at a third of the gain first:
                                    # edge-excited ringing lines up with the slope and reads as a large lag
    floor_cap: float = 2.5          # one ringing event raises the floor to at most this x lag_floor_s
    # stability
    inflate_tol: float = 1.30       # lag x gain up by more than this above its value at a lower gain: overshoot
    backoff: float = 1.35           # ... step back by this factor (not below that lower gain)
    ring_cut: float = 1.0 / 3.0     # ringing with no verified gain: cut to a third (60 deg phase-margin rule)
    ring_share: float = 0.9         # single-line ringing signature: residual share above this ...
    ring_rring: float = 0.7         # ... and ringing index above this (twin: 9 of 9 ringing lines, 0 of ~660 quiet)
    violent_eamp: float = 0.08      # amplitude error above 8 % of the setpoint on a line with no lag structure:
                                    # ringing, no reference needed (twin: hard ringing 0.09-0.16, quiet <= 0.06)
    regime_flip: float = 0.15       # share of pixels jumping across 90 deg that counts as regime switching
                                    # (twin: AC240 at the default setpoint sits at 0.05 on good lines)
    reliable_t: float = 6.0         # a lag moves the gain only when its fit is this many standard errors from 0
    reliable_share: float = 0.80    # ... and the lag-free residual is below this share of trace-retrace
    struct_ratio: float = 2.0       # residual above this x its white-noise level: structured (edge overshoot)
    prior_hi: float = 2.0           # lag reading above this x the instrument prior on a structured line: over-gain
    prior_clip: tuple = (1.6, 1.3)  # with a prior, lag x gain used for up-moves stays within prior/1.6 .. prior x 1.3
    struct_edge: float = 8.0        # residual above this x its noise level ...
    edge_share: float = 0.75        # ... and above this share of trace-retrace: the line is edge-dominated (steep
                                    # steps, flat-ended tips): trace-retrace is not loop lag and the lag law is silent
    prior_margin: float = 0.90      # a line with no readable lag moves to this share of the class's target gain
    desc_step: float = 0.5          # score descent on edge-dominated samples: try this x the gain ...
    desc_gain: float = 0.15         # ... and keep it only if the observable score is this much better (15 %)
    desc_max: int = 3               # at most this many steps down
    offset_tau_ratio: float = -0.07 # rate-independent offset of the lag reading, as a share of the cantilever
                                    # amplitude time Q/(pi f0) (twin: -0.02 px on AC240 and AC160, ~0 on AC55)
    ring_rise: float = 4.0          # residual above this x its minimum at lower gains: ringing
    collapse: float = 0.5           # lag x gain below this x its reference on a residual-dominated line: ringing
    probe_drop: float = 2.5         # probe at a third: residual fell this much -> the higher gain rang
    max_moves: int = 6              # tuning moves before the gain is locked anyway
    # locked
    cusum_k: float = math.log(1.12) # CUSUM allowance on ln(lag x gain / its locked value)
    cusum_h: float = 0.40           # CUSUM alarm level
    res_rise: float = 1.6           # locked: residual up this much with lag x gain up -> overshoot, back off


RISK = {"low": 1.15, "normal": 1.0, "high": 0.9}   # multiplies lag_target_s and lag_floor_s (low risk: slower loop)


class GainTuner:
    """Line-by-line integral-gain tuner built on the lag law.

        t = GainTuner(g0, g_min, g_max, dt_px=...)
        for each line:  g_next = t.update(diagnose(...))

    dt_px (s): time per pixel, 1 / (2 x scan rate x points). tau_amp is accepted for compatibility and
    logged only. prior: knowledge from an earlier image with the same probe (see `knowledge()`): its learned
    floor and interaction slope. The gain always stays inside [g_min, g_max]."""

    def __init__(self, g0: float, g_min: float = 0.0, g_max: float = float("inf"),
                 config: TunerConfig | None = None, dt_px: float | None = None, tau_amp: float | None = None,
                 prior: dict | None = None):
        self.cfg = c = config or TunerConfig()
        g_max = float(g_max) if g_max is not None and math.isfinite(float(g_max)) else 1e6
        g_min = float(g_min) if g_min is not None and math.isfinite(float(g_min)) else 0.0
        self.g_min = max(g_min, g_max * 1e-5, 1e-12)
        self.g_max = max(g_max, self.g_min * 1.0001)
        ok0 = g0 is not None and math.isfinite(float(g0)) and float(g0) > 0
        g0 = float(g0) if ok0 else math.sqrt(self.g_min * self.g_max)
        self._g = float(min(max(g0, self.g_min), self.g_max))
        self.dt_known = bool(dt_px and dt_px > 0)
        self.dt = float(dt_px) if self.dt_known else DT_PX_DEFAULT
        self.tau_amp = tau_amp if tau_amp and tau_amp > 0 else None
        self.floor_s = c.lag_floor_s
        self.kappa_max = c.kappa_max
        prior = prior or {}
        if prior.get("floor_s"):
            self.floor_s = max(self.floor_s, float(prior["floor_s"]))
        if prior.get("kappa") and prior["kappa"] > 0:         # same probe: a tighter bound on the interaction
            self.kappa_max = min(c.kappa_max, 2.0 * float(prior["kappa"]))
        # instrument prior for this lever class (learned on the twin): lag x gain in seconds, and the highest
        # gain verified quiet on every sample tested. Used for the consistency test, the envelope of up-moves
        # and the ceiling; the per-line measurement does the rest.
        self.C_prior_s = float(prior["C_s"]) if prior.get("C_s") else None
        self.k_cap = float(prior["k_max"]) if prior.get("k_max") else None
        off = prior.get("offset_s")
        if off is None:
            off = c.offset_tau_ratio * self.tau_amp if self.tau_amp else 0.0
        self.offset_s = float(off)
        self.ceiling = self.g_max if not self.k_cap else min(self.g_max, max(self.k_cap, self.g_min))
        self.state = "START"
        self.hist: list[dict] = []
        self.log: list[dict] = []
        self.settled_at = None
        self.ringing_lines = 0
        self.warnings = 0
        self._probe = None                  # (gain, residual) of a line under test
        self._moves = 0
        self._G: list[float] = []           # identity: integral gain per gain unit (1/s), clean lines
        self._infl_cap = False              # the invariant guard fired: lock at the first clean gain below it
        self._guard = None                  # the line that fired the guard (checked on the next line)
        self._lnC: list[float] = []         # locked: ln(lag x gain / its locked value), line by line
        self._Cs: list[float] = []          # locked: lag x gain, line by line
        self._C_lock = None
        self._res_lock = None
        self._cs_up = self._cs_dn = 0.0
        self._prior_moved = False           # the one move made on the class prior alone
        self._quiet_K = None                # a gain scanned quietly before that move (fallback if it rings)
        self._floor_moves = 0               # moves down because the lag read below the floor
        self._retargets = 0                 # times a lock was left for a new target
        self._desc = None                   # score descent on an edge-dominated sample (best gain and score so far)
        self._desc_done = False
        self._frozen = False                # locked by score descent: the lag law is silent here, hold unless ringing

    # -- small helpers ---------------------------------------------------------------------------
    @property
    def g(self) -> float:
        return self._g

    @property
    def floor_px(self) -> float:
        return self.floor_s / self.dt

    @property
    def target_px(self) -> float:
        return max(self.cfg.lag_target_s, 1.12 * self.floor_s) / self.dt

    @property
    def offset_px(self) -> float:
        """Rate-independent offset of the lag reading, in pixels of this scan (true lag = reading - offset)."""
        return self.offset_s / self.dt

    @property
    def C_prior_px(self):
        return self.C_prior_s / self.dt if self.C_prior_s else None

    def _reliable(self, d):
        """A lag reading good enough to move the gain on: well above its standard error, and the line is
        not dominated by what the lag cannot explain (noise, edge overshoot)."""
        c = self.cfg
        if not d.lag_t >= c.reliable_t:
            return False
        # a noise-dominated line (residual at its white-noise level) still gives an unbiased lag when the fit
        # is precise; a structured residual above reliable_share does not
        return bool(d.res_share < c.reliable_share or (d.struct < c.struct_ratio and d.lag_t >= 1.5 * c.reliable_t))

    @staticmethod
    def _score(d):
        """Observable stand-in for the two image scores of a line: the mean of ln(trace-retrace difference)
        and ln(amplitude error). Only differences between lines are used."""
        return 0.5 * math.log(max(d.trr, 1e-300)) + 0.5 * math.log(max(d.err, 1e-300))

    def _edge_dominated(self, d, K, Cu=None):
        """True when trace-retrace on this line cannot be loop lag: the gain is in the range where the
        instrument prior says the lag is small, yet the difference is large and structured (steep steps,
        flat-ended tips), or reads as a lag several times what this gain can have."""
        c, Cp = self.cfg, self.C_prior_px
        if not Cp or self._desc_done or K < 0.5 * Cp / self.target_px:
            return False
        if not (math.isfinite(d.struct) and math.isfinite(d.res_share)):
            return False
        edges = d.struct >= c.struct_edge and d.res_share >= c.edge_share
        false_lag = (Cu is not None and Cu > c.prior_hi * Cp and d.struct >= c.struct_ratio
                     and d.res_share >= c.suspect_share)
        # a significant lag of the wrong sign is not loop lag either (overshoot past each edge)
        lead = (math.isfinite(d.lag_px) and d.lag_px < -(abs(self.offset_px) + 0.05) and d.lag_t >= c.reliable_t
                and d.struct >= c.struct_ratio)
        return bool(edges or false_lag or lead)

    def _start_descent(self, d, K, rec, n):
        c = self.cfg
        rec["clean"] = rec["ref_ok"] = False
        self._desc = {"best_K": K, "best_J": self._score(d), "n": 0}
        self.state, self._moves = "DESCEND", self._moves + 1
        return K * c.desc_step, (f"edge-dominated line (residual x{d.struct:.0f} its noise level, {d.res_share:.2f} of "
                                 f"trace-retrace): the lag law is silent here; compare the scores at half the gain")

    def _descend(self, d, K, rec, n):
        """Score descent: keep a lower gain only while the observable score keeps improving by desc_gain."""
        c, ds = self.cfg, self._desc
        J = self._score(d)
        ds["n"] += 1
        gain_ = ds["best_J"] - J
        if gain_ >= c.desc_gain:
            ds["best_K"], ds["best_J"] = K, J
            if ds["n"] < c.desc_max and K * c.desc_step > self.g_min:
                self._moves += 1
                return K * c.desc_step, (f"score {100 * (1 - math.exp(-gain_)):.0f} % better at gain {K:.3g}: "
                                         f"try half again")
            verdict = f"score {100 * (1 - math.exp(-gain_)):.0f} % better at gain {K:.3g}"
        else:
            verdict = (f"score at gain {K:.3g} not better ({100 * (math.exp(-gain_) - 1):+.0f} %)")
        best = ds["best_K"]
        self._desc, self._desc_done, self._frozen = None, True, True
        self._ceil(best * 1.001)
        self._lock(n)
        return best, f"{verdict}: lock at the best-scoring gain {best:.3g}"

    def _bias(self, lag_px):
        """Low-gain bias of lag x gain (twin: ~20 % high when the loop is far too slow). In pixels at the
        reference pixel time, so that it means the same lag in time on any scan."""
        c = self.cfg
        lag_ref = lag_px * self.dt / DT_PX_DEFAULT
        f = (lag_ref - c.bias_lo_px) / max(c.bias_hi_px - c.bias_lo_px, 1e-9)
        return 1.0 + (c.lowgain_bias - 1.0) * float(min(max(f, 0.0), 1.0))

    def _ceil(self, g):
        self.ceiling = max(self.g_min, min(self.ceiling, g))

    def _learn_floor(self, lag_px_ring, why_log):
        c = self.cfg
        new = min(c.floor_gap * lag_px_ring * self.dt, max(self.floor_s, c.floor_cap * c.lag_floor_s))
        if new > self.floor_s:
            self.floor_s = new
            why_log.append(f"floor raised to {new * 1e6:.0f} us")

    def G(self):
        """Integral gain per software gain unit (1/s), from the integrator identity (median of clean lines)."""
        return float(np.median(self._G)) if self._G else None

    def _K_identity(self):
        """Gain that cannot give a lag below the target for any interaction slope up to kappa_max."""
        G = self.G()
        return 1.0 / (G * self.kappa_max * max(self.cfg.lag_target_s, 1.12 * self.floor_s)) if G else None

    def _probe_gain(self, K):
        """Where to test an unverified gain: a third of it, or the identity-safe gain if that is lower (a gain
        that cannot be faster than the target for any kappa <= kappa_max, so the probe line measures the lag)."""
        K_id = self._K_identity()
        return min(K * self.cfg.ring_cut, K_id) if K_id is not None and K_id > K / 30 else K * self.cfg.ring_cut

    def _C_ref(self):
        cs = [h["Cu"] for h in self.hist if h.get("clean") and h.get("Cu")]
        return float(np.median(cs[-5:])) if cs else None

    def _clean_ref(self, below):
        """Reference for the invariant guard: (median projection lag x gain, highest gain) of the last few
        clean lines at gains below `below` whose lag was precise (below a pixel or so, many standard errors);
        None if there are none."""
        hs = [h for h in self.hist if h.get("ref_ok") and h.get("Cg") and h["K"] < below][-5:]
        if not hs:
            return None
        ts = [h["t"] for h in hs if h.get("t")]
        return {"Cg": float(np.median([h["Cg"] for h in hs])), "K": max(h["K"] for h in hs),
                "t": float(np.median(ts)) * math.sqrt(len(ts)) if ts else 6.0}

    def _r2_ref(self, K):
        """Identity R^2 of clean lines at comparable gain (point-sampled pixels lose R^2 as the gain rises)."""
        rs = [h["r2"] for h in self.hist if h.get("clean") and h.get("r2") is not None and K / 2 <= h["K"] <= K * 1.05]
        return float(np.median(rs[-5:])) if rs else None

    def _best_clean(self, below):
        good = [h["K"] for h in self.hist if h.get("clean") and h["K"] < below]
        return max(good) if good else None

    def _lock(self, n):
        if self.state != "LOCKED":
            self.state = "LOCKED"
            self._C_lock = self._res_lock = None
            self._cs_up = self._cs_dn = 0.0

    def _lock_ref(self, Cu, d):
        """A lock verified by a lag measurement: its lag x gain is the reference for the change tests."""
        self._C_lock, self._res_lock, self._lnC, self._Cs = Cu, max(d.res, 1e-300), [0.0], [Cu]

    def knowledge(self) -> dict:
        """What this run learned about the instrument, for the next image with the same probe."""
        ks = [h["kappa"] for h in self.hist if h.get("clean") and h.get("kappa")]
        return {"floor_s": self.floor_s, "G_per_unit": self.G(),
                "kappa": float(np.median(ks)) if ks else None,
                "C_px": self._C_ref(), "dt_px": self.dt,
                "C_s": (self._C_ref() * self.dt) if self._C_ref() else None}

    # -- per-line evidence -----------------------------------------------------------------------
    def _ref_px(self, lag_px):
        """A lag in pixels at this scan, expressed in pixels at the reference pixel time (1 Hz, 256 points)."""
        return lag_px * self.dt / DT_PX_DEFAULT

    def _measure(self, d):
        """(lag for targeting, projection lag, source) in pixels when this line measures the loop lag,
        else (None, None, why). Near the target (lag below a pixel) the projection is capped at
        srs_cap x the scan-reversal lag: on featureless or finely rough lines the projection reads high
        (aliased roughness), the low-band cross-phase does not. Beyond a pixel the cross-phase wraps and
        the projection is used alone."""
        c = self.cfg
        if d.untracked and not d.heavy_lag:
            return None, None, "untracked"
        raw = d.lag_px
        if not math.isfinite(raw):
            return None, None, "no lag"
        if raw > c.max_lag_px:
            return None, None, "lag beyond range"
        if not (d.lag_t >= c.lag_t_min):
            return None, None, "lag not significant"
        if d.res_share >= c.ring_share and d.r_ring >= c.ring_rring:
            return None, None, "ringing signature"
        lag = raw - self.offset_px                         # true loop lag (the reading carries a small offset)
        if not lag > 0:
            return None, None, "no lag"
        s = d.srs_lag_px - self.offset_px if math.isfinite(d.srs_lag_px) else float("nan")
        if (self._ref_px(lag) < 1.0 and math.isfinite(s) and s > 0 and d.srs_coh >= 0.8
                and lag > c.srs_cap * s):
            return c.srs_cap * s, lag, "projection capped by scan-reversal"
        return lag, lag, "projection"

    def _ringing(self, d, K, C):
        """Ringing is confirmed only against a reference: a lower gain with a much smaller residual, the lag
        law of verified lines, the identity at comparable gain, or the identity bound on kappa. A single
        line's signature (residual-dominated, incoherent, high-frequency) is not enough: white noise on a
        featureless line has it too. Such a line goes to the probe instead (see _on_unmeasured)."""
        c = self.cfg
        lower = [h for h in self.hist if h["ok"] and not h["ring"] and h.get("res") and h["K"] < K / 1.05]
        blow = sig = False
        if lower:
            rmin = min(h["res"] for h in lower)
            blow = rmin > 0 and d.res / rmin >= c.ring_rise and d.res_share >= 0.7
        # one line is enough when its residual also stands out against earlier quiet lines (same gain or lower)
        seen = [h["res"] for h in self.hist if h["ok"] and not h["ring"] and h.get("res") and h["K"] <= K * 1.05]
        if seen:
            sig = (d.res_share >= c.ring_share and d.r_ring >= c.ring_rring
                   and d.res >= 2.0 * float(np.median(seen[-8:])))
        # a violent line needs no reference: the amplitude swings by several per cent of the setpoint and
        # nothing in trace-retrace looks like lag
        violent = bool(d.e_amp >= c.violent_eamp and d.res_share >= c.ring_share and d.amp_hf >= 0.6
                       and not d.untracked and not d.heavy_lag)
        Cref = self._C_ref()
        ref_gain = max((h["K"] for h in self.hist if h.get("clean")), default=None)
        grown = bool(seen) and d.res >= 1.5 * float(np.median(seen[-8:]))
        collapse = (Cref is not None and ref_gain is not None and K > ref_gain / 1.05 and d.res_share >= 0.6
                    and (C is None or C < c.collapse * Cref) and grown)
        r2ref = self._r2_ref(K)
        idc = (r2ref is not None and math.isfinite(d.id_r2) and d.id_r2 < 0.5 * r2ref and d.res_share >= 0.85)
        # physics: lag x gain far below what any interaction slope <= kappa_max allows
        G = self.G()
        implausible = (G is not None and C is not None and d.res_share >= 0.8
                       and C < 0.5 / (G * self.kappa_max * self.dt))
        return bool(violent or sig or blow or collapse or idc or implausible), \
            ",".join(k for k, v in (("violent", violent), ("signature", sig), ("residual blow-up", blow),
                                    ("lag-law collapse", collapse), ("identity collapse", idc),
                                    ("implausible lag", implausible)) if v)

    # -- main ------------------------------------------------------------------------------------
    def update(self, d: LineDiag) -> float:
        """Feed the diagnostics of the line just scanned at gain self.g; returns the next gain."""
        c = self.cfg
        n = len(self.hist)
        K = self.g
        rec = {"K": K, "ok": bool(d.ok), "ring": False, "clean": False, "C": None, "Cu": None, "lag": None,
               "res": None}
        notes: list[str] = []
        K_next, why = K, ""
        if not d.ok:
            why = "no usable data: hold"
            self._guard = None
        else:
            lag, lag_p, src = self._measure(d)
            C = lag * K if lag is not None else None
            rec.update(lag=lag, C=C, res=d.res, res_share=d.res_share, src=src,
                       r2=(float(d.id_r2) if math.isfinite(d.id_r2) else None))
            # identity: what the gain number means here (1/s per unit), and kappa = dA/dz
            if (math.isfinite(d.id_kdt) and d.id_kdt > 0 and math.isfinite(d.id_r2) and d.id_r2 >= c.id_r2_min
                    and d.amp_in_m and K > 0):
                Gline = d.id_kdt / (self.dt * K)
                rec["G"] = Gline
            ring, ring_why = self._ringing(d, K, C)
            regime = d.phase_flip >= c.regime_flip and d.amp_hf < 0.5
            # a probe at a third of the gain was scanned: did the residual fall?
            probe = None
            if self._probe is not None:
                K0, res0, i0, kind = self._probe
                self._probe = None
                if res0 > 0 and d.res > 0 and res0 / d.res >= c.probe_drop:
                    probe = "ring"
                    self._ceil(K0 / 1.15)
                    self.hist[i0]["ring"] = True
                    self.hist[i0]["clean"] = False
                    self.ringing_lines += 1
                    if C is not None:
                        self._learn_floor((C / self._bias(lag)) / K0, notes)
                    notes.append(f"probe: residual fell x{res0 / d.res:.1f}, gain {K0:.3g} was ringing")
                else:
                    probe = "quiet"
                    notes.append("probe: no residual drop, the higher gain was not ringing")
            if ring and regime:
                ring = False
                notes.append("phase regime flips")
            rec["ring"] = bool(ring)
            if ring or regime or C is None:
                self._guard = None
            if ring:
                K_next, why = self._on_ring(d, K, C, n, ring_why, notes)
            elif regime:
                why = "phase regime flips (attractive/repulsive): a setpoint issue, not gain: hold"
            elif self._desc is not None:
                K_next, why = self._descend(d, K, rec, n)
            elif self._frozen:
                why = "locked (the lag law is silent on this sample; held unless ringing shows)"
            elif (self.state != "LOCKED" and self._probe is None and probe is None
                  and self._edge_dominated(d, K, (C / self._bias(lag)) if C is not None else None)):
                K_next, why = self._start_descent(d, K, rec, n)
            elif C is not None:
                K_next, why = self._on_measured(d, K, C, lag, lag_p, rec, n, notes, probe)
                if "G" in rec and rec.get("clean"):                 # the identity, from verified lines only
                    self._G.append(rec["G"])
                if "G" in rec and self.G():
                    rec["kappa"] = 1.0 / (self.G() * (C / self._bias(lag)) * self.dt)
            else:
                K_next, why = self._on_unmeasured(d, K, rec, n, probe, src, notes)
        # limits: the caller's range and the learned ceiling
        K_next = float(min(max(K_next, self.g_min), self.g_max, max(self.ceiling, self.g_min)))
        moved = abs(math.log(K_next / K)) > 1e-9
        if self.state == "LOCKED":
            if moved:
                self.settled_at = n + 1          # the first line at the lock gain
            elif self.settled_at is None:
                self.settled_at = n
        else:
            self.settled_at = None
        rec.update(state=self.state, K_next=K_next, why=why)
        self.hist.append(rec)
        entry = {"line": n, "gain": K, "next_gain": K_next, "state": self.state,
                 "reason": why + (f" [{'; '.join(notes)}]" if notes else "")}
        if d.ok:
            entry.update({k: getattr(d, k) for k in ("e_amp", "e_tr", "r_ring", "p_para", "lag_px", "lag_t",
                                                     "srs_lag_px", "res_share", "amp_hf", "id_r2", "phase_flip",
                                                     "struct", "trr", "res")})
            entry.update({"lag_us": (rec["lag"] * self.dt * 1e6) if rec.get("lag") else None,
                          "lagxgain_px": rec.get("C"), "margin": (rec["lag"] / self.floor_px) if rec.get("lag") else None,
                          "Ki_per_unit": rec.get("G"), "kappa": rec.get("kappa"),
                          "floor_us": self.floor_s * 1e6, "ceiling": self.ceiling})
        self.log.append(entry)
        self._g = K_next
        return self.g

    # -- branches --------------------------------------------------------------------------------
    def _on_ring(self, d, K, C, n, ring_why, notes):
        c = self.cfg
        self._desc, self._frozen = None, False
        self.ringing_lines += 1
        self._ceil(K / 1.15)
        Cref = self._C_ref()
        if Cref:
            self._learn_floor(Cref / K, notes)
        best = self._best_clean(below=K / 1.05)
        if best is None and self._quiet_K is not None and self._quiet_K < K / 1.05:
            best = self._quiet_K                        # scanned quietly before the move on the prior
        if best is not None and best >= K / 2.5:
            self._moves += 1
            self._lock(n)
            return best, f"ringing ({ring_why}): back to the best verified gain {best:.3g} and lock"
        self.state = "RECOVER"
        self._moves += 1
        return K * c.ring_cut, f"ringing ({ring_why}), no verified gain near it: cut to a third"

    def _on_measured(self, d, K, C, lag, lag_p, rec, n, notes, probe=None):
        c = self.cfg
        Cu = C / self._bias(lag)                         # for targeting
        Cg = lag_p * K / self._bias(lag_p)               # for the invariant guard: the raw projection
        rec["Cu"], rec["Cg"] = Cu, Cg
        lag_us = lag * self.dt * 1e6
        rec["clean"] = bool(lag >= 0.97 * self.floor_px and d.res_share < 0.85)
        rec["ref_ok"] = bool(rec["clean"] and self._ref_px(lag_p) <= c.ref_lag_px and d.lag_t >= c.ref_t)
        # the last move was a guard step-back: does lag x gain depend on the gain between the two lines?
        gd, self._guard = self._guard, None
        if gd is not None and K < gd["K"] / 1.05:
            alpha = math.log(gd["Cg"] / Cg) / math.log(gd["K"] / K)
            if alpha < c.alpha_real:                     # the lag law holds there: the reference was off
                self.ceiling, self._infl_cap = gd["ceiling"], gd["cap"]
                for h in self.hist:
                    if h.get("ref_ok") and h["K"] <= gd["ref_K"]:
                        h["ref_ok"] = False
                notes.append(f"lag x gain ~ gain^{alpha:.2f} between {K:.3g} and {gd['K']:.3g}: the lag law holds, "
                             f"guard alarm withdrawn")
            else:
                notes.append(f"lag x gain ~ gain^{alpha:.2f} between {K:.3g} and {gd['K']:.3g}: overshoot confirmed")
        # invariant guard: lag x gain may not grow with gain (overshoot at sharp edges reads as lag)
        ref = self._clean_ref(below=K / 1.05)
        rec["t"] = float(d.lag_t) if math.isfinite(d.lag_t) else None
        # a rise counts only beyond the uncertainty of the two readings (each about 1 / t in relative terms)
        slack = math.exp(2.0 * math.hypot(1.0 / max(d.lag_t, 1.0), 1.0 / max(ref["t"], 1.0))) if ref else 1.0
        if ref is not None and Cg > c.inflate_tol * slack * ref["Cg"]:
            ratio = Cg / ref["Cg"]
            self.warnings += 1
            self._guard = {"K": K, "Cg": Cg, "ceiling": self.ceiling, "cap": self._infl_cap, "ref_K": ref["K"]}
            self._infl_cap = True
            self._ceil(K / 1.1)
            rec["clean"] = rec["ref_ok"] = False
            to = max(ref["K"], K / c.backoff)
            self.state, self._moves = "VERIFY", self._moves + 1
            return to, (f"lag x gain rose x{ratio:.2f} above its value at gain {ref['K']:.3g}: overshoot read as "
                        f"lag, step back")
        # a weak line: its lag cannot be read well enough to act on (noise-limited, or edge-dominated near the
        # target). A line far from the target with a structured residual is a slow loop, not a weak reading.
        weak = (not self._reliable(d)) and (d.struct < c.struct_ratio or lag <= 2.5 * self.target_px)
        Cp = self.C_prior_px
        C_use = Cu                                       # lag x gain used for targeting
        if Cp:
            # the instrument prior bounds the dangerous direction tightly (up-moves: at most prior_clip[1] x the
            # class's lag x gain) and the safe direction loosely (a reliable reading below the prior is believed:
            # a faster loop than the class's must come down)
            lo = Cp / (c.prior_clip[0] if weak else 3.0)
            C_use = min(max(Cu, lo), Cp * c.prior_clip[1])
        K_goal = min(C_use / self.target_px, self.ceiling)
        if self.state == "LOCKED":
            return self._locked(d, K, Cu, lag, K_goal, n, weak)
        # is this line over-gained rather than lagging? (nothing is verified below it yet)
        G = self.G() or rec.get("G")
        kap = 1.0 / (G * Cu * self.dt) if G else None
        beyond = Cu / self.target_px > self.g_max * c.lock_band and K >= 0.5 * self.g_max
        if Cp:
            # with a prior, a line that is not edge-dominated (handled before) is suspect only by the identity
            suspect, kind = (kap is not None and kap < c.kappa_min), "ring"
        else:
            suspect, kind = d.res_share >= c.suspect_share or (kap is not None and kap < c.kappa_min) or beyond, "ring"
        if suspect and probe is None and self._probe is None and not any(h.get("clean") and h["K"] < K / 1.05 for h in self.hist):
            rec["clean"] = rec["ref_ok"] = False
            self._probe = (K, max(d.res, 1e-300), n, kind)
            self.state, self._moves = "PROBE", self._moves + 1
            why_k = f", kappa {kap:.3g}" if kap is not None else ""
            return self._probe_gain(K), (f"lag-like line on weak evidence (residual share {d.res_share:.2f}{why_k}), "
                                    f"nothing verified below: probe at a third of the gain first")
        if self._infl_cap and rec["clean"] and K_goal > K:
            self._lock(n)                                        # highest clean gain below the overshoot
            self._lock_ref(Cu, d)
            return K, f"clean below the overshoot cap (lag {lag_us:.0f} us, lag x gain {C:.3g} px): lock"
        if weak and Cp and self.state == "START" and not self._prior_moved:
            # nothing to measure the lag on (noise-limited lines), no sign of ringing. The class prior says where
            # the target is; go there with a margin, once, and keep this gain as the quiet fallback
            K_safe = min(c.prior_margin * Cp / self.target_px, self.ceiling)
            self._quiet_K = K
            if K_safe > K * c.lock_band:
                self._prior_moved = True
                self.state, self._moves = "VERIFY", self._moves + 1
                return K_safe, (f"lag not readable on this line (t {d.lag_t:.1f}, residual share {d.res_share:.2f}), "
                                f"no ringing: up to {c.prior_margin:.0%} of the lever class's target gain")
        if weak and (Cp or K_goal > K):
            # nothing says ringing or over-gain, and a move would rest on noise: the loop is near enough
            self._lock(n)
            return K, (f"lag reading not reliable (t {d.lag_t:.1f}, residual share {d.res_share:.2f}), no sign of "
                       f"over-gain: hold")
        if lag < self.floor_px:                                   # faster than the floor: come down
            if self._floor_moves >= 2:
                # two moves down and the reading still sits below the floor: it does not follow the lag law
                # here (sub-pixel lag on vertical steps reads as nothing); no ringing either: stay
                self._lock(n)
                self._frozen = True                 # the lag law is silent here: no lag-based re-targets either
                return K, (f"lag reading {lag_us:.0f} us stays below the floor after two moves down and does not "
                           f"scale with the gain: not a lag measurement, no ringing: hold")
            self._floor_moves += 1
            self.state, self._moves = "VERIFY", self._moves + 1
            return min(K_goal, K / 1.05), (f"lag {lag_us:.0f} us is below the {self.floor_s * 1e6:.0f} us floor: "
                                           f"down to the target")
        if abs(math.log(K_goal / K)) < math.log(c.lock_band) or self._moves >= c.max_moves:
            self._lock(n)
            self._lock_ref(Cu, d)
            if Cu / self.target_px > K_goal * c.lock_band:
                return K, (f"at the gain limit (the target {Cu / self.target_px:.3g} is beyond it): lag {lag_us:.0f} us: "
                           f"lock")
            return K, (f"on target: lag {lag_us:.0f} us, {lag / self.floor_px:.2f}x the floor "
                       f"(lag x gain {C:.3g} px): lock")
        to = min(K_goal, K * c.jump_cap) if K_goal > K else K_goal
        self.state, self._moves = "VERIFY", self._moves + 1
        b = self._bias(lag)
        return to, (f"lag-law jump x{to / K:.2f}: lag {lag_us:.0f} us now, {Cu / to * self.dt * 1e6:.0f} us predicted"
                    + (f" (low-gain bias /{b:.2f})" if b > 1.001 else ""))

    def _locked(self, d, K, Cu, lag, K_goal, n, weak=False):
        c = self.cfg
        if weak:
            return K, "locked"
        if self._retargets >= 2:
            # two re-targets out of a lock already: the readings disagree with each other, stop moving
            self._frozen = True
            return K, "locked (two re-targets already: held)"
        if self._C_lock is None:
            if abs(math.log(K_goal / K)) > math.log(1.25) and not self._infl_cap:
                # a lock taken without a lag measurement (featureless lines), and now the terrain shows one
                self.state, self._moves = "VERIFY", 0
                self._retargets += 1
                return K_goal if K_goal < K else min(K_goal, K * self.cfg.jump_cap), \
                    "locked without a lag measurement; the terrain now gives one: re-target"
            self._lock_ref(Cu, d)
            return K, "locked"
        x = math.log(Cu / self._C_lock)
        self._lnC.append(x)
        self._Cs.append(Cu)
        K_goal = min(float(np.median(self._Cs[-3:])) / self.target_px, self.ceiling)   # re-targets: 3-line median
        xs = np.asarray(self._lnC[-12:])
        # thresholds in units of this sample's own line-to-line scatter of ln(lag x gain) (robust)
        sig = max(1.4826 * float(np.median(np.abs(xs - np.median(xs)))), 0.05) if xs.size >= 5 else 0.15
        k, h = max(c.cusum_k, 0.5 * sig), max(c.cusum_h, 4.0 * sig)
        self._cs_up = max(0.0, self._cs_up + x - k)
        self._cs_dn = max(0.0, self._cs_dn - x - k)
        if lag < 0.7 * self.floor_px or self._cs_dn > h:
            self._C_lock = None
            self._cs_up = self._cs_dn = 0.0
            self.state, self._moves = "VERIFY", 0
            if K_goal < K / 1.05:
                self._retargets += 1
                return K_goal, "locked: the loop got faster (lag x gain down): re-target down"
            self._lock(n)
            return K, "locked: lag x gain down but the gain is already at the target"
        if self._cs_up > h:
            self._C_lock = None
            self._cs_up = self._cs_dn = 0.0
            self.state, self._moves = "VERIFY", 0
            self._retargets += 1
            if d.res > c.res_rise * self._res_lock:
                self._ceil(K / 1.1)
                return K / c.backoff, "locked: lag x gain and residual up together (overshoot): back off"
            up = min(K_goal, K * 1.3)
            if up > K * 1.05:
                return up, "locked: lag x gain up (slower terrain): re-target up, re-checked by the invariant guard"
            self._lock(n)
            return K, "locked"
        return K, "locked"

    def _on_unmeasured(self, d, K, rec, n, probe, src, notes):
        c = self.cfg
        K_id = self._K_identity()
        too_slow = d.untracked or src in ("untracked", "lag beyond range") or (
            math.isfinite(d.lag_px) and d.lag_px > c.max_lag_px)
        if probe == "quiet" and not too_slow:                     # the start was quiet and is featureless: go back
            K0 = next((h["K"] for h in reversed(self.hist) if h["ok"]), K)
            self._lock(n)
            return max(K0, K), "featureless at two gains, no ringing: back to the start gain and lock"
        if too_slow and K * 1.05 >= min(self.ceiling, self.g_max) and probe is None and self._probe is None:
            self._probe = (K, max(d.res, 1e-300), n, "ring")      # cannot go up: an aliased ringing line?
            self.state, self._moves = "PROBE", self._moves + 1
            return self._probe_gain(K), "looks too slow at the top of the gain range: probe at a third (ringing?)"
        if too_slow:
            if "G" in rec:
                self._G.append(rec["G"])                          # a slow loop: the identity is at its best
                K_id = self._K_identity()
            self.state, self._moves = "VERIFY", self._moves + 1
            if K_id is not None and K < K_id / 1.5:
                to = min(K_id, self.ceiling)
                return to, (f"loop too slow to measure: identity jump x{to / K:.3g} (Ki {self.G() * K:.3g} /s now, "
                            f"{self.G():.3g} /s per unit; kappa <= {self.kappa_max:.2g})")
            return K * c.blind_step, f"loop too slow to measure ({src}): x{c.blind_step:g}"
        # residual-dominated or featureless line: nothing to measure the lag on
        if K_id is not None and K < K_id / 1.5 and self.state != "LOCKED":
            self.state, self._moves = "VERIFY", self._moves + 1
            to = min(K_id, self.ceiling)
            return to, (f"featureless line: up to the identity-safe gain {to:.3g} (lag >= "
                        f"{self.target_px * self.dt * 1e6:.0f} us for any kappa <= {self.kappa_max:.2g})")
        if K_id is not None and K <= K_id * 1.05:
            if self.state != "LOCKED":
                self._lock(n)
            return K, (f"featureless line; identity bound: lag >= {self.target_px * self.dt * 1e6:.0f} us at this "
                       f"gain for any kappa <= {self.kappa_max:.2g}: hold")
        if self.state == "LOCKED":
            return K, "locked (featureless line)"
        ring_like = d.res_share >= c.ring_share and d.r_ring >= c.ring_rring
        if self.C_prior_px and probe is None and not ring_like and self.state == "START" and not self._prior_moved:
            K_safe = min(c.prior_margin * self.C_prior_px / self.target_px, self.ceiling)
            self._quiet_K = K
            if K_safe > K * c.lock_band:
                self._prior_moved = True
                self.state, self._moves = "VERIFY", self._moves + 1
                return K_safe, (f"no measurable lag on this line, no ringing: up to {c.prior_margin:.0%} of the lever "
                                f"class's target gain")
        if self.C_prior_px and probe is None and not ring_like and self.state != "RECOVER":
            # the gain is inside the range verified on this instrument and the line is quiet
            self._lock(n)
            return K, "no measurable lag at a gain inside the instrument's verified range, no sign of ringing: hold"
        if probe is None and (self.state in ("START", "RECOVER") or not any(h.get("clean") for h in self.hist)):
            self._probe = (K, max(d.res, 1e-300), n, "ring")
            self.state, self._moves = "PROBE", self._moves + 1
            return self._probe_gain(K), "unmeasurable line: probe at a third of the gain (hidden ringing?)"
        self._lock(n)
        return K, "featureless line: hold"
