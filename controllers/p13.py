"""S.A.R.K | v6.1 inference and reflexes. Loaded by main.py."""
from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass, field, replace

import numpy as np

@dataclass
class Settings:
    """The knobs the controller turns."""
    A0: float = 20e-9          # free amplitude (m)
    setpoint: float = 0.8      # A_sp / A0
    Ki: float = 300.0          # integral gain (1/s), our units
    Kp: float = 0.2            # proportional gain, our units
    line_rate: float = 1.0     # lines per second (one trace + one retrace)
    drive_drop: float = 0.05   # drive where the free amplitude is 5 % below the peak,
                               # low-frequency side (Asylum "target percent" -5 %, our reading)
    boost: float = 0.0         # detachment reflex (dynamic gain, Kodera, Sakashita & Ando 2006
                               # RSI 77:083704): when the detected amplitude rises above
                               # A_up = A_sp + boost_u (A0 - A_sp), the excess x boost is added
                               # to the error the PI loop sees. 0 = off (v2 behaviour).
    boost_u: float = 0.3       # threshold as a fraction of the gap A0 - A_sp


def ringing_metric(err_nm) -> float:
    """Pixel-to-pixel scatter of the amplitude error on one line (nm): a robust
    (median-based) std of successive differences, / sqrt(2). Edges and steps
    touch few pixels, so the median ignores them; a ringing or oscillating loop
    raises it along the whole line."""
    d = np.diff(np.asarray(err_nm, float))
    if d.size < 3:
        return float("nan")
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / math.sqrt(2))

import os

import math

import numpy as np

FORCE_MODEL = {
    "form": "per pixel: ln F = b0 + b1 ln(k*A0/Q in nN) + b2*Ar + b3*(Ar-Ar^3) + b4*cos(phase)",
    "coef": [-0.3333421282763032, 1.8419301425862464, 0.25741856088416576, 7.511901221894559, 4.284116382934198],
    "margin": 1.98377183553716,
    # TWIN FIT (2026-12-16, twin_force_calib.jsonl: 80 images, AC240 36 / AC160 36 / AC55 8, TipCheck,
    # stiff/soft, sinusoidal, 4 free amplitudes x 3 setpoints, 7 scored lines x 63 px each, MaxForce read
    # for FITTING only). Per probe: ln-offset = median ln(MaxForce / estimate) over lines > 1 nN; margin =
    # smallest factor that misses <= 5 % of the lines over 10 nN. Held out by SAMPLE (fit on two, test on
    # the third), with the reflex trigger at 7.4 nN: AC240 caught 22/22 over-limit lines, 9 % false alarms;
    # AC160 75/82, 46 %; AC55 28/30, 31 %. Replaces the provisional +1.15 / +2.86 / +2.86 (too high:
    # AC160 false alarms 84 %). Used only with twin_offsets=True (twin runs); the simulator keeps "margin".
    "probe_offset": {"AC240": 0.9161, "AC160": 1.6834, "AC55": 2.7910},
    "probe_margin": {"AC240": 1.6653, "AC160": 1.5296, "AC55": 1.5683},
    "fitted_on": "simulator v5, 60 random worlds (30 AC240, 30 AC160), 900 lines x 127 px, per pixel, 2026-12-16; held out by world",
}


def probe_class(k: float | None, name: str | None = None) -> str:
    """AC240 / AC160 / AC55 class from the twin's probe name, else from the spring constant."""
    if name:
        n = str(name).upper()
        for c in ("AC240", "AC160", "AC55"):
            if c in n:
                return c
    if k is None or not np.isfinite(k):
        return "AC240"
    return "AC240" if k < 10.0 else ("AC160" if k < 50.0 else "AC55")


def estimate_force_px(phase_deg, A0_m: float, setpoint: float, k: float, Q: float,
                      probe: str | None = None, model: dict | None = None, margin: bool = True,
                      twin_offsets: bool = True) -> np.ndarray:
    """Per-pixel peak-force estimate (nN) from the phase, the free amplitude, the setpoint ratio
    and the lever (k, Q). margin=True returns the conservative value the reflexes use."""
    M = model or FORCE_MODEL
    b = M["coef"]
    ph = np.asarray(phase_deg, float)
    ar = float(np.clip(setpoint, 0.05, 1.0))
    scale_nN = max(float(k) * float(A0_m) / max(float(Q), 1e-9) * 1e9, 1e-6)
    # twin_offsets=False in the simulator: the model was fitted there; the offsets correct sim -> twin
    off = float(M.get("probe_offset", {}).get(probe_class(k, probe), 0.0)) if twin_offsets else 0.0
    lnF = (b[0] + off + b[1] * math.log(scale_nN) + b[2] * ar + b[3] * (ar - ar ** 3)
           + b[4] * np.cos(np.radians(np.where(np.isfinite(ph), ph, 90.0))))
    F = np.exp(lnF)
    if not margin:
        return F
    m = float(M.get("probe_margin", {}).get(probe_class(k, probe), M["margin"])) if twin_offsets else float(M["margin"])
    return F * m

import os

import os as _os
_CODE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import math
import sys
from dataclasses import replace

import numpy as np


SERVER_S_PER_LINE = 4.0   # 3.1 card: "a 1 Hz, 256 point linescan takes about 4 seconds"


# ----------------------------------------------------------------------------
# Metrics from observables only
# ----------------------------------------------------------------------------
def observable_metrics(out: dict, s: Settings) -> dict:
    err = np.asarray(out["amp_error_nm"], float)
    ph = np.asarray(out["phase_deg"], float)
    zt, zr = np.asarray(out["height_trace_nm"], float), np.asarray(out["height_retrace_nm"], float)
    fmax = np.asarray(out["fmax_nN"], float)
    rep = ph < 90.0
    gap_nm = s.A0 * 1e9 * (1.0 - s.setpoint)
    return {
        "amp_error_rms_nm": float(np.sqrt(np.mean(err ** 2))),
        "trace_retrace_rms_nm": float(np.std(zt - zr)),
        "max_force_nN": float(fmax.max()),
        "median_force_nN": float(np.median(fmax)),
        "p95_force_nN": float(np.percentile(fmax, 95)),
        "frac_repulsive": float(rep.mean()),
        "regime_flips": int(np.count_nonzero(np.diff(rep.astype(np.int8)))),
        "ringing_nm": ringing_metric(err),
        "detached_px": int(np.count_nonzero(err > 0.5 * gap_nm)),
    }


class OursUnits:
    """Wrap a backend so callers pass Ki in our units (1/s). factor = our Ki per
    native unit, measured by probe.measure_gain_units()."""

    def __init__(self, backend, factor: float):
        self.be, self.factor = backend, factor

    def __getattr__(self, k):
        return getattr(self.be, k)

    def _n(self, s: Settings) -> Settings:
        return replace(s, Ki=s.Ki / self.factor)

    def engage(self, s):
        return self.be.engage(self._n(s))

    def scan_line(self, s):
        out = self.be.scan_line(self._n(s))
        out["obs"] = observable_metrics(out, s)
        return out

    def approach_curve(self, s, **kw):
        return self.be.approach_curve(self._n(s), **kw)


def _pick(d: dict, *names, default=None):
    """First key found in d (also one level down), for return shapes we have not seen."""
    for n in names:
        if isinstance(d, dict) and n in d:
            return d[n]
    for v in (d.values() if isinstance(d, dict) else []):
        if isinstance(v, dict):
            for n in names:
                if n in v:
                    return v[n]
    return default


def _curve(tw, **force) -> dict:
    """An AC force curve as numpy columns (Time, Segment, ZSensor, Deflection, Force,
    Amplitude [m], Phase [deg]), from the real client (a Run) or a plain dict."""
    r = tw.force_curve(**force)
    if hasattr(r, "wait"):
        state = r.wait()
        if state["status"] not in {"done","finished","completed","success","complete","succeeded"}:
            raise RuntimeError("Calibration curve failed")
        r = r.force_curve()
    return {k: np.asarray(v, float) for k, v in r.items()}

class TwinBackend:
    """The twin behind the Backend interface, through the organisers' afm_client.py as
    downloaded from the twin on 2026-12-15 (nested settings {'scan','params','force','tune'};
    image(hold=True, **scan); run.lines(channels); run.next(scan=...); force_curve() -> Run).
    Units: amplitudes come back in METRES; setpoint_ac and drive_amp are in volts.

    One "line" here = one line of a held image. A frame of frame_lines lines is started on
    engage() (or when the previous frame ends); settings for the next line go through
    run.next(scan=...). Our Settings map to the twin as:
        A0 (m)       -> drive_amp (V) = A0 / invols * drive_per_V
        setpoint     -> setpoint_ac (V) = setpoint x A0 / invols
        Ki (native)  -> gain (0..100);   line_rate -> scan_rate;   Kp: not exposed, ignored
    invols = m of amplitude per V of the amplitude signal (free amplitude of an AC force
    curve / tune target); drive_per_V = drive_amp / tune target after tune(auto=True).
    Works the same on fake_afm_client.Twin (v2), which is how it is tested offline.
    """

    name = "twin"
    KEYS = {"drive": "drive_amp", "size": "scan_size", "rate": "scan_rate",
            "sp": "setpoint_ac", "gain": "gain", "points": "points", "lines": "lines"}
    # 2026-12-16 (organisers, J. Bemis): Truth, MaxForce, MinForce and NormMean are NOT available as
    # controller inputs when judged. Judged runs read only these; fmax_nN is then the per-pixel ESTIMATE
    # (force_est.py). model_channels=True (our own tests, --model-channels) also reads MaxForce/MinForce.
    CHANNELS_JUDGED = ["Height", "Amplitude", "Phase"]
    CHANNELS_MODEL = ["Height", "Amplitude", "Phase", "MaxForce", "MinForce"]

    @property
    def CHANNELS(self):
        return self.CHANNELS_MODEL if self.model_channels else self.CHANNELS_JUDGED

    def __init__(self, twin=None, points: int = 256, frame_lines: int = 64,
                 scan_size: float | None = None, invols: float | None = None, profile: str | None = None,
                 model_channels: bool = False):
        self.model_channels = bool(model_channels)
        self.lever_k = self.lever_Q = self.probe_name = None   # filled by tune(); used by the force estimate
        self.tw = twin
        if twin is None or model_channels: raise ValueError("Expected a judged twin client")
        self.points, self.frame_lines, self.scan_size = points, frame_lines, scan_size
        self.invols = invols
        self.drive_per_V = None
        self.repeat_row = None            # no slow-scan disable in the API
        self.run, self._it, self._last = None, None, None
        self.lines_used = 0
        self.calls = 0
        if profile:
            self.tw.set(params={"profile": profile})

    def _group(self, g):
        st = self.tw.settings()
        return st.get(g, {}) if isinstance(st, dict) else {}

    # -- information -------------------------------------------------------------
    def info(self) -> dict:
        sc, pa = self._group("scan"), self._group("params")
        d = {"n_px": int(sc.get("points", self.points)),
             "scan_size_m": float(sc.get("scan_size", self.scan_size or 1e-6)), "raw": self.tw.settings()}
        if "k" in pa:                     # the stated (calibrated) spring constant, as on a real AFM
            d["k_N_per_m"] = float(pa["k"])
        return d

    def describe(self) -> dict:
        """Everything the twin says about its settings (print it)."""
        return {"settings": self.tw.settings(), "schema": self.tw.schema()}

    # -- tune ----------------------------------------------------------------------
    t_percent = 0.0     # 2026-12-15 twin fit: drive at resonance so phase > 90 deg reads attractive
                        # as the twin scores it (twin default -5 gives free phase 71.6 deg); None = keep

    def tune(self) -> dict:
        self.calls += 1
        if self.t_percent is not None:
            self.tw.set(tune={"t_percent": float(self.t_percent)})
        r = self.tw.tune(auto=True) or {}
        st = r.get("settings") or self.tw.settings()
        free_V = float(_pick(st.get("tune", {}), "t_target", default=1.0))
        drive = float(_pick(st.get("scan", {}), "drive_amp", default=np.nan))
        self.drive_per_V = drive / free_V if free_V and np.isfinite(drive) else None
        out = {"f0_Hz": float(_pick(r, "f0", default=np.nan)), "Q": float(_pick(r, "q", "Q", default=np.nan))}
        pa = st.get("params", {}) if isinstance(st, dict) else {}
        self.probe_name = pa.get("probe")
        self.lever_k = float(pa["k"]) if "k" in pa else None          # stated spring constant
        q_tune = out["Q"] if np.isfinite(out["Q"]) else None
        self.lever_Q = q_tune or (float(pa["Q"]) if "Q" in pa else None)
        if self.invols is None:
            self.calibrate_invols()
        for a_, b_ in (("f_Hz", "frequency"), ("amp_m", "amplitude"), ("phase_deg", "phase")):
            if b_ in r:
                out[a_] = np.asarray(r[b_], float) * ((self.invols or 1.0) if a_ == "amp_m" else 1.0)
        return out

    def calibrate_invols(self, force_dist: float = 100e-9) -> float:
        """m of amplitude per V of the amplitude signal: the free amplitude at the start of an
        AC force curve (in m) over the tune target (V). Call after tune(auto=True)."""
        self.calls += 1
        c = _curve(self.tw, force_dist=force_dist)
        A = c["Amplitude"]
        seg = c.get("Segment", np.zeros_like(A))
        A_free = float(np.median(A[seg == 0][: max(5, len(A) // 20)]))
        free_V = float(self._group("tune").get("t_target", 1.0))
        if not np.isfinite(A_free) or A_free<=0 or not np.isfinite(free_V) or free_V<=0:
            raise RuntimeError("Invalid amplitude calibration")
        self.invols = A_free / free_V
        return self.invols

    # -- settings -------------------------------------------------------------------
    def _scan(self, s: Settings) -> dict:
        if self.invols is None or self.drive_per_V is None:
            raise RuntimeError("run tune() first")
        A0_V = s.A0 / self.invols
        return {self.KEYS["drive"]: float(np.clip(A0_V * self.drive_per_V, 0.001, 2.0)),
                self.KEYS["sp"]: float(np.clip(s.setpoint * A0_V, 0.01, 5.0)),
                self.KEYS["gain"]: float(np.clip(s.Ki, 0.0, 100.0)),
                self.KEYS["rate"]: float(np.clip(s.line_rate, 0.1, 10.0))}

    # -- engage / withdraw ------------------------------------------------------------
    def engage(self, s: Settings) -> dict:
        self.withdraw()
        self.calls += 1
        sc = self._scan(s)
        sc[self.KEYS["points"]], sc[self.KEYS["lines"]] = self.points, self.frame_lines
        if self.scan_size is not None:
            sc[self.KEYS["size"]] = self.scan_size
        self.run = self.tw.image(hold=True, mode="AC Mode", **sc)
        self._it = iter(self.run.lines(channels=self.CHANNELS))
        self._last = None
        return {"A_over_A0": float("nan")}

    def withdraw(self):
        if self.run is not None:
            try:
                if self.run.status in ("queued", "running"):
                    self.run.stop()
            except Exception:  # noqa: BLE001 -- already ended
                pass
        self.run, self._it, self._last = None, None, None

    # -- one line ----------------------------------------------------------------------
    def scan_line(self, s: Settings) -> dict:
        if self.run is None:
            self.engage(s)
        elif self._last is not None:
            sc = self._scan(s)
            self.run.next(scan={k: v for k, v in sc.items() if self._last.get(k) != v})
        try:
            line = next(self._it)
        except StopIteration as exc:
            raise RuntimeError("Frame ended early. No automatic restart.") from exc
        self._last = self._scan(s)
        if line.number != self.lines_used:
            raise RuntimeError("Missing or duplicate line")
        D = line.data
        for ch in self.CHANNELS:
            for direction in ("Trace","Retrace"):
                arr=np.asarray(D[ch][direction],float)
                if arr.shape!=(self.points,) or not np.isfinite(arr).all():
                    raise RuntimeError(f"Invalid {ch} {direction} line")
        tr = lambda c: np.asarray(D[c]["Trace"], float)
        rt = lambda c: np.asarray(D[c]["Retrace"], float)
        res = {"row": int(line.line), "height_trace_nm": tr("Height") * 1e9, "height_retrace_nm": rt("Height") * 1e9,
               "amp_error_nm": (tr("Amplitude") - s.setpoint * s.A0) * 1e9,
               "phase_deg": tr("Phase"),
               "twin_metrics": getattr(line, "metrics", None)}
        # per-pixel force estimate from observables only. v6.1 (2026-12-16, external review): TRACE phase only,
        # as in training (JudgedSim) and in the twin calibration that set the probe offsets and margins;
        # the larger of trace and retrace was a second, uncalibrated estimator.
        k_, Q_ = self.lever_k or 3.43, self.lever_Q or 120.0
        est = estimate_force_px(tr("Phase"), s.A0, s.setpoint, k_, Q_, self.probe_name)
        res["fmax_est_nN"] = est
        res["fmax_obs_nN"] = est         # what the controller sees, in judged AND test runs (v6 parity)
        if self.model_channels:          # our own tests: the model's force, kept for reports and refits
            res["fmax_nN"] = np.maximum(tr("MaxForce"), rt("MaxForce")) * 1e9
            res["fmin_nN"] = np.minimum(tr("MinForce"), rt("MinForce")) * 1e9
            res["force_source"] = "MaxForce (model channel, test mode)"
        else:                            # judged runs: the estimate stands in for MaxForce everywhere
            res["fmax_nN"] = est
            res["fmin_nN"] = np.full_like(est, np.nan)
            res["force_source"] = "estimate (phase, amplitude, setpoint, lever)"
        self.lines_used += 1
        res["obs"] = observable_metrics(res, s)
        return res

import os

import math

N_PX = 256

# ----------------------------------------------------------------------------
# Knobs (the tuner's 6) -- fixed ranges and per-line steps
# ----------------------------------------------------------------------------
SETPOINT = (0.40, 0.95)          # A_sp / A0
A0_NM = (5.0, 30.0)              # free amplitude
RATE = (0.25, 3.7)               # lines/s; upper = 1 / (2 N tau) for the default lever (sim ~3.68)
KI_MIN = 100.0                   # 1/s, our units; upper = Ki_crit / 2 (measured on the twin)
KP = (0.02, 0.30)                # our units, set directly
TRIGGER_LO = 0.60                # force-reflex trigger, fraction of the limit; upper = 1 - 2 sigma/limit

STEP_SETPOINT = 0.02
STEP_A0_NM = 1.0
STEP_RATE = 1.25                 # x 0.8 - 1.25 per line
STEP_KI = 1.5                    # x 0.67 - 1.5 per line (Kiru OK 2026-12-14 9:06 PM)
A0_QUANT_NM = 0.5                # CHOICE: A0 on a 0.5 nm grid so simulator tables can be cached

# ----------------------------------------------------------------------------
# Reflex strengths set by the tuner each line: (low, start, high)
# start = the fixed rule values Kiru approved; action 0 maps to start.
# ----------------------------------------------------------------------------
STRENGTHS = {
    "s": (0.25, 0.50, 0.70),     # force reflex: speed x s
    "d": (0.02, 0.05, 0.10),     # force reflex: setpoint + d
    "m": (0.00, 0.50, 1.00),     # regime reflex: mix A0 (m) vs setpoint (1 - m)
    "k": (0.50, 1.00, 1.50),     # regime reflex: size
    "c": (0.40, 0.50, 0.70),     # ringing reflex: I gain x c
    "b": (0.00, 1.00, 3.00),     # detachment reflex: strength
    "u": (0.50, 0.60, 0.80),     # detachment reflex: threshold, fraction of the gap A0 - A_sp
}

# Action vector (13, each in [-1, 1])
ACTION_NAMES = ["d_setpoint", "d_A0", "rate_mult", "ki_mult", "kp_set", "trigger_set",
                "s", "d", "m", "k", "c", "b", "u"]
# 2026-12-16 training switches (defaults = the 2026-12-15 design; set per run by train_ppo and from
# the actor file at deployment, so a policy always runs with the interface it was trained on):
#   OBS_HISTORY: the policy sees the last N lines' observations (memory; Peng et al. 2018: a
#     history-aware policy transferred better, 0.89 vs 0.67 real success). 1 = last line only.
#   ACTION_SET "knobs": the policy moves only setpoint, A0, rate and I gain; Kp, the force trigger
#     and the 7 reflex strengths stay at the approved values (action 0). Smaller action spaces are
#     where RL in SPM has worked (Krull et al. 2020: 12 discrete actions). "full" = all 13.
#   ACTION_SET "rate" (2026-12-16): the policy moves only the scan rate; everything else is the fixed
#     start + reflexes. This is fixed + reflexes with a learned speed schedule on top (problem 3's lever).
OBS_HISTORY = 1
ACTION_SET = "full"
ACTION_SETS = {"full": list(range(13)), "knobs": [0, 1, 2, 3], "rate": [2],
               "ratesp": [0, 2]}     # 2026-12-16 v6 R2: setpoint + rate, the two levers of the speed-force trade-off   # indices into ACTION_NAMES
KNOB_ACTIONS = 4                 # (old name) size of the "knobs" set

# ----------------------------------------------------------------------------
# Observations (24), all from data the twin also gives (3.1 card: min/max force per pixel)
# ----------------------------------------------------------------------------
OBS_NAMES = [
    "force_limit_over_50nN",                                   # goal
    "max_force_over_limit", "p95_force_over_limit", "share_over_limit",   # force
    "amp_error_rms_nm", "trace_retrace_rms_nm",               # image
    "mean_phase_minus90_over90", "share_repulsive", "flips_over_100",     # regime
    "steepest_step_nm_per_px", "roughness_nm",                # terrain (from measured height)
    "ringing_nm",                                              # stability
    "fired_force", "fired_regime", "fired_ringing", "fired_detach",       # reflex firings (last line)
    "detached_share",
    "setpoint", "A0_over_30nm", "rate_over_4", "gain_per_pixel_over_50", "kp_over_0.3", "trigger_fraction",  # knobs
    "progress",
]

# ----------------------------------------------------------------------------
# Rewards (Kiru finalised 2026-12-14 10:22 PM)
#   r_t = -[45 Over + 5 Crash + 0.5 Reflex] - [w_E E + w_P P + w_T T + w_F Fmed + w_W W]
# ----------------------------------------------------------------------------
SAFETY = {"over": 45.0, "crash": 5.0, "reflex": 0.5}
OVER_EXCESS_CAP = 10.0           # SAFEGUARD 2026-12-15 (approved by Kiru): per-pixel F/limit - 1 capped at 10
# Reward v2 (Kiru approved 2026-12-15 evening, after the 10-seed review): two extra safety terms,
# borrowed from the insect reflex-arc reward. Reason: the v1 Over term averages over 256 pixels,
# so a short 1.6x spike cost ~0.3 per line, about what scanning twice as fast saves; PPO learned
# that trade, while the rubric discards any image with one pixel over 10 nN.
#   barrier = w * (max(0, worst/limit - start) / width)^2      worst = largest force on the line
#   streak  = w_streak * min(n - 1, cap)                       n = consecutive lines over the limit
# reward="v1" in ACRLEnv / LineLoop gives the old reward (to re-score old runs).
REWARD_VERSION = "v2"
BARRIER = {"w": 2.5, "start": 0.75, "width": 0.25,
           "ratio_cap": 3.0}     # CHOICE: worst/limit capped at 3 (max 202.5 per line) so crash lines with
                                 # unphysical sim forces do not wreck the reward scale; the v1 Over term
                                 # keeps growing above that
STREAK = {"w": 1.0, "cap": 20}   # CHOICE (sim-checked 2026-12-15): line n of an over-limit run costs n - 1 more
# More v2 items from the insect reward (Kiru approved 2026-12-15, insect values):
CRISIS = {"w": 3.5, "level": 2.0}  # flat cost for a line whose worst force is above 2 x the limit
SHAPING = {"w": 0.25}              # potential-based shaping, Phi = -0.25 * image error E (nm);
                                   # F = gamma Phi(s') - Phi(s) (Ng et al. 1999: same best policy).
                                   # Training signal only: evaluation returns leave it out (rec "r_task").
REWARD_SCALE = 0.1                 # env returns 0.1 x reward to PPO (then VecNormalize by the running
                                   # return std, as before); evaluation returns stay unscaled
# Policy start and exploration (insect code; Kiru approved 2026-12-15)
LOG_STD_RANGE = (math.log(0.08), 0.0)   # PPO exploration std clamped to [0.08, 1]
ACTION_SQUASH = "logistic"         # a = 2 sigmoid(u) - 1: logistic-normal, bounded in (-1, 1) without
                                   # clipping; "clip" = the old clipped Gaussian. Action 0 = hold the
                                   # knobs at the grid's best fixed setting with the approved reflex
                                   # strengths, so the action head starts with bias 0 and tiny weights
OBS_FORCE_CAP = 20.0             # CHOICE: force ratios in the observation clipped at 20 x the limit
SAFE_GPP_FLOOR = 10.0            # CHOICE: emergency safe settings keep at least this gain per pixel
# 2026-12-16 changes from the literature review + twin runs (Kiru: "change it, no need for my
# approval" if they match the scientific methods; each kept only if it wins a before/after test).
# Each switch's OLD value gives the 2026-12-15 behaviour exactly.
#   GAIN_MODE "time": the loop's stability limit is a time-domain property (Kodera et al. 2006,
#     bandwidth <= f0/4; Kohl et al. 2016, one gain margin whatever the scan speed). So the start
#     gain is a fraction of the critical gain, slowing down never cuts Ki, and the cap is
#     KI_CAP_FRAC x Ki_crit (Kohl: 30 % below ringing onset; twin: lowest error at 0.67-0.9 x crit).
#     "gpp" = old: Ki scales with the line rate (gain per pixel), cap 0.5 x Ki_crit.
GAIN_MODE = "gpp"   # 2026-12-16 A/B: "time" (start 0.6 x critical) went unstable on AC240 P1 (3/8 worlds over); 0.3/0.4 safe but no consistent gain -> old start kept
KI_START_FRAC = 0.6
KI_CAP_FRAC = 0.7
#   DETACH_MODE "gain": on lift-off ("parachuting") raise the effective gain for the next line,
#     keep the setpoint (Kodera et al. 2006: amplified error above an upper threshold); lowering
#     the setpoint taps harder (Guzman 2017). "setpoint" = old.
DETACH_MODE = "gain"
DETACH_GAIN_STEP = 0.25          # next line Ki x (1 + 0.25 b), capped at the gain cap
#   FORCE_SPLIT: a line whose MEDIAN force is high (operating point, not a topography spike) also
#     lowers the free amplitude persistently (peak force scales with A0: Garcia & San Paulo 1999,
#     Guzman 2017; twin AC160 20 -> 5 nm: 10-21 -> 6-9 nN). Spikes (max >> median) keep the
#     old response (slow down, setpoint up). False = old.
FORCE_SPLIT = True
FORCE_BROAD_FRAC = 0.5           # median force > 0.5 x trigger force = broad
FORCE_A0_STEP_NM = 2.0
TASKS = {
    1: {"name": "best image under max force", "w_E": 1.1, "w_P": 0.005, "w_T": 0.2, "w_F": 0.0, "w_W": 0.0,
        "wrong": None, "limit_nN": (5.0, 50.0)},
    2: {"name": "stable repulsive at lowest force", "w_E": 0.3, "w_P": 0.001, "w_T": 0.05, "w_F": 0.045, "w_W": 6.0,
        "wrong": "attractive", "limit_nN": (40.0, 40.0)},
    3: {"name": "fastest attractive scan", "w_E": 0.4, "w_P": 0.001, "w_T": 0.45, "w_F": 0.0, "w_W": 6.0,
        "wrong": "repulsive", "limit_nN": (40.0, 40.0)},
}
GAMMA = 0.99
# v6 (2026-12-16): the dilated-truth line error is ~0.5 x the observable E it replaces (same worlds,
# fixed + reflex, 64 lines: P3 ratio 0.40-0.49, P1 0.51-0.78); x2 keeps fidelity's weight against time
# as Kiru set it (w_E, w_T unchanged).
DILATED_E_SCALE = 2.0
LINES_PER_IMAGE = 256

# Emergency stop (not learned)
EMERGENCY_FORCE_FACTOR = 1.5

# Start settings (an operator's typical first try; CHOICE). Used by the "reflex" baseline
# and by the first training round.
START = {"setpoint": 0.80, "A0_nm": 15.0, "rate": 1.0, "gain_per_pixel": 20.0, "kp": 0.10, "trigger": 0.80}
# Round 2 (CHOICE 2026-12-15): the tuner starts from the best fixed settings of the grid search
# (evaluate.py grid, simulator, 3 worlds, 64-line images; task 1 at a 15 nN limit), so it learns
# to adapt from a good operator setting instead of first walking there (A0 moves 1 nm per line).
# Kiru 2026-12-15: SAFE-FIRST = best score among settings with no pixel over the limit ("best_safe").
# Task 1 changed from the plain best (0.85, 5, 1.0) to best_safe; tasks 2 and 3 were already safe.
TASK_START = {
    1: {"setpoint": 0.95, "A0_nm": 5.0, "rate": 1.0},
    2: {"setpoint": 0.75, "A0_nm": 20.0, "rate": 0.5},
    3: {"setpoint": 0.85, "A0_nm": 5.0, "rate": 2.0},
}


def strength_from_action(name: str, a: float) -> float:
    """Piecewise-linear: a = -1 -> low, 0 -> start, +1 -> high."""
    lo, st, hi = STRENGTHS[name]
    a = max(-1.0, min(1.0, float(a)))
    return st + a * (hi - st) if a >= 0 else st + a * (st - lo)


def gain_per_pixel(ki: float, rate: float, n_px: int = N_PX) -> float:
    return ki / (rate * 2 * n_px)


def ki_from_gpp(gpp: float, rate: float, n_px: int = N_PX) -> float:
    return gpp * rate * 2 * n_px


# ----------------------------------------------------------------------------
# Twin-fit rules (2026-12-15, thread "Fit the simulator to the AFM twin")
# ----------------------------------------------------------------------------
# Drive at resonance (twin Target Percent 0). The twin reports the lever's own phase and
# scores "attractive" as phase > 90 deg; at Target Percent -5 the free phase is 71.6 deg, so
# an attractive scan read as 2 % attractive (Kiru's twin test); at 0 it read 100 %, same tracking.
DRIVE_T_PERCENT = 0.0            # twin tune setting
DRIVE_DROP = 0.0                 # the same in the simulator (Settings.drive_drop)
# Hard tip-speed cap (not learned): tip speed = 2 x scan size x line rate. Kiru's twin test:
# seed 6's fast end state reached 0/10 trench floors at 2 um, 9/10 with 0.62 nm median error
# after halving the line rate to keep 6.2 um/s (the speed that worked at 1 um).
TIP_SPEED_MAX = 6.2e-6           # m/s


def rate_for_tip_speed(scan_size_m: float | None, v_max: float = TIP_SPEED_MAX) -> float:
    """Highest line rate (lines/s) that keeps the tip at or below v_max."""
    if not scan_size_m or scan_size_m <= 0:
        return float("inf")
    return v_max / (2.0 * scan_size_m)


def rate_max(f0: float, Q: float, n_px: int = N_PX) -> float:
    tau = 2 * Q / (2 * math.pi * f0)
    return 1.0 / (2 * n_px * tau)


def obs_names() -> list:
    """Observation names for the current OBS_HISTORY (newest line first)."""
    out = list(OBS_NAMES)
    for h in range(1, int(OBS_HISTORY)):
        out += [f"{n}@-{h}" for n in OBS_NAMES]
    return out


def action_names() -> list:
    return [ACTION_NAMES[i] for i in ACTION_SETS[ACTION_SET]]


def full_action(a):
    """A policy's action (its own action set) -> the 13-entry action; the rest 0 = approved values."""
    import numpy as _np
    a = _np.asarray(a, float).ravel()
    if a.size == len(ACTION_NAMES):
        return a
    idx = ACTION_SETS[ACTION_SET] if len(ACTION_SETS[ACTION_SET]) == a.size else list(range(a.size))
    full = _np.zeros(len(ACTION_NAMES))
    full[idx] = a
    return full


def set_policy_interface(history: int = 1, actions: str = "full"):
    global OBS_HISTORY, ACTION_SET
    OBS_HISTORY, ACTION_SET = int(history), str(actions)

# 2026-12-16 (problem 3 test worlds 100001, 100005): a ringing alarm on line 1, right after the start,
# halved the stored I gain (twice: 9514 -> 2378); detachment then fired on 154 of 256 lines but only
# raises the next line's gain, so the gain never came back. The twin showed false ringing alarms on
# the first lines after settling too. Old behaviour: RING_SKIP_LINES = 0, RING_RECOVER = 1.0.
RING_SKIP_LINES = 2      # ignore the ringing check on the first N lines after the start
RING_RECOVER = 1.1       # after a ringing cut: on each detaching line with no ringing, stored Ki x this,
                         # up to its value before the cut

C = sys.modules[__name__]      # the modules use config as `C.`; here it is this file


####################################################################################################
# REFLEX CONTROLLER (knobs, reflexes, arbiter, observation)
# (from ac_rl_2026-12-15/acrl/controller.py)
####################################################################################################
import os

import os as _os
_CODE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import math
import sys
from dataclasses import dataclass, field, replace

import numpy as np


SIM_DIR = _CODE_ROOT + "/ac_sim_2026-12-14"
if SIM_DIR not in sys.path:
    pass  # (single file: was sys.path.insert(0, SIM_DIR))

FORCE_RATE_EXP = 0.5       # CHOICE: max force ~ rate^0.5 at fixed Ki ~10k (sim, 4 random worlds, rates 0.25-2:
                           # median exponent 0.51; 0.83 was measured at Ki 300 and made the reflex latch)
FORCE_SPEED_EXP = 1.2      # speed x min(s, (trigger/F)^1.2) (Kiru 2026-12-14)
FORCE_RELEASE = 0.9        # CHOICE: hysteresis, release when the prediction < 0.9 x trigger
FORCE_SP_CAP = 0.98        # CHOICE: force reflex may raise the setpoint up to here (temporary)
REGIME_FLIPS = 3           # >= 3 flips in any 10-px window (Kiru 2026-12-14)
REGIME_WINDOW = 10
DETACH_PX = 3              # CHOICE: detachment reflex fires on >= 3 detached pixels in the last line
DETACH_SP_STEP = 0.01      # CHOICE: line-level response, setpoint - 0.01 x b (Umeda & Kodera: lower setpoint)
RING_JUMP = 10.0           # ringing > 10 x quiet level (as the critical-gain rule)
RING_FLOOR_NM = 0.01
EDGE_PX_IGNORE = 1         # twin 2026-12-16: pixel 0 carries a line-start MaxForce transient (see summarise)
RING_MIN_KI_FRAC = 0.25    # CHOICE (2026-12-15): the ringing rule only counts when Ki >= Ki_crit / 4.
                           # Below that the loop has a gain margin > 4 and cannot ring; in random
                           # rollouts 138/600 lines fired with Ki ~ 0.01 Ki_crit: poor tracking on rough
                           # samples raises the pixel-to-pixel error scatter, and cutting Ki made it worse.


# ----------------------------------------------------------------------------
# Instrument facts the controller needs (measured on day 1 on the twin)
# ----------------------------------------------------------------------------
@dataclass
class Instrument:
    ki_crit: float                 # critical I gain, our units (1/s)
    rate_max: float                # 1 / (2 N tau), lines/s
    quiet_ringing_nm: float        # ringing metric at a safe gain (noise floor)
    force_sigma_rel: float = 0.13  # relative error of the rule force sensor (robust sigma of log ratio,
                                   # sim, random actions, 511 line pairs; plain std 0.31). trigger_hi = 0.74
    pixel_reflex: bool = False     # True only in the simulator: detachment boost inside the scan
    scan_size_m: float | None = None   # fast-axis scan size: sets the tip-speed cap (C.TIP_SPEED_MAX)

    @property
    def ki_max(self) -> float:
        return (C.KI_CAP_FRAC if C.GAIN_MODE == "time" else 0.5) * self.ki_crit

    @property
    def ringing_threshold(self) -> float:
        return max(RING_JUMP * self.quiet_ringing_nm, RING_FLOOR_NM)

    @property
    def trigger_hi(self) -> float:
        return max(C.TRIGGER_LO, 1.0 - 2.0 * self.force_sigma_rel)

    @property
    def rate_hi(self) -> float:
        # tip-speed rule: never faster than C.TIP_SPEED_MAX, whatever the scan size (200 nm - 2 um)
        return max(C.RATE[0], min(C.RATE[1], self.rate_max, C.rate_for_tip_speed(self.scan_size_m)))


# ----------------------------------------------------------------------------
# Knobs (tuner state) and strengths
# ----------------------------------------------------------------------------
@dataclass
class Knobs:
    setpoint: float
    A0_nm: float                   # unquantised; quantised to 0.5 nm when sent
    rate: float
    ki: float
    kp: float
    trigger: float                 # fraction of the force limit
    st: dict = field(default_factory=lambda: {n: v[1] for n, v in C.STRENGTHS.items()})

    @classmethod
    def start(cls, inst: Instrument, over: dict | None = None) -> "Knobs":
        S = {**C.START, **(over or {})}
        if getattr(C, "HOLD_KI", None):                 # a stated twin gain, the same at any rate
            ki0 = float(C.HOLD_KI)
        elif C.GAIN_MODE == "time":                     # fraction of the critical gain, any rate
            ki0 = S.get("ki_frac", C.KI_START_FRAC) * inst.ki_crit
        else:
            ki0 = C.ki_from_gpp(S["gain_per_pixel"], S["rate"])
        k = cls(S["setpoint"], S["A0_nm"], S["rate"], ki0, S["kp"], S["trigger"])
        return k.clip(inst)

    def clip(self, inst: Instrument) -> "Knobs":
        self.setpoint = float(np.clip(self.setpoint, *C.SETPOINT))
        self.A0_nm = float(np.clip(self.A0_nm, *C.A0_NM))
        self.rate = float(np.clip(self.rate, C.RATE[0], inst.rate_hi))
        self.ki = float(np.clip(self.ki, C.KI_MIN, inst.ki_max))
        self.kp = float(np.clip(self.kp, *C.KP))
        self.trigger = float(np.clip(self.trigger, C.TRIGGER_LO, inst.trigger_hi))
        return self

    def copy(self) -> "Knobs":
        return replace(self, st=dict(self.st))

    @property
    def A0_sent_nm(self) -> float:
        return round(self.A0_nm / C.A0_QUANT_NM) * C.A0_QUANT_NM

    def settings(self) -> Settings:
        return Settings(A0=self.A0_sent_nm * 1e-9, setpoint=self.setpoint, Ki=self.ki, Kp=self.kp,
                        line_rate=self.rate, drive_drop=C.DRIVE_DROP)


def _set_direct(a: float, lo: float, start: float, hi: float) -> float:
    a = float(np.clip(a, -1.0, 1.0))
    return start + a * (hi - start) if a >= 0 else start + a * (start - lo)


def apply_action(k: Knobs, a, inst: Instrument) -> Knobs:
    """Tuner action (13 numbers in [-1, 1], order C.ACTION_NAMES) -> new knobs. A shorter action
    (ACTION_SET "knobs") is padded with 0 = Kp, trigger and reflex strengths at the approved values."""
    a = np.clip(np.asarray(a, float), -1.0, 1.0)
    if a.size < len(C.ACTION_NAMES):
        a = C.full_action(a)          # placed at the action set's own entries (2026-12-16: "rate" = entry 2)
    k = k.copy()
    k.setpoint += a[0] * C.STEP_SETPOINT
    k.A0_nm += a[1] * C.STEP_A0_NM
    k.rate *= C.STEP_RATE ** a[2]
    k.ki *= C.STEP_KI ** a[3]
    k.kp = _set_direct(a[4], C.KP[0], C.START["kp"], C.KP[1])
    k.trigger = _set_direct(a[5], C.TRIGGER_LO, min(C.START["trigger"], inst.trigger_hi), inst.trigger_hi)
    for i, n in enumerate(["s", "d", "m", "k", "c", "b", "u"]):
        k.st[n] = C.strength_from_action(n, a[6 + i])
    return k.clip(inst)


# ----------------------------------------------------------------------------
# Line summary from observables only
# ----------------------------------------------------------------------------
def max_flips_in_window(rep: np.ndarray, w: int = REGIME_WINDOW) -> int:
    f = np.flatnonzero(np.diff(np.asarray(rep).astype(np.int8)))
    if f.size == 0:
        return 0
    # flips whose index lies in [a, a + w) for each flip a (same as regime_ev.py)
    return int((np.searchsorted(f, f + w) - np.arange(f.size)).max())


def summarise(line: dict, eff: Knobs, limit_nN: float, force_gain: float = 1.0) -> dict:
    """Per-line numbers the tuner and the reflex sensors see. force_gain models a
    force-reading calibration error (1.0 on the twin; randomised in training)."""
    err = np.asarray(line["amp_error_nm"], float)
    ph = np.asarray(line["phase_deg"], float)
    zt = np.asarray(line["height_trace_nm"], float)
    zr = np.asarray(line["height_retrace_nm"], float)
    # 2026-12-16 (v6): what the tuner and the reflexes SEE is fmax_obs_nN when the backend gives it (the
    # per-pixel force estimate: judged twin runs, v6 training); fmax_nN (true force) stays for the reward.
    f_raw = np.asarray(line.get("fmax_obs_nN", line["fmax_nN"]), float) * force_gain
    # Twin 2026-12-16 (runs R1/R2, TipCheck, gain held, no reflexes): single-pixel MaxForce spikes of
    # 0.1-7 uN at pixel 0 ONLY, on the same lines for AC240 and AC160, independent of setpoint, gain, rate
    # and amplitude; the true surface there is ordinary. A line-start transient we cannot act on: the
    # reflexes and the emergency stop ignore the first EDGE_PX_IGNORE pixels (raw max kept as max_f_raw).
    f = f_raw[EDGE_PX_IGNORE:] if f_raw.size > EDGE_PX_IGNORE + 3 else f_raw
    rep = ph < 90.0
    gap = eff.A0_sent_nm * (1.0 - eff.setpoint)
    dz = np.diff(zt)
    return {
        "max_f": float(f.max()), "max_f_raw": float(f_raw.max()),
        "p95_f": float(np.percentile(f, 95)), "median_f": float(np.median(f)),
        "share_over": float(np.mean(f > limit_nN)),
        "amp_err_rms": float(np.sqrt(np.mean(err ** 2))),
        "tr_rms": float(np.std(zt - zr)),
        "mean_phase": float(np.mean(ph)),
        "share_rep": float(rep.mean()),
        "flips": int(np.count_nonzero(np.diff(rep.astype(np.int8)))),
        "max_flips_10": max_flips_in_window(rep),
        "steepest": float(np.abs(dz).max()),
        "rough": float(1.4826 * np.median(np.abs(dz - np.median(dz))) / math.sqrt(2)),
        "ringing": ringing_metric(err),
        "detached_px": int(np.count_nonzero(err > eff.st["u"] * gap)),
        "rate_eff": eff.rate, "sp_eff": eff.setpoint, "A0_eff": eff.A0_sent_nm, "ki_eff": eff.ki,
        "kp_eff": eff.kp, "limit": float(limit_nN),
    }


# ----------------------------------------------------------------------------
# Rule sensors (replaced by learned sensors in sensors.py when available)
# ----------------------------------------------------------------------------
class RuleSensors:
    """Fixed rules agreed with Kiru. Each returns a scalar the arbiter compares."""

    def force_pred(self, last: dict, k: Knobs) -> float:
        """Next line's max force at the tuner's rate, from the last line's max force."""
        return last["max_f"] * (k.rate / last["rate_eff"]) ** FORCE_RATE_EXP

    def ringing(self, last: dict, k: Knobs, inst: Instrument) -> bool:
        return bool(np.isfinite(last["ringing"]) and last["ringing"] > inst.ringing_threshold
                    and last["ki_eff"] >= RING_MIN_KI_FRAC * inst.ki_crit)

    def bistable(self, last: dict, k: Knobs) -> bool:
        return last["max_flips_10"] >= REGIME_FLIPS

    def detaching(self, last: dict, k: Knobs) -> bool:
        return last["detached_px"] >= DETACH_PX


# ----------------------------------------------------------------------------
# Reflex arbiter
# ----------------------------------------------------------------------------
@dataclass
class ReflexState:
    force_on: bool = False
    n_lines: int = 0                 # lines seen (2026-12-16: ringing settle guard)
    ki_before_cut: float | None = None   # stored Ki before the first ringing cut (2026-12-16: recovery)


def regime_direction(task: int, last: dict) -> int:
    """+1 = towards repulsive (A0 up / setpoint down), -1 = towards attractive.
    Task 2 wants repulsive, task 3 attractive, task 1 the majority of the last line
    (CHOICE: whole line; the rule said last 10 px, which at line level is the line's end)."""
    if task == 2:
        return +1
    if task == 3:
        return -1
    return +1 if last["share_rep"] >= 0.5 else -1


def arbitrate(k: Knobs, last: dict | None, task: int, limit_nN: float, inst: Instrument,
              state: ReflexState, sensors=None) -> tuple[Knobs, Knobs, dict]:
    """Returns (new tuner knobs incl. persistent reflex changes, effective knobs for the
    next line incl. temporary changes, fired flags)."""
    sensors = sensors or RuleSensors()
    fired = {"force": 0, "ringing": 0, "regime": 0, "detach": 0}
    k = k.copy()
    if last is None:
        return k, k.copy(), fired
    st = k.st

    # 1. force (temporary: speed and setpoint for the next line only; Ki unchanged)
    trig = k.trigger * limit_nN
    F = sensors.force_pred(last, k)
    on = F > (FORCE_RELEASE * trig if state.force_on else trig)
    upper = getattr(sensors, "force_upper", None)          # learned sensor: F_hat + 2 sigma_hat
    if upper is not None and upper(last, k) > limit_nN:    # CHOICE: also fire when the band crosses the limit
        on = True
    state.force_on = bool(on)
    speed = sp_up = 0.0
    if on:
        fired["force"] = 1
        speed = min(st["s"], (trig / max(F, 1e-9)) ** FORCE_SPEED_EXP)
        sp_up = st["d"]
        if C.FORCE_SPLIT and last["median_f"] > C.FORCE_BROAD_FRAC * trig:
            k.A0_nm -= C.FORCE_A0_STEP_NM               # broad force: tap with less amplitude (persistent)

    # 2. ringing (persistent: I gain x c). Not on the first C.RING_SKIP_LINES lines (start transient).
    state.n_lines += 1
    if state.n_lines > C.RING_SKIP_LINES and sensors.ringing(last, k, inst):
        fired["ringing"] = 1
        if state.ki_before_cut is None:
            state.ki_before_cut = k.ki
        k.ki *= st["c"]

    # 3. regime (persistent). Force has priority: on a force-reflex line the regime
    #    reflex may only move towards attractive (which also lowers force).
    if sensors.bistable(last, k):
        dirn = regime_direction(task, last)
        if not (on and dirn > 0):
            fired["regime"] = 1
            k.A0_nm += dirn * st["m"] * st["k"] * 2.0
            k.setpoint -= dirn * (1.0 - st["m"]) * st["k"] * 0.02

    k.clip(inst)
    eff = k.copy()
    if on:
        eff.rate = max(C.RATE[0], k.rate * speed)
        eff.setpoint = min(FORCE_SP_CAP, k.setpoint + sp_up)

    # 4. detachment (lowest priority; off while force or ringing reflex acts)
    blocked = on or fired["ringing"]
    if not blocked and not inst.pixel_reflex and sensors.detaching(last, k):
        fired["detach"] = 1
        if C.DETACH_MODE == "gain":                     # Kodera 2006: more gain on lift-off, same setpoint
            if state.ki_before_cut is not None and C.RING_RECOVER > 1.0:   # undo an earlier ringing cut, slowly
                k.ki = min(state.ki_before_cut, k.ki * C.RING_RECOVER)
                eff.ki = max(eff.ki, k.ki)
            eff.ki = min(inst.ki_max, eff.ki * (1.0 + C.DETACH_GAIN_STEP * st["b"]))
        else:
            eff.setpoint = max(C.SETPOINT[0], eff.setpoint - DETACH_SP_STEP * st["b"])
    eff.st = dict(st)
    eff.st["_boost"] = 0.0
    if inst.pixel_reflex and not blocked:
        # in-scan gain boost with the fixed headroom cap b <= Ki_crit / (2 Ki) - 1
        eff.st["_boost"] = min(st["b"], max(0.0, inst.ki_crit / (2.0 * eff.ki) - 1.0))
        if sensors.detaching(last, k):
            fired["detach"] = 1
    return k, eff, fired


def effective_settings(eff: Knobs) -> Settings:
    s = eff.settings()
    b = eff.st.get("_boost", 0.0)
    if b > 0:
        s = replace(s, boost=b, boost_u=eff.st["u"])
    return s


# ----------------------------------------------------------------------------
# Emergency stop (not learned)
# ----------------------------------------------------------------------------
def emergency(last: dict, crashed: bool, limit_nN: float) -> bool:
    return bool(crashed or last["max_f"] > C.EMERGENCY_FORCE_FACTOR * limit_nN)


def safe_knobs(k: Knobs, inst: Instrument) -> Knobs:
    """Safe settings after an emergency: setpoint +0.1, rate x0.5, and Ki scaled with the
    actual rate change so the gain per pixel stays the same, but not below SAFE_GPP_FLOOR.
    (CHOICE 2026-12-15: the first version halved Ki even at the rate floor, which drove the
    gain per pixel to ~0.8 and let the tip crash into steps.)"""
    k = k.copy()
    old_rate = k.rate
    k.setpoint += 0.10
    k.rate = max(C.RATE[0], k.rate * 0.5)
    if getattr(C, "HOLD_KI", None):
        pass                                            # the gain is a time-domain setting: slowing down keeps it
    elif C.GAIN_MODE == "time":
        # 2026-12-16: keep Ki (1/s). Slowing down at the same Ki gives the loop more time per pixel;
        # cutting it with the rate (old rule) took the twin from gain 20 to 1.3 and lost tracking.
        k.ki = max(k.ki, C.KI_START_FRAC * inst.ki_crit * 0.5)
    else:
        k.ki = max(k.ki * k.rate / old_rate, C.ki_from_gpp(C.SAFE_GPP_FLOOR, k.rate))
    return k.clip(inst)


# ----------------------------------------------------------------------------
# Observation vector (order = C.OBS_NAMES)
# ----------------------------------------------------------------------------
def observation(last: dict | None, k: Knobs, fired: dict, limit_nN: float, progress: float) -> np.ndarray:
    gpp = C.gain_per_pixel(k.ki, k.rate)
    knob_part = [k.setpoint, k.A0_nm / 30.0, k.rate / 4.0, gpp / 50.0, k.kp / 0.3, k.trigger]
    if last is None:
        line_part = [0.0] * 16
    else:
        ring = last["ringing"] if np.isfinite(last["ringing"]) else 0.0
        cap = C.OBS_FORCE_CAP
        line_part = [
            min(last["max_f"] / limit_nN, cap), min(last["p95_f"] / limit_nN, cap), last["share_over"],
            last["amp_err_rms"], last["tr_rms"],
            (last["mean_phase"] - 90.0) / 90.0, last["share_rep"], last["flips"] / 100.0,
            last["steepest"], last["rough"], ring,
            fired["force"], fired["regime"], fired["ringing"], fired["detach"],
            last["detached_px"] / C.N_PX,
        ]
    v = np.array([limit_nN / 50.0] + line_part + knob_part + [progress], np.float32)
    assert v.size == len(C.OBS_NAMES)
    return v

import os

import numpy as np


NO_FIRE = {"force": 0, "ringing": 0, "regime": 0, "detach": 0}


def line_reward(task: int, out: dict, last: dict, eff: Knobs, fired: dict, crashed: bool,
                limit_nN: float, streak: int = 0, reward: str = C.REWARD_VERSION,
                E_override: float | None = None) -> tuple[float, dict]:
    """Kiru's final reward (2026-12-14), plus (reward="v2", Kiru 2026-12-15) the worst-pixel
    barrier and the over-limit streak penalty (config.BARRIER, config.STREAK). `streak` = number
    of consecutive lines over the limit INCLUDING this one (0 if this line is under).
    v2 also: crisis = 3.5 if the worst force is above 2 x the limit. (Image-error shaping is
    added in LineLoop.step, since it needs the previous line.)
    Uses the backend's per-pixel peak force (true force in the simulator; the twin's
    reported max force on the twin)."""
    w = C.TASKS[task]
    f = np.asarray(out["fmax_nN"], float)
    # SAFEGUARD (2026-12-15, approved by Kiru): the relative excess per pixel is capped at
    # OVER_EXCESS_CAP. Only matters above 11 x the limit, i.e. after a crash, where the
    # simulator's Hertz force is unphysical (up to 1e12 nN seen) and one such line wrecked
    # the reward scaling of a whole training run. Such a line still costs >= 45 x 11 = 495.
    over = float(np.mean(f > limit_nN) + np.mean(np.clip(f / limit_nN - 1.0, 0.0, C.OVER_EXCESS_CAP)))
    reflex = float(any(fired.values()))
    E = last["amp_err_rms"] + last["tr_rms"]
    if E_override is not None and np.isfinite(E_override):   # fidelity "truth" (training in the simulator)
        E = float(E_override)
    P = float(last["flips"])
    T = 1.0 / eff.rate
    Fmed = float(np.median(f))
    rep = float(np.mean(np.asarray(out["phase_deg"]) < 90.0))
    W = {None: 0.0, "attractive": 1.0 - rep, "repulsive": rep}[w["wrong"]]
    safety = C.SAFETY["over"] * over + C.SAFETY["crash"] * float(crashed) + C.SAFETY["reflex"] * reflex
    barrier = streak_cost = crisis = 0.0
    if reward == "v2":
        b = C.BARRIER
        ratio = min(float(f.max()) / limit_nN, b["ratio_cap"])
        barrier = b["w"] * (max(0.0, ratio - b["start"]) / b["width"]) ** 2
        streak_cost = C.STREAK["w"] * min(max(streak - 1, 0), C.STREAK["cap"])
        crisis = C.CRISIS["w"] * float(float(f.max()) > C.CRISIS["level"] * limit_nN)
        safety += barrier + streak_cost + crisis
    elif reward != "v1":
        raise ValueError(f"unknown reward version {reward!r}")
    goal = w["w_E"] * E + w["w_P"] * P + w["w_T"] * T + w["w_F"] * Fmed + w["w_W"] * W
    parts = {"over": over, "crash": float(crashed), "reflex": reflex, "E": E, "P": P, "T": T,
             "Fmed": Fmed, "W": W, "barrier": barrier, "streak": streak_cost, "crisis": crisis,
             "safety": safety, "goal": goal, "true_max_f": float(f.max()),
             "px_over": float(np.mean(f > limit_nN))}
    return -(safety + goal), parts


class LineLoop:
    def __init__(self, task: int, limit_nN: float, inst: Instrument, n_lines: int = C.LINES_PER_IMAGE,
                 start: dict | None = None, reflexes: bool = True, emergency_stop: bool = True,
                 sensors=None, reward: str = C.REWARD_VERSION, fidelity: str = "observable",
                 score_limit_nN: float | None = None, crash_feedback: bool = True):
        self.task, self.limit, self.inst, self.n_lines = task, float(limit_nN), inst, n_lines
        # v6.1 (2026-12-16, external review): the controller's OPERATING limit (reflex trigger, emergency
        # stop, observation) and the SCORING limit (reward, over-limit counts) are separate. Default: the
        # same (training unchanged). Evaluation runs a policy at the limit it was trained at (8 nN) and
        # scores at the rubric's 10 nN.
        self.score_limit = float(score_limit_nN) if score_limit_nN is not None else self.limit
        # crash_feedback=False: the simulator's crash flag only scores; it no longer triggers the
        # emergency stop (the twin has no such flag, so a judged run cannot use it).
        self.crash_feedback = crash_feedback
        self.reward = reward
        # fidelity "truth" (2026-12-16): the reward's image term is the simulator's true height error
        # (tracking_rms_nm, against Truth), as problem 1 is scored; privileged information for the
        # reward only (Peng et al. 2018 gave their critic the true dynamics); the policy's inputs do
        # not change. On the twin there is no truth and the observable proxy is used.
        self.fidelity = fidelity
        self.history = int(C.OBS_HISTORY)
        self._hist = []
        self.start, self.use_reflexes, self.use_emergency = start, reflexes, emergency_stop
        self.sensors = sensors or RuleSensors()

    def begin(self, be, settle_lines: int = 1) -> np.ndarray:
        """Engage at the start settings; CHOICE: one settling line, not scored and not
        observed (in the simulator the first line after engage peaks at 50-250 nN)."""
        self.knobs = Knobs.start(self.inst, self.start)
        self.state = ReflexState()
        self.last, self.fired, self.t = None, dict(NO_FIRE), 0
        self.streak = 0                    # consecutive lines over the limit (reward v2)
        self.phi = None                    # shaping potential of the previous line (reward v2)
        be.engage(self.knobs.settings())
        self.settle_out = None             # kept: the twin run sets the ringing noise floor from it
        for _ in range(settle_lines):
            self.settle_out = be.scan_line(self.knobs.settings())
        o = observation(None, self.knobs, self.fired, self.limit, 0.0)
        self._hist = [np.zeros_like(o)] * (self.history - 1)
        return self._stack(o)

    def _stack(self, o: np.ndarray) -> np.ndarray:
        """Newest line first, then the history (memory, C.OBS_HISTORY lines in all)."""
        if self.history <= 1:
            return o
        self._hist = [o] + self._hist[: self.history - 1]
        return np.concatenate(self._hist).astype(np.float32)

    def step(self, be, action, force_gain: float = 1.0):
        k = apply_action(self.knobs, action, self.inst)
        if self.use_reflexes:
            k, eff, fired = arbitrate(k, self.last, self.task, self.limit, self.inst, self.state, self.sensors)
        else:
            eff, fired = k.copy(), dict(NO_FIRE)
            eff.st["_boost"] = 0.0
        s = effective_settings(eff)
        out = be.scan_line(s)
        last = summarise(out, eff, self.limit, force_gain=force_gain)
        m = out.get("metrics") or out.get("sim_truth", {}).get("metrics", {})
        crashed_px = m.get("crash_pixels", 0) > 0
        emer = emergency(last, crashed_px and self.crash_feedback, self.limit) if self.use_emergency else False
        over_line = float(np.max(out["fmax_nN"])) > self.score_limit
        self.streak = self.streak + 1 if over_line else 0
        E_true = (m.get("tracking_rms_nm") if self.fidelity == "truth" else
                  C.DILATED_E_SCALE * m["tracking_dil_rms_nm"] if (self.fidelity == "dilated" and
                                                                     "tracking_dil_rms_nm" in m) else None)
        r, parts = line_reward(self.task, out, last, eff, fired, crashed_px or emer, self.score_limit,
                               streak=self.streak, reward=self.reward, E_override=E_true)
        r_task, shaping = float(r), 0.0
        if self.reward == "v2":            # potential-based shaping on image error (Ng et al. 1999)
            phi = -C.SHAPING["w"] * parts["E"]
            shaping = C.GAMMA * phi - (self.phi if self.phi is not None else phi)
            self.phi = phi
            r = r_task + shaping
        if emer:
            k = safe_knobs(k, self.inst)
            self.state.force_on = False
        self.knobs, self.last, self.fired = k, last, fired
        self.t += 1
        obs = observation(last, k, fired, self.limit, self.t / self.n_lines)
        if not np.all(np.isfinite(obs)):
            obs = np.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0)
        obs = self._stack(obs)
        rec = {"t": self.t, "r": float(r), "r_task": r_task, "shaping": shaping, **parts, "emergency": float(emer),
               **{f"fired_{n}": v for n, v in fired.items()},
               "tracking": float(m.get("tracking_rms_nm", float("nan"))),
               "setpoint": k.setpoint, "A0": k.A0_sent_nm, "rate": k.rate, "ki": k.ki, "kp": k.kp,
               "trigger": k.trigger, "eff_rate": eff.rate, "eff_setpoint": eff.setpoint,
               "boost": eff.st.get("_boost", 0.0), "meas_max_f": last["max_f"], "share_rep": last["share_rep"],
               **{f"st_{n}": v for n, v in k.st.items() if not n.startswith("_")}}
        return obs, float(r), rec, out, last


import os

import json

import numpy as np



class NumpyActor:
    def __init__(self, path):
        d = path if isinstance(path, dict) else json.load(open(path))   # dict: from the weights file
        self.layers = [(np.array(l["W"]), np.array(l["b"])) for l in d["layers"]]
        self.mean = np.array(d["obs_mean"])
        self.std = np.sqrt(np.array(d["obs_var"]) + d["obs_eps"])
        self.clip = d["obs_clip"]
        # 2026-12-16: the actor sets the interface it was trained with (memory length, action set),
        # so the line loop built after it stacks the same history
        C.set_policy_interface(d.get("obs_history", 1), d.get("action_set", "full"))
        assert d["obs_names"] == C.obs_names() and d["action_names"] == C.action_names()
        self.squash = d.get("squash", "clip")     # actors before 2026-12-15 evening: clipped Gaussian

    def __call__(self, obs) -> np.ndarray:
        x = np.clip((np.asarray(obs, float) - self.mean) / self.std, -self.clip, self.clip)
        for W, b in self.layers[:-1]:
            x = np.tanh(W @ x + b)
        W, b = self.layers[-1]
        u = W @ x + b
        if self.squash == "logistic":             # mean of u, mapped like the env (acrl/env.py)
            return 2.0 / (1.0 + np.exp(-np.clip(u, -30.0, 30.0))) - 1.0
        return np.clip(u, -1.0, 1.0)


class HoldPolicy:
    def __call__(self, obs) -> np.ndarray:
        return np.zeros(len(C.ACTION_NAMES))


TWIN_CRITICAL_GAIN = {"AC240": 45.0, "AC160": 50.0,
                      # 17 Dec: AC55 scanned 59 lines at twin gain 59.5 without ringing (P4 live case 5, stiff/soft
                      # 1 um), so its ringing gain is above that; 60 is a lower bound. It only sets the cap
                      # (half of it, 30) and arms the ringing reflex from gain 15.
                      "AC55": 60.0}

KI_PER_TWIN_GAIN = 1000.0            # our simulator's Ki (1/s) per twin gain unit (AC240 match)

STIFF_K = 50.0                     # N/m; AC55 = 85, AC160 = 26, AC240 = 3.4 (same as train_ppo)
STIFF_START = {                    # AC55 rule (Kiru 2026-12-15)
    1: {"setpoint": 0.8, "A0_nm": 1.0, "rate": 0.5},
    2: {"setpoint": 0.8, "A0_nm": 1.0, "rate": 0.5},
    3: {"setpoint": 0.9, "A0_nm": 1.0, "rate": 1.0},   # + drive ON resonance (STIFF_P3_TUNE_PERCENT)
    # 2026-12-16: was 5 nm. Twin 2026-12-15: AC55 at 5 nm peaked 26-69 nN (P3 image void at 10 nN);
    # at ~1 nm, TipCheck, 2 Hz, gain 30: 2.5-6 nN (its 1-2 uN "line-start spikes" = the pixel-0
    # transient now ignored by the reflexes). Setpoint 0.9 to favour the attractive branch; NOT yet
    # checked on the twin whether 1 nm on resonance reads attractive (phase > 90 deg).
}
# Twin 2026-12-15: AC55 never shows phase > 90 deg (the twin's attractive flag) with the drive 5 % below
# resonance; on resonance it is 65-100 % attractive at 5-20 nm, setpoint 0.9 (MaxForce median 3-9 nN,
# but peaks 26-69 nN: the 10 nN cap is probably out of reach for AC55 in problem 3).
STIFF_P3_TUNE_PERCENT = 0.0
SOFT_K = 10.0                      # N/m: AC240 class (3.4)
SOFT_START = {                     # Kiru 2026-12-15: problem 2 on soft levers. Twin: the grid start (25 nm,
    2: {"setpoint": 0.4, "A0_nm": 55.0, "rate": 0.5},   # setpoint 0.6) was 0 % repulsive on AC240; 54.5 nm,
}                                  # setpoint 0.4 was 69 % (stiff/soft) and 99 % (TipCheck) repulsive
MID_START = {                      # AC160 class (SOFT_K <= k < STIFF_K), problems 1 and 3 (2026-12-16, Kiru: "do the fixes")
    1: {"setpoint": 0.85, "A0_nm": 3.0, "rate": 1.0},   # 17 Dec twin, TipCheck 2 um: 5 nm peaked 10.2-10.3 nN
    3: {"setpoint": 0.85, "A0_nm": 5.0, "rate": 2.0},   # (pixel 0 excluded) in 2 of 3 tests, 3 nm 5-6 nN
}   # Twin 2026-12-16, AC160 TipCheck 1 um 64x16: 20 nm (v5 grid start) gave 10-21 nN on most lines even at
    # setpoint 0.98, 0.25 Hz; 5 nm, setpoint 0.85, 2 Hz, gain 20 gave 6.4-9.2 nN (pixel 0 excluded), 66-84 %
    # attractive. v5 under-predicts AC160 force (HANDOFF gap 3), so no PPO for this class in P1/P3.
DEFAULT_CRIT_GAIN = 45.0           # twin gain where ringing starts, for probes not measured yet
# 17 Dec (evening): a twin gain held in time. On the twin the height loop's lag is a time, and lag x gain is a
# constant of the lever (P4 live logs: 5.1 ms AC240, 4.1 ms AC160, 8.6 ms AC55), so the gain that tracks does
# not depend on the scan rate. The gain-per-pixel start gives twin gain 10.24 x line rate: 10.2 for AC160 in P1,
# and 5.1 for AC55 once the emergency rule has halved the rate (stored P3 run on AC55: Ki 5120 on every line,
# 21 % of pixels repulsive on every line, regime and detach reflexes firing on all 32 lines). Halving the rate
# also halved the gain, so slowing down bought no tracking at all.
# For these lever classes and problems the start names a twin gain, and slowing down keeps it. Every value has
# already been scanned quietly on the twin at the same amplitude and setpoint: AC160 at 5 nm, setpoint 0.85:
# gain 20 (16 Dec) and 25 (P3, 17 Dec); AC55 at ~1 nm: gain 30 at 2 Hz on TipCheck (15 Dec); AC240 P3: 22.5
# (17 Dec). AC55 keeps the lower 20 in P1, where one pixel over 10 nN voids the image. AC240 in P1 is not
# listed: its PPO actor was trained with the gain-per-pixel rule.
# EUREKA_GAIN_RULE=gpp in the environment restores the old rule everywhere.
HOLD_TWIN_GAIN = {("AC160", 1): 20.0, ("AC160", 3): 25.0, ("AC55", 1): 20.0, ("AC55", 3): 30.0, ("AC240", 3): 22.5}
HOLD_KI = None                     # this run only: Ki (1/s, our units) held in time, or None (gain per pixel)


def hold_gain_for(task: int, k_lever: float):
    """Twin gain held in time for this run (sets C.HOLD_KI), or None for the gain-per-pixel rule."""
    C.HOLD_KI = None
    if os.environ.get("EUREKA_GAIN_RULE", "").strip().lower() == "gpp":
        return None
    cls = "AC240" if k_lever < SOFT_K else ("AC160" if k_lever < STIFF_K else "AC55")
    g = HOLD_TWIN_GAIN.get((cls, int(task)))
    if g:
        C.HOLD_KI = float(g) * KI_PER_TWIN_GAIN
    return g
QUIET_RINGING_NM = 0.02            # noise floor of the ringing metric on a FLAT sample (twin noise ~pm/pixel)
# Twin 2026-12-16: on TipCheck the metric is 0.24-0.57 nm with the gain held at 0.44 x critical (no ringing),
# so a fixed 0.02 nm floor (threshold 0.2 nm) fired the ringing reflex on every line and cut the gain 16x.
# The run now takes the floor from the settling line (line 0, start gain), never below QUIET_RINGING_NM.


def fixed_rule(task: int, stiff: bool, mid: bool, soft: bool):
    """(start, note) of the fixed per-lever-class rules, or None. Sets the A0 range for this run."""
    if stiff and STIFF_START.get(task) is not None:
        C.A0_NM = (min(C.A0_NM[0], STIFF_START[task]["A0_nm"]), C.A0_NM[1])   # this run only
        return dict(STIFF_START[task]), f"stiff lever (AC55 class): fixed rule {STIFF_START[task]} + reflexes"
    if mid and MID_START.get(task) is not None:
        C.A0_NM = (MID_START[task]["A0_nm"], MID_START[task]["A0_nm"])         # this run only: A0 held
        return dict(MID_START[task]), f"mid lever (AC160 class): fixed rule {MID_START[task]} + reflexes"
    if soft and SOFT_START.get(task) is not None:
        C.A0_NM = (C.A0_NM[0], max(C.A0_NM[1], SOFT_START[task]["A0_nm"]))      # this run only
        return dict(SOFT_START[task]), f"soft lever (AC240 class): fixed rule {SOFT_START[task]} + reflexes"
    return None

