#!/usr/bin/env python3
"""
p2_bandit.py - Challenge 3.1, Problem 2: stable repulsive mode at the lowest force.

WHAT IT DOES
  1. SEARCH  a short practice scan, one setting per line. A learning model picks each next setting.
  2. CONFIRM a fresh 8-line scan. Check both directions of every line including the landing.
             If no setting passes, record no_confirmed_setting and skip the final image.
  3. SCAN    the real image with FIXED settings. Changing settings inside an image can cause a one-pixel
             force spike, so nothing is changed unless the tip really leaves repulsive mode.

THE LEARNING PART: a contextual bandit (one-step reinforcement learning)
  context = the probe, and the lines measured on this sample so far
  action  = tap size (free amplitude, nm) and setpoint ratio (setpoint / free amplitude)
  reward  = first: every pixel repulsive. Then: the lowest peak force. A line that loses pixels scores below every
            line that holds, and worse the more it loses; a pixel with NEGATIVE MaxForce counts 4 times (training).
  model   = two Gaussian processes (phase margin, peak force), trained on every sample seen with this probe.
            Each new sample gets one hidden number, learned line by line: how hard it must be tapped.

WHAT IT MAY READ (organizers, 16 Dec: MaxForce may be used to train, but a judged controller does not get it)
  collect, fit : read MaxForce. This is the training, and it teaches the force model.
  run          : reads only Height, Amplitude and Phase. "Repulsive" = phase below 90 deg AND the amplitude held at
                 the setpoint (the tip really taps). Force is not measured: the trained model predicts it.
                 It never asks the twin for MaxForce.
  run --check-force : our own check. After the image is finished it reads MaxForce once and prints the true result.
                 It chooses nothing. Leave it out when the run is judged.
                 run --use-force is the old behaviour (measures force while searching): for practice only.

COMMANDS (the key is read from the environment variable AFM_TWIN_KEY, never from a file)
  python p2_bandit.py check                 connect, print settings, scan nothing
  python p2_bandit.py run                   search + confirm + final image on the sample now set in the twin
  python p2_bandit.py collect --tasks 12    measure random samples to grow the training data
  python p2_bandit.py fit                   re-learn the model's length scales from the data file
  add --fake to any command to use the offline stand-in (p2_fake_twin.py)
Needs: numpy, requests, and afm_client.py from https://smartafm.com/static/afm_client.py in this folder.
"""
import argparse, csv, json, math, os, shutil, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "p2_seed_data.csv")      # grows with every search
MODEL = os.path.join(HERE, "p2_model.json")        # length scales learned by `fit`
OUT = os.path.join(HERE, "p2_results")
URL = "https://smartafm.com"
CHANNELS = ["Height", "Amplitude", "Phase", "MaxForce", "MinForce"]     # training
BLIND_CHANNELS = ["Height", "Amplitude", "Phase"]                        # all a judged controller gets

CFG = dict(
    rep_goal=100.0,      # % of pixels that must be repulsive (the share is scored, so every pixel)
    margin_goal=1.0,     # degrees: the 99th-percentile phase must be below 90 - this
    touch_nN=0.1,        # training: a pixel counts as touching above this MaxForce
    touch_amp=0.5,       # run: ... or when the amplitude is nearer the setpoint than this part of the way to free
    blind=False,         # True in `run`: use no MaxForce
    neg_cost=3.0,        # a pixel with NEGATIVE MaxForce costs this much on top of being lost ("heavily penalized")
    skip=0.05,           # part of each line's start that is ignored in the search (settling after a change)
    search_lines=16,     # most lines used by one search
    min_lines=5,         # fewest lines before it may stop early
    min_chance=0.35,     # only try settings with at least this chance of holding
    stop_gain=0.05,      # stop when the expected gain is below this (log2 units; 0.05 is about 3.5 % force)
    confirm_lines=8,     # fresh scan of the winner (8 is the twin's minimum)
    gain=20.0, scan_rate=1.0,
)
# Search range per probe. nm_per_V and the taps come from our own scans on the twin, 15 Dec 2026.
PROBES = {
    "AC240": dict(nm_per_V=54.5,  tap=(40.0, 140.0),  ratio=(0.10, 0.70)),
    "AC160": dict(nm_per_V=39.24, tap=(80.0, 300.0),  ratio=(0.10, 0.70)),
    "AC55":  dict(nm_per_V=13.08, tap=(100.0, 261.0), ratio=(0.05, 0.45)),
}
LIMITS = dict(setpoint_V=(0.01, 5.0), drive_V=(0.001, 2.0))     # ranges allowed by the twin
HYPER = dict(Lt=0.35, Lr=0.25, shared=0.7, s_margin=18.0, s_force=0.3, n_margin=1.5, n_force=0.08, offset=0.4, shift_sd=0.4)


# ---------------------------------------------------------------- 1. reading one scan line
_PREFIX = {"f": 1e-15, "p": 1e-12, "n": 1e-9, "µ": 1e-6, "u": 1e-6, "m": 1e-3, "": 1.0}


def to_si(values, unit, base):
    """Convert to SI. The client should already give SI; this only acts on a unit like 'nN' or 'nm'."""
    v = np.asarray(values, float)
    if isinstance(unit, str) and unit.endswith(base) and len(unit) == len(base) + 1:
        v = v * _PREFIX.get(unit[0], 1.0)
    return v


def taps(A, setpoint_nm, tap_nm):
    """No MaxForce: does the tip really tap? Then the feedback holds the amplitude at the setpoint. A tip that
    has left the surface swings at its free amplitude (the tap size)."""
    if not tap_nm or tap_nm <= setpoint_nm:
        return np.ones(len(A), bool)
    return A < setpoint_nm + CFG["touch_amp"] * (tap_nm - setpoint_nm)


def line_features(line, setpoint_V, nm_per_V, skip=CFG["skip"], tap_nm=None, blind=None):
    """One scan line -> the numbers the learner uses. Trace and retrace count together.
    blind: read only Phase, Amplitude and Height, as a judged controller must (default: CFG['blind'])."""
    blind = CFG["blind"] if blind is None else blind
    units = getattr(line, "units", None) or {}
    force = not blind and "MaxForce" in line.data

    def get(ch, base):
        d = line.data[ch]
        return [to_si(d[k], units.get(ch), base) for k in ("Trace", "Retrace")]

    phase = get("Phase", "deg")
    amp = [1e9 * a for a in get("Amplitude", "m")]
    height = [1e9 * a for a in get("Height", "m")]
    n = len(phase[0])
    k = int(math.ceil(skip * n))
    keep = np.ones(2 * n, bool)
    keep[:k] = False                                     # only the start of the trace
    P, A = np.concatenate(phase), np.concatenate(amp)
    keep &= np.isfinite(P) & np.isfinite(A)
    if force:
        F = np.concatenate([1e9 * a for a in get("MaxForce", "N")])
        keep &= np.isfinite(F)
    if keep.sum() < 10:
        raise ValueError("the scan line holds no usable pixels")
    P, A = P[keep], A[keep]
    rep_blind = (P < 90.0) & taps(A, setpoint_V * nm_per_V, tap_nm)
    out = dict(
        rep=100.0 * rep_blind.mean(), rep_blind=100.0 * rep_blind.mean(), phase99=float(np.percentile(P, 99)),
        tr_nm=float(np.sqrt(np.nanmean((height[0][k:] - height[1][k:]) ** 2))),
        # our own feedback error: the twin compares with the setpoint the image started with
        err_nm=float(np.sqrt(np.nanmean((A - setpoint_V * nm_per_V) ** 2))))
    if force:
        F = F[keep]
        rep = (P < 90.0) & (F > CFG["touch_nN"])         # below 90 deg alone is NOT enough: it must also touch
        top = np.sort(F)[-3:]
        out.update(rep=100.0 * rep.mean(), peak_nN=float(top.mean()), max_nN=float(F.max()), median_nN=float(np.median(F)),
                   neg=100.0 * float((F < 0.0).mean()))              # % of pixels where the largest force is attractive
        if "MinForce" in line.data:
            out["min_nN"] = float(np.concatenate([1e9 * a for a in get("MinForce", "N")])[keep].min())
    return out


def is_good(f):
    return f["rep"] >= CFG["rep_goal"] and f["phase99"] <= 90.0 - CFG["margin_goal"]


def loss(f):
    """How bad a line or image is that does not hold: the % of pixels that are not repulsive, and each pixel with a
    negative MaxForce counted neg_cost times more. MaxForce is not read in a judged run, so there it is the first part
    only. Works on line features (rep, neg) and on image summaries (repulsive_share, negative_force_share)."""
    lost = 100.0 - f["rep" if "rep" in f else "repulsive_share"]
    return lost + CFG["neg_cost"] * f.get("neg", f.get("negative_force_share", 0.0))


def reward(f):
    """Repulsive first, then force. Any good line scores above any bad line, and a bad line scores worse the more
    pixels it loses, negative-force pixels most of all. (Needs a measured force.)"""
    if is_good(f):
        return 10.0 - math.log2(max(f["peak_nN"], 1.0))
    return -5.0 - loss(f) / 10.0


# ---------------------------------------------------------------- 2. the learner
def Phi(z):
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(z, float) / math.sqrt(2.0)))


def pdf(z):
    return np.exp(-0.5 * np.asarray(z) ** 2) / math.sqrt(2.0 * math.pi)


class GP:
    """Gaussian process over x = (log2 tap, ratio): a trend, a part shared by all samples, a part for one sample."""

    def __init__(self, sd, noise, offset, beta0, beta_sd, hyper):
        self.sd, self.noise, self.offset, self.h = sd, noise, offset, hyper
        self.beta0, self.V = np.asarray(beta0, float), np.diag(np.asarray(beta_sd, float) ** 2)

    @staticmethod
    def basis(X):
        return np.column_stack([np.ones(len(X)), X[:, 0], X[:, 1], X[:, 1] ** 2])

    def mean(self, X):
        return self.basis(X) @ self.beta0

    def cov(self, Xa, Xb, same):
        """`same`: 1 where both points are the same sample, else 0 (an array, or one number for all)."""
        d0, d1 = (Xa[:, None, 0] - Xb[None, :, 0]) / self.h["Lt"], (Xa[:, None, 1] - Xb[None, :, 1]) / self.h["Lr"]
        w = self.h["shared"]
        return self.sd ** 2 * np.exp(-0.5 * (d0 ** 2 + d1 ** 2)) * (w + (1 - w) * same) \
            + self.offset ** 2 * same + self.basis(Xa) @ self.V @ self.basis(Xb).T

    def fit(self, X, t, y):
        self.X, self.y = X, y
        if len(X):
            same = (np.asarray(t)[:, None] == np.asarray(t)[None, :]).astype(float)
            K = self.cov(X, X, same) + self.noise ** 2 * np.eye(len(X))
            self.Ki = np.linalg.inv(K)
            r = y - self.mean(X)
            self.a = self.Ki @ r
            self.loglik = float(-0.5 * r @ self.a - 0.5 * np.linalg.slogdet(K)[1])
        else:
            self.loglik = 0.0
        return self

    def from_prior(self, Xq):
        """What the earlier samples say about points of a NEW sample: mean, and the matrix for covariances."""
        if not len(self.X):
            return self.mean(Xq), np.zeros((len(Xq), 0))
        k = self.cov(Xq, self.X, 0.0)
        return self.mean(Xq) + k @ self.a, k

    def new_sample(self, Xg, Xn, yn):
        """Grid mean and sd for the new sample after its own lines (Xn, yn), and how likely those lines were."""
        mg, kg = self.from_prior(Xg)
        var = self.sd ** 2 + self.offset ** 2 + np.einsum("ij,jk,ik->i", self.basis(Xg), self.V, self.basis(Xg))
        if kg.shape[1]:
            var = var - np.einsum("ij,jk,ik->i", kg, self.Ki, kg)
        if not len(Xn):
            return mg, np.sqrt(np.maximum(var, 1e-6)), 0.0
        mn, kn = self.from_prior(Xn)
        Cnn, Cgn = self.cov(Xn, Xn, 1.0), self.cov(Xg, Xn, 1.0)
        if kn.shape[1]:
            Cnn, Cgn = Cnn - kn @ self.Ki @ kn.T, Cgn - kg @ self.Ki @ kn.T
        Cnn = Cnn + self.noise ** 2 * np.eye(len(Xn))
        Ci, r = np.linalg.inv(Cnn), yn - mn
        m = mg + Cgn @ (Ci @ r)
        v = var - np.einsum("ij,jk,ik->i", Cgn, Ci, Cgn)
        return m, np.sqrt(np.maximum(v, 1e-6)), float(-0.5 * r @ Ci @ r - 0.5 * np.linalg.slogdet(Cnn)[1])


SHIFTS = np.round(np.arange(-1.2, 1.21, 0.1), 2)     # log2 units: +1 means this sample needs twice the tap


class Bandit:
    """suggest() -> (tap nm, ratio);  observe(tap, ratio, features);  best() -> the best good setting.

    The hidden context of a sample is one number, its `shift`: how much harder than usual it must be tapped before
    it turns repulsive. Each line measured here sharpens the belief about it."""

    def __init__(self, probe, prior_rows, hyper=None, nm_per_V=None, volts_per_drive=10.0, blind=None):
        self.probe, self.h = probe, dict(HYPER, **(hyper or {}))
        self.blind = CFG["blind"] if blind is None else blind     # blind: the force of a new sample is never measured
        self.nm_per_V = nm_per_V or PROBES[probe]["nm_per_V"]
        self.vpd = volts_per_drive
        self.obs, self.banned = [], []
        self.confirmations = []   # fresh-landing reports for this search, in attempt order
        lo, hi = PROBES[probe]["tap"]
        self.ref = math.sqrt(lo * hi)
        T, R = np.meshgrid(np.geomspace(lo, hi, 26), np.round(np.arange(PROBES[probe]["ratio"][0], PROBES[probe]["ratio"][1] + 0.01, 0.05), 3), indexing="ij")
        g = np.column_stack([T.ravel(), R.ravel()])
        A0 = g[:, 0] / self.nm_per_V
        ok = (A0 * g[:, 1] >= LIMITS["setpoint_V"][0]) & (A0 * g[:, 1] <= LIMITS["setpoint_V"][1]) \
            & (A0 / self.vpd <= LIMITS["drive_V"][1] + 1e-9) & (A0 / self.vpd >= LIMITS["drive_V"][0])
        self.grid = g[ok]
        self.Xg = self._x(self.grid[:, 0], self.grid[:, 1])
        h = self.h
        self.gm = GP(h["s_margin"], h["n_margin"], 0.0, (0, 50, 0, 0), (25, 25, 40, 40), h)     # bigger tap: more margin
        self.gf = GP(h["s_force"], h["n_force"], h["offset"], (7.2, 1, 0.5, 0), (2, 0.5, 1, 1), h)   # ... and more force
        rows = [r for r in prior_rows if r["probe"] == probe][-300:]
        self.t = np.array([r["task"] for r in rows], dtype=object)
        self.shift = {k: 0.0 for k in dict.fromkeys(self.t)}
        self.Xp, self.ym = self._x([r["tap_nm"] for r in rows], [r["ratio"] for r in rows]), np.array([self._margin(r) for r in rows])
        self._align()
        use = np.array([r["rep"] >= 90.0 for r in rows], bool)
        self.gf.fit(self.Xp[use], self.t[use], np.array([self._force(r) for r, u in zip(rows, use) if u]))

    def _x(self, tap, ratio):
        return np.column_stack([np.log2(np.asarray(tap, float) / self.ref), np.asarray(ratio, float)])

    @staticmethod
    def _margin(r):
        return float(np.clip(90.0 - r["phase99"], -40, 40)) if r["rep"] > 0 or r["phase99"] > 90 else -40.0

    @staticmethod
    def _force(r):
        return math.log2(max(r["peak_nN"], 1.0))

    def predict_force(self, tap, ratio):
        """log2 of the peak force (nN) that the earlier samples lead us to expect at this setting. At one setpoint a
        softer tap never presses harder, so the model's small bumps from one tap size to the next are ironed out:
        the answer is the lowest prediction among this tap and every harder one."""
        harder = np.unique(np.round(self.grid[self.grid[:, 0] > tap * 1.001, 0], 6))
        return float(self.gf.from_prior(self._x(np.concatenate([[tap], harder]), np.full(len(harder) + 1, ratio)))[0].min())

    def force_of(self, o):
        """log2 peak force of a measured line: the measurement if there is one, else the model's prediction."""
        return self._force(o) if "peak_nN" in o and not self.blind else self.predict_force(o["tap_nm"], o["ratio"])

    def _align(self):
        """Give every earlier sample its own shift, so that their patterns lie on top of each other."""
        def X():
            return self.Xp - np.column_stack([[self.shift[k] for k in self.t], np.zeros(len(self.t))]) if len(self.t) else self.Xp
        names = list(self.shift)
        for _ in range(2 if len(names) > 1 else 0):
            for k in names:
                i, score = self.t == k, []
                self.gm.fit(X()[~i], self.t[~i], self.ym[~i])
                for s in SHIFTS:
                    L = self.gm.new_sample(self.Xg[:1], self.Xp[i] - [s, 0], self.ym[i])[2]
                    score.append(L - 0.5 * (s / self.h["shift_sd"]) ** 2)
                self.shift[k] = float(SHIFTS[int(np.argmax(score))])
            mid = float(np.mean(list(self.shift.values())))
            self.shift = {k: v - mid for k, v in self.shift.items()}
        self.gm.fit(X(), self.t, self.ym)

    def loglik(self):
        return self.gm.loglik + self.gf.loglik

    def beliefs(self):
        """For each possible shift: its weight, and the margin's mean and sd on the grid. Plus the force model."""
        Xn = self._x([o["tap_nm"] for o in self.obs], [o["ratio"] for o in self.obs]) if self.obs else np.zeros((0, 2))
        ym = np.array([self._margin(o) for o in self.obs])
        logw, out = [], []
        for s in SHIFTS:
            m, sd, L = self.gm.new_sample(self.Xg - [s, 0], Xn - [s, 0], ym)
            logw.append(L - 0.5 * (s / self.h["shift_sd"]) ** 2)
            out.append((m, np.hypot(sd, self.h["n_margin"])))
        w = np.exp(np.array(logw) - max(logw))
        use = np.array([o["rep"] >= 90.0 and "peak_nN" in o and not self.blind for o in self.obs], bool)
        f = self.gf.new_sample(self.Xg, Xn[use], np.array([self._force(o) for o, u in zip(self.obs, use) if u]))
        self.weights = w / w.sum()
        self.p_hold = sum(q * Phi((m - CFG["margin_goal"]) / sd) for q, (m, sd) in zip(self.weights, out))
        self.mu_f, self.sd_f = f[0], f[1]
        return self.p_hold, self.mu_f, self.sd_f

    def suggest(self):
        p, mu, sd = self.beliefs()
        free = np.ones(len(self.grid), bool)
        for o in self.obs + self.banned:                         # never repeat a setting
            free &= ~((np.abs(self.grid[:, 0] / o["tap_nm"] - 1) < 0.02) & (np.abs(self.grid[:, 1] - o["ratio"]) < 0.02))
        good = [o for o in self.obs if is_good(o)]
        if not good:                                             # nothing works yet: the least force among likely settings
            likely = free & (p >= 0.8)
            i = np.flatnonzero(likely)[np.argmin(mu[likely])] if likely.any() else np.flatnonzero(free)[np.argmax(p[free])]
            self.expected_gain = float("inf")
        else:                                                    # then look for less force: expected gain x chance it holds
            b = min(self.force_of(o) for o in good)
            if self.blind:                                       # no force is measured, so there is none to learn here:
                gain = p * np.maximum(b - mu, 0.0)               # the predicted saving x the chance it holds
            else:
                z = (b - mu) / sd
                gain = p * sd * (z * Phi(z) + pdf(z))
            gain[~free | (p < CFG["min_chance"])] = -1.0          # no long shots: they cost lines and lose the surface
            i = int(np.argmax(gain))
            self.expected_gain = float(gain[i])
            if self.blind and self.expected_gain < CFG["stop_gain"]:
                j = self._step_down(free, mu)                    # before stopping: is the winner really at the edge?
                if j is not None:
                    i, self.expected_gain = j, float("inf")
        return float(self.grid[i, 0]), float(self.grid[i, 1])

    def _step_down(self, free, mu):
        """Without a measured force the best setting is the gentlest one that still holds, so walk to that edge:
        an untried neighbour of the winner (one tap step softer, or one setpoint step either way) that the model
        expects to press less. One line each; a neighbour that fails is remembered and not tried again."""
        w = self.best()
        tapsu = np.unique(np.round(self.grid[:, 0], 6))
        k = int(np.argmin(np.abs(tapsu - w["tap_nm"])))
        same_tap = np.abs(self.grid[:, 0] / w["tap_nm"] - 1) < 0.02
        if k > 0:                                                # a softer tap at the same setpoint presses less: always try it,
            softer = free & (np.abs(self.grid[:, 0] / tapsu[k - 1] - 1) < 0.02) & (np.abs(self.grid[:, 1] - w["ratio"]) < 0.01)
            if softer.any():                                     # whatever the model's (not perfectly smooth) force says
                return int(np.flatnonzero(softer)[0])
        near = same_tap & (np.abs(np.abs(self.grid[:, 1] - w["ratio"]) - 0.05) < 0.01) & free & (mu < self.force_of(w) - 0.01)
        return int(np.flatnonzero(near)[np.argmin(mu[near])]) if near.any() else None

    def observe(self, tap, ratio, feats):
        self.obs.append(dict(probe=self.probe, tap_nm=float(tap), ratio=float(ratio), **feats))

    def ban(self, tap, ratio):
        """A fresh landing did not hold here: count it, and the softer taps at this setpoint, as failed."""
        self.banned.append(dict(tap_nm=tap, ratio=ratio))
        for o in self.obs:
            if o["tap_nm"] <= tap * 1.02 and abs(o["ratio"] - ratio) < 0.02:
                o.update(rep=min(o["rep"], 50.0), phase99=max(o["phase99"], 95.0))

    def harder(self, tap):
        """The least force among settings that very likely hold, with a clearly bigger tap."""
        p, mu, _ = self.beliefs()
        i = np.flatnonzero(self.grid[:, 0] >= tap * 1.08)
        if not len(i):
            return None
        j = i[np.argmin(mu[i] + 8.0 * np.maximum(0.95 - p[i], 0.0))]
        return float(self.grid[j, 0]), float(self.grid[j, 1])

    def best(self):
        good = [o for o in self.obs if is_good(o)]
        if self.blind:                                           # equal predictions: the softer tap is the gentler one
            return min(good, key=lambda o: (round(self.force_of(o), 3), o["tap_nm"])) if good else None
        return min(good, key=self.force_of) if good else None

    def done(self):
        return len(self.obs) >= CFG["min_lines"] and self.best() is not None and self.expected_gain < CFG["stop_gain"]


# ---------------------------------------------------------------- 3. the microscope
class Microscope:
    """Turns (tap, ratio) into the twin's volts, and reads scan lines."""

    def __init__(self, twin):
        self.twin = twin
        s = twin.settings()
        self.probe = s["params"]["probe"]
        self.points = int(s["scan"]["points"])
        self.nm_per_V = PROBES[self.probe]["nm_per_V"]
        self.vpd = 10.0

    def tune(self):
        """Drive exactly on resonance: only then is the free phase 90 deg, and 'below 90' means repulsive."""
        self.twin.set(tune=dict(t_percent=0.0, t_target=1.0), scan=dict(phase_offset=0.0))
        self.twin.tune(auto=True)
        drive = float(self.twin.settings()["scan"]["drive_amp"])
        self.vpd = 1.0 / drive                                   # volts of amplitude per volt of drive
        return self.vpd

    def volts(self, tap, ratio):
        a0 = tap / self.nm_per_V
        return dict(drive_amp=float(a0 / self.vpd), setpoint_ac=float(a0 * ratio))

    def open(self, tap, ratio, lines, hold, **extra):
        scan = dict(mode="AC Mode", lines=int(lines), gain=CFG["gain"], scan_rate=CFG["scan_rate"])
        scan.update(extra)
        scan.update(self.volts(tap, ratio))
        last = getattr(self.twin, "_p2_last_run", None)          # our own last scan, if a dropped connection left it running
        try:
            if last is not None and last.status in RUNNING:
                halt(last)
        except RuntimeError:                                     # that scan is already deleted
            pass
        self.twin._p2_last_run = self.twin.image(hold=hold, **scan)
        return self.twin._p2_last_run


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def describe(tap, ratio, f, bandit=None):
    head = f"tap {tap:5.1f} nm, setpoint {ratio:.2f} | repulsive {f['rep']:5.1f} % | "
    if "peak_nN" in f:
        return head + f"peak {f['peak_nN']:6.1f} nN | phase99 {f['phase99']:5.1f} | reward {reward(f):+.2f}"
    guess = f"predicted {2.0 ** bandit.predict_force(tap, ratio):6.1f} nN | " if bandit is not None else ""
    return head + guess + f"phase99 {f['phase99']:5.1f} | {'holds' if is_good(f) else 'fails'}"


def channels():
    return BLIND_CHANNELS if CFG["blind"] else CHANNELS


# ---------------------------------------------------------------- 4. search, confirm, scan
RUNNING = ("queued", "running")


def go_on(run, **kw):
    """Ask for the next line. After the last line the server may refuse; that only matters if the run still runs."""
    try:
        run.next(**kw)
    except RuntimeError:                                         # afm_client.TwinError is a RuntimeError
        if run.status in RUNNING:
            raise


def halt(run):
    try:
        run.stop()
    except RuntimeError:
        if run.status in RUNNING:
            raise
    run.wait()


def search(mic, bandit, budget):
    """One held image; each line is one try. Returns the number of lines used."""
    tap, ratio = bandit.suggest()
    run = mic.open(tap, ratio, max(8, budget), hold=True)
    used = 0
    try:
        for line in run.lines(channels=channels()):
            f = line_features(line, mic.volts(tap, ratio)["setpoint_ac"], mic.nm_per_V, tap_nm=tap)
            bandit.observe(tap, ratio, f)
            used += 1
            log(f"  try {used:2d}: " + describe(tap, ratio, f, bandit))
            tap, ratio = bandit.suggest()
            if used >= budget or bandit.done():
                break
            go_on(run, scan=mic.volts(tap, ratio))
    finally:
        halt(run)
    return used, run


def fixed_scan(mic, tap, ratio, lines, guard=None, **extra):
    """An image with fixed settings. `guard(line_features)` may return a new (tap, ratio)."""
    run = mic.open(tap, ratio, lines, hold=guard is not None, **extra)
    rows, full = [], []
    for line in run.lines(channels=channels()):
        sp = mic.volts(tap, ratio)["setpoint_ac"]
        rows.append(dict(line=int(line.number), tap_nm=tap, ratio=ratio, **line_features(line, sp, mic.nm_per_V, tap_nm=tap)))
        full.append(line_features(line, sp, mic.nm_per_V, skip=0.0, tap_nm=tap))   # every pixel, as a judge would count
        if guard is not None:
            new = guard(rows)
            if new:
                tap, ratio = new
                go_on(run, scan=mic.volts(tap, ratio))
            else:
                go_on(run)                                       # also after the last line, so the run can end
    run.wait()
    return run, rows, scan_summary(full, rows)


def scan_summary(full, rows=None):
    """Full-pixel statistics. Only final imaging also has cropped recovery rows."""
    s = dict(repulsive_share=float(np.mean([f["rep"] for f in full])), landing_line_repulsive=float(full[0]["rep"]),
             worst_line_repulsive=float(min(f["rep"] for f in full)))
    if all("max_nN" in f for f in full):                         # only when MaxForce was read (training, --use-force)
        s.update(max_force_nN=float(max(f["max_nN"] for f in full)),
                 landing_line_max_nN=float(full[0]["max_nN"]),
                 typical_force_nN=float(np.median([f["median_nN"] for f in full])),
                 negative_force_share=float(np.mean([f["neg"] for f in full])),
                 min_force_nN=float(min(f.get("min_nN", float("nan")) for f in full)))
        if rows is not None:
            s["max_force_without_line_starts_nN"] = float(max(r["max_nN"] for r in rows))
    s.update(trace_retrace_nm=float(np.mean([f["tr_nm"] for f in full])), feedback_error_nm=float(np.mean([f["err_nm"] for f in full])))
    return s


def confirm_landing(mic, tap, ratio):
    """Require a complete fresh landing. Never use the cropped search/guard rows here."""
    expected = CFG["confirm_lines"]
    run = mic.open(tap, ratio, expected, hold=False)
    lines = list(run.lines(channels=channels()))
    status = run.wait().get("status")
    report = dict(run_id=run.id, tap_nm=tap, ratio=ratio, lines=len(lines), passed=False)
    if status not in ("done", "finished", "complete", "completed", "success", "succeeded"):
        report["reason"] = f"confirmation ended with status {status!r}"
    elif (len(lines) != expected or [line.number for line in lines] != list(range(expected))
          or len({line.line for line in lines}) != expected):
        report["reason"] = f"expected {expected} distinct, consecutive confirmation lines"
    else:
        sp = mic.volts(tap, ratio)["setpoint_ac"]
        required = BLIND_CHANNELS if CFG["blind"] else BLIND_CHANNELS + ["MaxForce"]
        full = []
        for line in lines:
            # line_features normally drops invalid values. Here a missing pixel must fail.
            for name in required:
                for direction in ("Trace", "Retrace"):
                    values = line.data.get(name, {}).get(direction)
                    if (values is None or np.shape(values) != (mic.points,)
                            or not np.isfinite(values).all()):
                        report["reason"] = f"line {line.number}: missing or invalid {name} {direction}"
                        return run, report
            full.append(line_features(line, sp, mic.nm_per_V, skip=0.0, tap_nm=tap))
        report.update(scan_summary(full))
        report["worst_phase99"] = float(max(f["phase99"] for f in full))
        report["failed_lines"] = [i for i, f in enumerate(full) if not is_good(f)]
        report["passed"] = not report["failed_lines"]
        if not report["passed"]:
            report["reason"] = f"repulsion or phase margin failed on lines {report['failed_lines']}"
    return run, report


def true_result(run):
    """OUR OWN CHECK, after the image is finished: what MaxForce says. It never chooses a setting. Returns None when
    the channel cannot be read (as for a judged controller)."""
    try:
        F = np.array([1e9 * run.image("MaxForce", d) for d in ("Trace", "Retrace")])
        P = np.array([run.image("Phase", d) for d in ("Trace", "Retrace")])
    except (RuntimeError, OSError, ValueError, KeyError):
        return None
    ok = np.isfinite(F) & np.isfinite(P)
    if not ok.any():
        return None
    rest = ok.copy()
    rest[:, :, 0] = False                                        # the organizers leave out the first point of a line
    return dict(true_repulsive_share=float(100.0 * ((P < 90.0) & (F > CFG["touch_nN"]))[ok].mean()),
                true_max_force_nN=float(F[ok].max()), true_max_force_without_first_point_nN=float(F[rest].max()),
                true_typical_force_nN=float(np.median(F[ok])), pixels_with_negative_max_force=int((F[ok] < 0).sum()))


def recovery_candidate(b, normal):
    """Use the final confirmation slot to escape repeated, well-measured failures.

    This proposes a practice setting only. Never accepts a failed landing.
    """
    reports = b.confirmations
    if not b.obs or len(reports) < 2 or any(r.get("passed") or not r.get("failed_lines") for r in reports):
        return normal
    persistent = [r for r in reports if len(r["failed_lines"]) == CFG["confirm_lines"]]
    transient = [r for r in reports if r["failed_lines"] == [0]]
    if not persistent:
        return normal
    last = persistent[-1]
    tap, ratio = last["tap_nm"], last["ratio"]
    if transient and len(reports) == len(persistent)+len(transient):
        # A different ratio failed on landing but held for the remaining lines.
        # Take one grid step toward that ratio, staying inside the observed interval.
        other = transient[-1]["ratio"]
        choices = [(float(t),float(r)) for t,r in b.grid
                   if abs(t-tap) < 1e-6 and min(ratio,other) < r < max(ratio,other)]
        if not choices:
            return normal
        trial = min(choices, key=lambda pair: abs(pair[1]-ratio))
        reason = "between persistent and landing-only failures"
    elif len(persistent) >= 3 and all(abs(r["ratio"]-ratio)<0.02 for r in persistent):
        # Repeated losses at one ratio. Prefer a measured alternative with more
        # phase headroom. Never increase the amplitude from the last attempt.
        if normal and abs(normal["ratio"]-ratio) >= 0.02:
            return normal
        options = [o for o in b.obs if is_good(o) and abs(o["ratio"]-ratio)>=0.02
                   and (normal is None or o["phase99"] + 2.0 <= normal["phase99"])]
        if not options:
            return normal
        alt = min(options, key=lambda o: (o["phase99"], b.force_of(o)))
        trial = (min(tap,alt["tap_nm"]), alt["ratio"])
        reason = "different measured ratio after repeated losses"
    else:
        return normal
    t,r = trial
    # Stay within the largest predicted force already explored on this sample.
    # If needed, reduce the tap by one grid step or abandon the proposal.
    past = [b.predict_force(o["tap_nm"],o["ratio"]) for o in b.obs]
    initial = b.predict_force(t,r)
    if not all(math.isfinite(z) for z in [*past, initial]):
        return normal
    ceiling = max(past)
    if initial > ceiling + 1e-9:
        lower = [float(x) for x,y in b.grid if abs(y-r)<1e-8 and x<t-1e-6]
        if not lower or max(lower) < min(o["tap_nm"] for o in b.obs):
            return normal
        t = max(lower)
    if not np.any(np.isclose(b.grid[:,0],t,rtol=0,atol=1e-6) & np.isclose(b.grid[:,1],r,rtol=0,atol=1e-8)):
        return normal
    if any(abs(r-x["ratio"]) < 0.02 and t <= 1.02*x["tap_nm"] for x in b.banned):
        return normal
    if any(abs(r-o["ratio"]) < 0.02 and abs(t/o["tap_nm"]-1)<0.02 and not is_good(o) for o in b.obs):
        return normal
    # This is a relative model bound, not a calibrated physical force guarantee.
    predicted = b.predict_force(t,r)
    if not math.isfinite(predicted) or predicted > ceiling + 1e-9:
        return normal
    return dict(probe=b.probe,tap_nm=t,ratio=r,recovery=reason,predicted_peak_nN=2**predicted)


def find_setting(mic, prior, hyper, budget=None):
    """Search, then prove the winner with a fresh landing. Returns (setting or None, bandit, lines used, runs)."""
    budget = budget or CFG["search_lines"]
    b = Bandit(mic.probe, prior, hyper, mic.nm_per_V, mic.vpd)
    used, run = search(mic, b, budget)
    runs = [run]
    for attempt in range(4):
        w = b.best()
        if attempt == 3:
            w = recovery_candidate(b, w)
        if w is None:
            if attempt == 3:
                break
            log("  nothing held yet: searching a little more")
            n, run = search(mic, b, 8)
            used += n
            runs.append(run)
            continue
        log(f"  confirming with a fresh landing: tap {w['tap_nm']:.1f} nm, setpoint {w['ratio']:.2f}")
        run, report = confirm_landing(mic, w["tap_nm"], w["ratio"])
        if w.get("recovery"):
            report["recovery"] = w["recovery"]
            report["predicted_peak_nN"] = w["predicted_peak_nN"]
        used += report["lines"]
        runs.append(run)
        b.confirmations.append(report)
        if report["passed"]:
            log(f"  confirmed all {report['lines']} lines, worst line {report['worst_line_repulsive']:.2f}% repulsive")
            return dict(w, **{"confirm_" + k: v for k, v in report.items()}), b, used, runs
        log(f"  rejected fresh landing: {report['reason']}")
        b.ban(w["tap_nm"], w["ratio"])
    return None, b, used, runs


def final_image(mic, b, setting, lines, **extra):
    """The scored image. Settings change only after two lines in a row have lost repulsive mode."""
    last = b.confirmations[-1] if b.confirmations else None
    if (not setting or not last or not last["passed"] or setting.get("confirm_run_id") != last["run_id"]
            or setting.get("tap_nm") != last["tap_nm"] or setting.get("ratio") != last["ratio"]):
        raise ValueError("Final imaging requires the setting that passed the fresh landing")
    state = dict(changes=0, since=0, at=(setting["tap_nm"], setting["ratio"]))

    def guard(rows):
        state["since"] += 1
        if state["since"] >= 3 and state["changes"] < 5 and all(r["rep"] < 97.0 for r in rows[-2:]):
            new = b.harder(state["at"][0])
            if new:
                log(f"  line {rows[-1]['line']}: only {rows[-1]['rep']:.1f} % repulsive, tapping harder: {new[0]:.1f} nm, {new[1]:.2f}")
                state.update(changes=state["changes"] + 1, since=0, at=new)
                return new
        return None

    run, rows, s = fixed_scan(mic, setting["tap_nm"], setting["ratio"], lines, guard=guard, **extra)
    s["setting_changes"] = state["changes"]
    return run, rows, s


# ---------------------------------------------------------------- 5. data and model files
FIELDS = ["task", "probe", "tap_nm", "ratio", "rep", "phase99", "peak_nN", "max_nN", "median_nN", "min_nN", "tr_nm", "err_nm"]


def load_data(path=None):
    path = path or DATA
    if not os.path.exists(path):
        log(f"no data file {path}: the learner starts from its physics trend only")
        return []
    with open(path, newline="") as fh:
        raw = [dict(task=r["task"], probe=r["probe"], **{k: float(r[k]) for k in FIELDS[2:]}) for r in csv.DictReader(fh)]
    groups = {}                                                  # repeated lines at one setting -> their average
    for r in raw:
        groups.setdefault((r["task"], r["probe"], round(r["tap_nm"], 1), round(r["ratio"], 3)), []).append(r)
    return [dict(task=k[0], probe=k[1], **{f: float(np.mean([r[f] for r in g])) for f in FIELDS[2:]}) for k, g in groups.items()]


def append_data(bandit, task, path=None):
    path = path or DATA
    new = not os.path.exists(path)
    cols = FIELDS
    if not new:
        with open(path, newline="") as fh:
            cols = next(csv.reader(fh))
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore", restval="")
        if new:
            w.writeheader()
        for o in bandit.obs:
            w.writerow(dict(o, task=task))


def load_hyper():
    if os.path.exists(MODEL):
        with open(MODEL) as fh:
            return json.load(fh)["hyper"]
    return dict(HYPER)


def fit_hyper(rows, tries=300, seed=0):
    """Pick the length scales that make the measured data most likely (all probes together)."""
    rng = np.random.default_rng(seed)

    def score(h):
        total = 0.0
        for p in PROBES:
            if sum(r["probe"] == p for r in rows) >= 6:
                total += Bandit(p, rows, h).loglik()
        return total

    best, top = dict(HYPER), score(HYPER)
    for _ in range(tries):
        h = dict(best if rng.random() < 0.7 else HYPER)
        for k, lo, hi in (("Lt", 0.12, 1.0), ("Lr", 0.1, 0.8), ("s_margin", 6, 40), ("s_force", 0.1, 1.0),
                          ("n_margin", 0.5, 8), ("n_force", 0.03, 0.4), ("offset", 0.1, 1.0)):
            h[k] = float(np.clip(h[k] * math.exp(0.3 * rng.normal()), lo, hi))
        h["shared"] = float(np.clip(h["shared"] + 0.15 * rng.normal(), 0.2, 0.95))
        s = score(h)
        if s > top:
            best, top = h, s
    return best, top


# ---------------------------------------------------------------- 6. commands
def use_fake_files():
    """Made-up lines must never reach the real training data: --fake works on copies of its own."""
    global DATA, MODEL, OUT
    real = DATA
    DATA, MODEL, OUT = (os.path.join(HERE, n) for n in ("p2_fake_data.csv", "p2_fake_model.json", "p2_fake_results"))
    if os.path.exists(real) and os.path.abspath(real) != os.path.abspath(DATA):
        shutil.copy(real, DATA)


def connect(args):
    if args.fake:
        from p2_fake_twin import FakeTwin
        use_fake_files()
        return FakeTwin(seed=args.seed)
    key = os.environ.get("AFM_TWIN_KEY", "")
    if not key:
        sys.exit("Set your API key first.  Windows PowerShell:  $env:AFM_TWIN_KEY = \"afm_...\"")
    try:
        from afm_client import Twin
    except ImportError:
        sys.exit("afm_client.py is missing. Save https://smartafm.com/static/afm_client.py into this folder.")
    return Twin(URL, key=key)


def save_json(name, obj):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
    return path


def clean(args, runs):
    """Server space is limited. Deletes only the practice scans that this script has just made."""
    if args.clean:
        for r in runs:
            r.delete()


def cmd_check(twin, args):
    s = twin.settings()
    p = s["params"]
    log("connected. Nothing was changed or scanned.")
    for k in ("probe", "profile", "k", "f0", "Q"):
        print(f"  {k}: {p.get(k)}")
    for k in ("scan_size", "points", "lines", "scan_rate", "drive_amp", "setpoint_ac"):
        print(f"  {k}: {s['scan'].get(k)}")
    print(f"  training rows for this probe: {sum(r['probe'] == p.get('probe') for r in load_data())}")


def cmd_run(twin, args):
    t0 = time.time()
    mic = Microscope(twin)
    lines = args.lines or int(twin.settings()["scan"]["lines"])
    log(f"probe {mic.probe}: tuning on resonance")
    mic.tune()
    setting, b, used, runs = find_setting(mic, load_data(), load_hyper())
    details = dict(probe=mic.probe, requested_lines=lines, practice_lines=used, setting=setting,
                   confirmations=b.confirmations, search=b.obs,
                   reads="Height, Amplitude, Phase" if CFG["blind"] else "also MaxForce (practice only)",
                   rule=dict(rep_goal=CFG["rep_goal"], margin_goal=CFG["margin_goal"]))
    if setting is None:
        reason = ("No fresh landing passed" if b.confirmations else "No search line qualified")
        log(f"NO CONFIRMED SETTING: {reason}. Final image skipped.")
        out = dict(details, status="no_confirmed_setting", reason=reason, run_id=None,
                   image_lines=0, lines=[], result=None, seconds=time.time() - t0)
        path = save_json(f"p2_{time.strftime('%Y%m%d-%H%M%S')}_{mic.probe}_skipped.json", out)
        log(f"  saved: {path}")
        clean(args, runs)
        return out
    log(f"chosen: tap {setting['tap_nm']:.1f} nm, setpoint {setting['ratio']:.2f}, after {used} lines. Scanning {lines} lines.")
    run, rows, s = final_image(mic, b, setting, lines)
    clean(args, runs)
    s["predicted_peak_force_nN"] = float(2.0 ** b.predict_force(setting["tap_nm"], setting["ratio"]))
    if CFG["blind"] and args.check_force:
        s.update(true_result(run) or dict(true_result="MaxForce could not be read"))
    st = twin.settings()
    out = dict(details, status="imaged", run_id=run.id, sample={k: st["params"].get(k) for k in SAMPLE_KEYS},
               scan={k: st["scan"].get(k) for k in ("scan_size", "points", "scan_rate", "gain")},
               image_lines=len(rows), result=s, seconds=time.time() - t0, lines=rows)
    path = save_json(f"p2_{time.strftime('%Y%m%d-%H%M%S')}_{mic.probe}.json", out)
    log("RESULT (every pixel counted" + ("; the true_ lines were read from MaxForce after the image and chose nothing)"
                                         if CFG["blind"] and args.check_force else ")"))
    for k, v in s.items():
        print(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}")
    print(f"  saved: {path}")
    if args.learn and not CFG["blind"]:
        append_data(b, f"{mic.probe}|{run.id}")
    elif args.learn:
        log("--learn needs --use-force: without MaxForce there is no force to learn from")
    return out


def random_sample(rng):
    """Samples for training. The ranges are our guess at the organizers' 'randomized settings'."""
    lu = lambda a, b: float(math.exp(rng.uniform(math.log(a), math.log(b))))
    return dict(profile=str(rng.choice(["stiff/soft", "lamellar", "sinusoidal", "blazed", "flat", "TipCheck"])),
                depth=lu(2e-9, 4e-8), pitch=lu(1e-7, 1e-6), roughness_rms=lu(1e-10, 1.5e-9),
                E_sample=lu(1e9, 1.5e11), E_high=lu(1e9, 1e11), E_low=lu(1e8, 5e9))


SAMPLE_KEYS = ["profile", "depth", "pitch", "roughness_rms", "E_sample", "E_high", "E_low"]
LEVER_KEYS = ["k", "f0", "Q", "tip_radius", "half_angle", "tilt", "tip_height", "lever_length", "tip_shape", "E_tip", "damping_model"]
SCAN_KEYS = ["drive_amp", "drive_freq", "setpoint_ac", "gain", "scan_rate", "lines", "phase_offset"]


def collect_one(twin, args, i, probe, sample):
    twin.set(params=dict(probe=probe))                           # first the probe: it loads its own lever and tip
    twin.set(params=sample)
    mic = Microscope(twin)
    mic.tune()
    b = Bandit(probe, load_data(), load_hyper(), mic.nm_per_V, mic.vpd)
    try:
        _, run = search(mic, b, args.budget)
        clean(args, [run])
    finally:                                                     # keep what was measured, even after an error
        if b.obs:
            append_data(b, f"{probe}|{sample['profile']}|{time.strftime('%m%d%H%M%S')}-{i}")
    return b


def cmd_collect(twin, args):
    """Grow the training data: random samples, every probe in turn. Puts the twin's settings back afterwards."""
    before = twin.settings()
    rng = np.random.default_rng(args.seed if args.seed else None)
    names, failed = args.probes.split(","), 0
    try:
        for i in range(args.tasks):
            probe, sample = names[i % len(names)], random_sample(rng)
            log(f"task {i + 1}/{args.tasks}: {probe} on {sample['profile']}, depth {1e9 * sample['depth']:.0f} nm")
            try:
                b = collect_one(twin, args, i, probe, sample)
                failed = 0
                w = b.best()
                log("  best: " + (describe(w["tap_nm"], w["ratio"], w) if w else "no repulsive setting found"))
            except (RuntimeError, OSError, ValueError) as e:     # refused by the server, or the connection dropped
                failed += 1
                log(f"  this sample failed ({type(e).__name__}: {e}). {3 - failed} more in a row and I stop.")
                if failed >= 3:
                    raise
                time.sleep(0 if args.fake else 30)
    finally:
        p, sc = before["params"], before["scan"]
        twin.set(params=dict(probe=p["probe"]))
        twin.set(params={k: p[k] for k in SAMPLE_KEYS + LEVER_KEYS if k in p})
        twin.set(scan={k: sc[k] for k in SCAN_KEYS if k in sc}, tune={k: v for k, v in before.get("tune", {}).items() if k in ("t_target", "t_percent")})
        log("the twin's sample, probe and scan settings were put back")


def cmd_fit(twin, args):
    rows = load_data()
    h, s = fit_hyper(rows, seed=args.seed)
    with open(MODEL, "w") as fh:
        json.dump(dict(hyper=h, loglik=s, rows=len(rows), tasks=len({r["task"] for r in rows})), fh, indent=1)
    log(f"learned from {len(rows)} settings on {len({r['task'] for r in rows})} samples -> {MODEL}")
    print("  " + ", ".join(f"{k}={v:.3g}" for k, v in h.items()))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Problem 2: stable repulsive mode at the lowest force")
    ap.add_argument("command", choices=["check", "run", "collect", "fit"])
    ap.add_argument("--fake", action="store_true", help="use the offline stand-in, not the real twin")
    ap.add_argument("--lines", type=int, default=0, help="lines of the final image (default: the twin's present setting)")
    ap.add_argument("--learn", action="store_true", help="run: also add this search to the training data (needs --use-force)")
    ap.add_argument("--check-force", action="store_true", help="run: after the image, read MaxForce once to print the true result (our own check)")
    ap.add_argument("--use-force", action="store_true", help="run: measure MaxForce while searching, as in training. NOT allowed when judged")
    ap.add_argument("--tasks", type=int, default=12, help="collect: number of random samples")
    ap.add_argument("--budget", type=int, default=16, help="collect: lines per sample")
    ap.add_argument("--probes", default="AC240,AC160,AC55", help="collect: which probes")
    ap.add_argument("--clean", action="store_true", help="delete this script's own practice scans from the server")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rep-goal", type=float, default=None, help=f"%% of pixels that must be repulsive (default {CFG['rep_goal']:g})")
    ap.add_argument("--margin", type=float, default=None, help=f"degrees the 99th-percentile phase must stay below 90 (default {CFG['margin_goal']:g})")
    args = ap.parse_args(argv)
    if args.rep_goal is not None:
        CFG["rep_goal"] = args.rep_goal
    if args.margin is not None:
        CFG["margin_goal"] = args.margin
    CFG["blind"] = args.command == "run" and not args.use_force
    twin = None if args.command == "fit" else connect(args)
    return dict(check=cmd_check, run=cmd_run, collect=cmd_collect, fit=cmd_fit)[args.command](twin, args)


if __name__ == "__main__":
    outcome = main()
    if isinstance(outcome, dict) and outcome.get("status") == "no_confirmed_setting":
        sys.exit(2)
