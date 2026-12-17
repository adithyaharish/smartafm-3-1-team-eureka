"""
p2_fake_twin.py - an offline stand-in for testing p2_bandit.py.

It is the REAL client class (afm_client.Twin) with only the network call replaced, so the same Run/Line code runs.
Its samples are smooth surfaces drawn through lines measured on the real twin (p2_seed_data.csv).
It tests the code and the search. It is NOT a physics model: between and beyond the measured settings it guesses.
"""
import csv, math, os
import numpy as np
from afm_client import Twin, TwinError

HERE = os.path.dirname(os.path.abspath(__file__))
NMV = {"AC240": 54.5, "AC160": 39.24, "AC55": 13.08}
LEVER = {"AC240": dict(k=3.43, f0=60500.0, Q=120.0), "AC160": dict(k=26.0, f0=3e5, Q=450.0), "AC55": dict(k=85.0, f0=1.6e6, Q=600.0)}


class Surface:
    """Phase margin, repulsive share and peak force against (tap, ratio) for one probe and sample."""

    def __init__(self, rows, shift=0.0):
        g = {}
        for r in rows:
            g.setdefault((round(float(r["tap_nm"]), 1), round(float(r["ratio"]), 3)), []).append(r)
        mean = lambda rs, k: np.mean([float(r[k]) for r in rs])
        self.u, self.r = np.array([math.log2(k[0]) for k in g]) + shift, np.array([k[1] for k in g])
        self.margin = np.array([90 - mean(v, "phase99") for v in g.values()])
        self.rep = np.array([mean(v, "rep") for v in g.values()])
        self.force = np.array([math.log2(max(mean(v, "peak_nN"), 1)) for v in g.values()]) + shift

    def _near(self, u, r, y, use):
        w = 1.0 / (((self.u[use] - u) / 0.35) ** 2 + ((self.r[use] - r) / 0.15) ** 2 + 1e-4) ** 1.5
        return float((w * y[use]).sum() / w.sum())

    def __call__(self, tap, ratio):
        u = math.log2(tap)
        uc = min(max(u, self.u.min()), self.u.max())
        out, every, good = u - uc, np.ones(len(self.u), bool), self.rep >= 90
        m = self._near(uc, ratio, self.margin, every) + 60.0 * out
        rep = 100.0 if m > 0.5 else min(self._near(uc, ratio, self.rep, every), 98.0) * max(0.0, 1 + 2 * min(out, 0))
        peak = 2.0 ** (self._near(uc, ratio, self.force, good) + out) if good.any() else 50.0
        return m, rep, (peak if rep > 1 else 4.0)


def load_surfaces(path=None, shift=0.0):
    tasks = {}
    with open(path or os.path.join(HERE, "p2_seed_data.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            tasks.setdefault((r["probe"], r["task"]), []).append(r)
    return {k: Surface(v, shift) for k, v in tasks.items()}


class FakeTwin(Twin):
    def __init__(self, seed=0, surfaces=None, task=None, fresh_loss=0.0, waits_after_last=False, drop_every=0, noise=1.0):
        super().__init__("http://offline", key="fake")
        self.rng, self.surfaces, self.task = np.random.default_rng(seed), surfaces or load_surfaces(), task
        self.fresh_loss = fresh_loss                 # degrees of margin lost when landing afresh (tests the confirm step)
        self.waits_after_last = waits_after_last     # the server waits for next() even after the last line
        self.drop_every, self.calls, self.noise = drop_every, 0, noise
        probe = task[0] if task else "AC240"
        self.cfg = dict(scan=dict(mode="AC Mode", scan_size=1e-6, points=256, lines=24, scan_rate=1.0, gain=30.0, setpoint_ac=0.8,
                                  drive_amp=0.1, drive_freq=60500.0, phase_offset=0.0),
                        params=dict(probe=probe, profile="stiff/soft", depth=1e-8, pitch=2e-7, roughness_rms=5e-10, E_sample=7e10,
                                    E_high=3e9, E_low=2e8, tip_radius=2.5e-8, **LEVER[probe]),
                        force={}, tune=dict(t_target=1.0, t_percent=-5.0, t_width=5000.0))
        self.tuned_at, self.store = -5.0, {}

    def surface(self):
        p = self.cfg["params"]["probe"]
        if self.task and self.task[0] == p:
            return self.surfaces[self.task]
        ks = sorted(k for k in self.surfaces if k[0] == p)
        return self.surfaces[ks[sum(map(ord, self.cfg["params"]["profile"])) % len(ks)]]

    def _scan_line(self, run):
        s, n, rng = run["scan"], int(run["scan"]["points"]), self.rng
        nmv = NMV[self.cfg["params"]["probe"]]
        tap, sp = s["drive_amp"] * 10 * nmv, s["setpoint_ac"] * nmv
        m, rep, peak = self.surface()(tap, min(sp / tap, 1.0))
        m += self.noise * rng.normal(0, 0.6)
        if run["fresh"] or run["changed"]:               # a lost landing stays lost until the settings change
            run["lost"] = (run["fresh"] or run["lost"]) and m - self.fresh_loss < 0
        if run["lost"]:
            m, rep, peak = -30.0, 5.0, 4.0
        if self.tuned_at != 0:                           # tuned off resonance: every phase reads too low
            m += 18.0
        P = 90 - m - rng.uniform(0, 12, 2 * n) if rep >= 99 else \
            np.where(rng.random(2 * n) < rep / 100, 70.0, 90 - min(m, -8) - rng.uniform(0, 4, 2 * n))
        F = peak * rng.uniform(0.5, 0.8, 2 * n)
        F[P > 90] = 2.0
        if rep > 1:
            F[rng.choice(np.arange(n // 10, 2 * n), 6, False)] = peak * (1 + 0.04 * self.noise * rng.normal(size=6))
        if run["fresh"] and rep >= 99 and sp / tap > 0.52:   # a gentle landing starts attractive, then jumps (seen on the twin)
            P[:24], F[:24], F[24] = 130.0, 2.0, 147.0
        if run["changed"]:
            F[0] = 240.0                                 # the spike seen on the real twin when settings change
        touching = sp < tap * 0.99
        if not touching:
            P, F = np.full(2 * n, 90.0), np.zeros(2 * n)
        A = np.full(2 * n, sp if touching else tap) + rng.normal(0, 0.1, 2 * n)
        H = np.tile(10.0 * (np.arange(n) // 25 % 2), 2) + rng.normal(0, 0.1, 2 * n)
        cut = lambda a, f=1e-9: dict(Trace=[float(x) * f for x in a[:n]], Retrace=[float(x) * f for x in a[n:]])
        i = len(run["items"])
        run["items"].append(dict(number=i, line=run["lines"] - 1 - i, setpoint=run["start_sp"], metrics={}, data=dict(
            Height=cut(H), Amplitude=cut(A), Phase=cut(P, 1.0), MaxForce=cut(F), MinForce=cut(-np.abs(F) * 0.3 - 3.0))))
        run["changed"] = run["fresh"] = False
        if len(run["items"]) >= run["lines"] and not (run["hold"] and self.waits_after_last):
            run["status"] = "done"

    def _merge(self, body):
        for grp in ("scan", "params", "force", "tune"):
            new = body.get(grp) or {}
            if grp == "params" and "probe" in new:
                self.cfg["params"].update(LEVER[new["probe"]])
            for k, v in new.items():
                if (k == "setpoint_ac" and not 0.01 <= v <= 5) or (k == "drive_amp" and not 0.001 <= v <= 2):
                    raise TwinError(f"400: {k} = {v} is outside its range")
            self.cfg[grp].update(new)

    def _call(self, method, path, json=None, params=None, timeout=None, raw=False):
        self.calls += 1
        if self.drop_every and self.calls % self.drop_every == 0:
            raise ConnectionError("simulated network drop")
        if path == "/api/settings":
            if method == "PUT":
                self._merge(json)
            return dict(settings={k: dict(v) for k, v in self.cfg.items()})
        if path == "/api/tune":
            p = self.cfg["params"]
            self.tuned_at = self.cfg["tune"]["t_percent"]
            self.cfg["scan"].update(drive_amp=self.cfg["tune"]["t_target"] / 10.0, drive_freq=p["f0"])
            return dict(tune=dict(f="", amplitude="", phase="", f0=p["f0"], q=p["Q"], drive_freq=p["f0"]), settings=self.cfg)
        if path == "/api/runs" and method == "POST":
            if any(r["status"] == "running" for r in self.store.values()):
                raise TwinError("409: a run is in progress")
            self._merge(json["settings"])
            s = dict(self.cfg["scan"])
            if not 8 <= s["lines"] <= 512:
                raise TwinError("400: lines is outside its range")
            rid = f"fake-{self.calls:05d}"
            run = self.store[rid] = dict(scan=s, lines=int(s["lines"]), items=[], status="running", hold=json["hold"], fresh=True,
                                         changed=False, lost=False, start_sp=s["setpoint_ac"], empty=0)
            self._scan_line(run)
            while not run["hold"] and run["status"] == "running":
                self._scan_line(run)
            return dict(id=rid)
        rid, _, what = path[len("/api/runs/"):].partition("/")
        if rid not in self.store:
            raise TwinError("404: no such run")
        run = self.store[rid]
        if method == "DELETE":
            del self.store[rid]
            return {}
        if what == "":
            return dict(status=run["status"])
        if what == "lines":
            items = run["items"][params["after"]:]
            run["empty"] = 0 if items else run["empty"] + 1
            if run["empty"] > 3:
                raise AssertionError("the script waits for a line that it never asked for")
            return dict(items=items, units=dict(Height="m", Amplitude="m", Phase="deg", MaxForce="N", MinForce="N"),
                        status=run["status"], lines_done=len(run["items"]))
        if run["status"] != "running":
            raise TwinError("409: the run has ended")
        if what == "stop":
            run["status"] = "stopped"
        elif what == "next" and len(run["items"]) >= run["lines"]:
            run["status"] = "done"
        elif what == "next":
            run["changed"] = any(run["scan"].get(k) != v for k, v in json["scan"].items())
            self._merge(dict(scan=json["scan"]))
            run["scan"].update(json["scan"])
            self._scan_line(run)
        else:
            raise TwinError(f"404: {path}")
        return {}
