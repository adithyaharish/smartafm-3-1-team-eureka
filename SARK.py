#!/usr/bin/env python3
"""S.A.R.K  |  AC-mode AFM digital twin  |  Problems 1–5

JUDGE QUICK START
    One file. Python 3.10+ with numpy, scipy and requests. No training required.
    python -m pip install "numpy>=1.23" "scipy>=1.9" "requests>=2.28"

    Set AFM_TWIN_KEY privately. AFM_TWIN_URL may specify the assigned API base
    address (default https://smartafm.com). Do not include /mcp or /api.

    python SARK.py --check                  Offline checks, no credentials
    python SARK.py --problem 1 --status     Read-only readiness
    python SARK.py --problem 1 --live       Run the assigned case once

    Replace 1 with the assigned problem number. One invocation runs one case.
    P1   Image fidelity       PPO R1 seed 1 + reflexes, 8 nN estimate
    P2   Stable repulsion     GP + recovery, eight confirmation lines
    P3   Fast attraction      Fixed + reflexes, 10 nN estimate
    P4   Feedback tuning      Update integral gain after each line
    P5   Blind tip estimate   Up to three images and optional approach curves

    P1 and P3 require zero phase offset. AC160 and AC55 use probe overrides.
    P5 uses AC240 calibration. Inspect route, confidence and half_angle_source.
    Live mode changes controls and creates records. Use one operator at a time.
    Start each case with the intended settings. P5 attempts to restore its controls.
    Read the JSON summary on stdout. Progress goes to stderr. Full results
    go to runs/P<problem>_<UTC>/result.json or a fresh --out folder.
    Exit 0 = completed, 1 = failure, 2 = invalid arguments or P2 skipped.

CODE MAP  |  Search for the section markers below
    L74     [ENTRY]      Arguments, routing and output
    L260    [SHARED]     Session checks, API client and result handling
    L618    [P1 + P3]    Image fidelity and fast attractive imaging
    L1825   [P2]         Repulsive imaging with GP search and landing recovery
    L2517   [P4]         Self-tuning integral feedback from P4_files_v2
    L3432   [P5]         Blind tip estimation from p5_judge_ready
    L5172   [DATA]       Fitted weights, observation scaling, P2 priors, P5 calibration

Force estimates do not guarantee a peak force limit. P5 can return a prior.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
import tempfile
import time
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

try:
    import numpy as np
    import requests
    from requests import RequestException
    from scipy.optimize import least_squares, minimize, minimize_scalar
    from scipy.signal.windows import tukey
    from scipy.ndimage import gaussian_filter1d
except ImportError as exc:
    raise SystemExit(f"{exc}. Requires numpy, scipy and requests in this Python environment.") from exc


# =============================================================================
# [ENTRY]  Choose one problem on the current assignment
# =============================================================================
PROBLEMS = {
    1: "Image fidelity | PPO R1 seed 1 + reflexes, with probe overrides",
    2: "Repulsive imaging | Gaussian process + eight-line confirmation",
    3: "Fast attractive imaging | fixed settings + reflexes",
    4: "Feedback | line-by-line integral gain tuning",
    5: "Blind tip estimation | image ladder + calibrated curve",
}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(f"  {k}   {v}" for k, v in PROBLEMS.items()))
    parser.add_argument("--problem", "-p", type=int, choices=tuple(PROBLEMS))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="offline self-test (default)")
    mode.add_argument("--status", action="store_true", help="read-only readiness for this problem")
    mode.add_argument("--live", action="store_true", help="operate the assigned digital twin")
    mode.add_argument("--height", type=Path, help="P5 offline height NPZ, image only")
    parser.add_argument("--out", type=Path, help="new directory for this run")
    parser.add_argument("--lines", type=int, help="optional P1–P4 pilot line count")
    p4 = parser.add_argument_group("P4 options")
    p4.add_argument("--risk", choices=("low","normal","high"))
    p4.add_argument("--auto-tune", choices=("auto","on","off"))
    p5 = parser.add_argument_group("P5 options")
    p5.add_argument("--no-curve", action="store_true", help="disable optional approach curves")
    p5.add_argument("--max-images", type=int, choices=(1,2,3), help="maximum images (default 3)")
    args = parser.parse_args(argv)
    task = args.problem
    if args.lines is not None and (not args.live or task not in (1,2,3,4) or not 8 <= args.lines <= 512):
        parser.error("--lines requires P1–P4 live mode and 8 to 512 lines")
    if (args.risk or args.auto_tune) and not (args.live and task == 4):
        parser.error("--risk and --auto-tune require P4 live mode")
    if (args.max_images or args.no_curve) and not (args.live and task == 5):
        parser.error("--max-images and --no-curve require P5 live mode")
    if args.height and task != 5:
        parser.error("--height requires --problem 5")
    if (args.live or args.status) and not task:
        parser.error("choose --problem 1, 2, 3, 4 or 5")
    verify_embedded_data()
    if not (args.live or args.status or args.height):
        return offline_check()
    folder = args.out or Path("runs") / datetime.now(timezone.utc).strftime(f"P{task}_%Y%m%dT%H%M%S%fZ")
    if args.height:
        image = ladder(*load_height(args.height))
        result = clean(decide(image,None))
        folder.mkdir(parents=True, exist_ok=False)
        write_json(folder / "p5_result.json", result)
        return publish(task, result, folder)
    key = os.environ.get("AFM_TWIN_KEY","").strip()
    if not key:
        parser.error("Set AFM_TWIN_KEY in the environment")
    try:
        twin = Twin(server_url(), key=key)
        if args.status:
            Acquisition(twin).idle()
            scan = read_scan(twin)
            state = dict(problem=task, status="idle", scan=scan)
            if task in (1,2,3):
                pa = inspect(twin,task)["params"]
                state.update(sample=pa["profile"], probe=pa["probe"])
                if task in (1,3):
                    state["route"] = route(CANDIDATES,task,float(pa["k"]))[2]
            print(json.dumps(clean(state),allow_nan=False))
            return 0
        return run_case(twin,task,folder,lines=args.lines,risk=args.risk or "normal",
                        auto_tune=args.auto_tune or "auto",max_images=args.max_images or 3,
                        take_curve=not args.no_curve)
    finally:
        if 'twin' in locals():
            twin.session.close()


def run_case(twin, task, folder, *, lines=None, risk="normal", auto_tune="auto",
             max_images=3, take_curve=True):
    """Python entry point for a judge with an initialized afm_client.Twin."""
    if task not in PROBLEMS:
        raise ValueError("Unknown problem")
    if lines is not None and (task==5 or not 8<=lines<=512):
        raise ValueError("Invalid pilot frame")
    if max_images not in (1,2,3) or risk not in RISK_MARGIN or auto_tune not in ("auto","on","off"):
        raise ValueError("Invalid acquisition options")
    verify_embedded_data()
    folder = Path(folder)
    Acquisition(twin).idle()
    with redirect_stdout(sys.stderr):
        if task == 5:
            # Keep this branch blind. Never enter the P1-P3 probe or sample reader.
            result = judge(twin, folder, take_curve=take_curve, max_images=max_images)
        elif task == 4:
            result = run_feedback(twin, folder, lines, risk, auto_tune)
        else:
            result = run_imaging(twin, task, folder, lines)
    return publish(task, result, folder)


def publish(task, result, folder):
    result = clean(dict(result, problem=task))
    write_json(folder / "result.json",result)
    if task == 5:
        keys = (*TOP_KEYS, "half_angle_source")
        summary = {k:result.get(k) for k in keys}
    elif task == 4:
        summary = dict(result["metrics"]["p4_summary"],run_id=result["run_id"])
    else:
        summary = {k:result[k] for k in ("run_id","used","image_lines","lines_received","reason") if k in result}
    summary.update(problem=task, status=result["status"], file=str(folder/"result.json"))
    print(json.dumps(clean(summary),allow_nan=False),flush=True)
    return 2 if result["status"] == "no_confirmed_setting" else 0


def verify_embedded_data():
    for name, raw in (("policy", P1_JSON), ("P2 rows", P2_CSV), ("P2 fit", P2_JSON),
                      ("P5 calibration", P5_JSON), ("selection", SELECTION_JSON)):
        if hashlib.sha256(raw.encode("utf8")).hexdigest()!=DATA_HASHES[name]:
            raise ValueError("Embedded data changed: "+name)


def offline_check():
    for task, name in PROBLEMS.items():
        print(f"P{task}  {name}")
    for task in (1,3):
        for k in (3.43,26.,85.):
            policy, start, name, _ = route(CANDIDATES,task,k)
            action = policy(np.zeros(len(obs_names())))
            if not np.isfinite(action).all() or len(action)!=len(action_names()):
                raise ValueError("Policy interface mismatch")
            expected = CANDIDATES[f"p{task}"]["controller"] if k<10 else "fixed + reflex (probe override)"
            if name!=expected:
                raise ValueError("Unexpected probe route")
    if len(load_data())!=320 or not load_hyper() or CFG["confirm_lines"]!=8:
        raise ValueError("Invalid P2 fit or confirmation settings")
    if not math.isfinite(GainTuner(10.,0.,100.).update(LineDiag())):
        raise ValueError("Invalid P4 gain")
    if not P5_CAL["curve"]["split"] or "half_angle_deg" not in decide(prior_result("offline"),None):
        raise ValueError("Invalid P5 calibration")
    print("Offline checks passed. No twin connection or new scan.")
    return 0


def run_imaging(raw, task, folder, lines):
    st = inspect(raw, task)
    count = int(st["scan"]["lines"]) if lines is None else lines
    if not 8<=count<=512:
        raise ValueError("Expected 8 to 512 lines")
    folder.mkdir(parents=True,exist_ok=False)
    twin = Session(raw,st,folder)
    write_json(folder/"initial.json",dict(problem=task,scan=st["scan"],probe=st["params"]["probe"],
                                          sample=st["params"]["profile"]))
    try:
        if task in (1,3):
            return run13(twin,task,CANDIDATES,st,count,folder)[0]
        result = cmd_run(twin,SimpleNamespace(lines=count,check_force=False))
        if result["status"]=="imaged" and (result["image_lines"]!=count or twin.created[-1].status not in SUCCESS):
            raise RuntimeError("P2 final image incomplete")
        return result
    except BaseException as exc:
        if twin.created:
            last = twin.created[-1]
            try:
                if last.status in BUSY:
                    last.stop()
            except Exception:
                print("Check own unfinished run",last.id,file=sys.stderr)
        write_json(folder/"failure.json",dict(error=type(exc).__name__,run_ids=[r.id for r in twin.created]))
        raise


def run_feedback(raw,folder,lines,risk,auto_tune):
    scan=read_scan(raw)
    folder.mkdir(parents=True,exist_ok=False)
    write_json(folder/"initial.json",dict(problem=4,scan=scan))
    run,metrics,trace = run_self_tuning_scan(raw,lines=lines,risk=risk,auto_tune=auto_tune,quiet=True)
    count=lines or int(scan["lines"])
    done = (_status(run).lower() in SUCCESS and len(trace)==count
            and [r["number"] for r in trace]==list(range(count)))
    record = dict(run_id=run.id, metrics=metrics, lines=trace, status="completed" if done else "incomplete")
    write_json(folder/"p4_result.json",clean(record))
    if not done:
        raise RuntimeError("P4 did not complete. Inspect p4_result.json")
    return record


# =============================================================================
# [SHARED]  Session checks, JSON and the supplied SmartAFM Python client
# =============================================================================

def server_url():
    url=os.environ.get('AFM_TWIN_URL','https://smartafm.com').strip().rstrip('/')
    parsed=urlsplit(url)
    if (not parsed.hostname or parsed.username is not None or parsed.password is not None
        or parsed.query or parsed.fragment or parsed.path.endswith('/mcp')
        or (parsed.scheme!='https' and not (parsed.scheme=='http' and parsed.hostname in {'localhost','127.0.0.1','::1'}))):
        raise ValueError('Expected an HTTPS twin base URL or a loopback server')
    return url


def inspect(twin,task):
    Acquisition(twin).idle()
    st=twin.settings()
    scan=st['scan']
    pa=st['params']
    if scan.get('mode')!='AC Mode' or not pa.get('probe') or not pa.get('profile'):
        raise ValueError('An assigned AC Mode sample and probe are required')
    for n in ['points','lines','scan_size']:
        if not math.isfinite(float(scan[n])) or float(scan[n])<=0:
            raise ValueError('Invalid scan geometry')
    if task in (1,2,3) and pa['probe'] not in PROBES:
        raise ValueError('Unrecognized probe')
    if task in (1,3):
        for field in ['k','f0','Q']:
            if not math.isfinite(float(pa[field])) or float(pa[field])<=0:
                raise ValueError('Missing calibrated probe information')
        if float(scan.get('phase_offset',0))!=0:
            raise ValueError('P1/P3 require zero phase offset')
    return st

class Session:
    """Allow acquisitions only on the selected assignment. Track only runs we create."""
    def __init__(self,twin,st,folder):
        self.raw=twin
        self.folder=folder
        self.created=[]
        self.original=self.identity(st)
    @staticmethod
    def identity(st):
        return tuple(st[g].get(k) for g,keys in [('params',['profile','probe','k']),('scan',['mode','points','scan_size','aspect','scan_angle'])] for k in keys)
    def settings(self):
        st=self.raw.settings()
        if self.identity(st)!=self.original:
            raise RuntimeError('Assignment or geometry changed')
        return st
    def runs(self):
        return self.raw.runs()
    def change(self,method,**kw):
        Acquisition(self.raw).idle()
        self.settings()
        if 'params' in kw:
            raise ValueError('Sample and probe changes disabled')
        return method(**kw)
    def set(self,**kw):
        return self.change(self.raw.set,**kw)
    def tune(self,**kw):
        return self.change(self.raw.tune,**kw)
    def acquire(self,method,**kw):
        run=self.change(method,**kw)
        self.created.append(run)
        write_json(self.folder/'runs.json',[r.id for r in self.created])
        return run
    def image(self,**kw):
        return self.acquire(self.raw.image,**kw)
    def force_curve(self,**kw):
        return self.acquire(self.raw.force_curve,**kw)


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


def write_json(path, record):
    data = json.dumps(record, indent=2, allow_nan=False, default=lambda x: x.item())
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=dest.parent, delete=False) as f:
        f.write(data+"\n")
    os.replace(f.name, dest)


def load_height(path):
    """Read only measured heights and pitch, never model-only data or stored labels."""
    def pitch(axis):
        axis = np.asarray(axis, float)
        if axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all():
            raise Reject("missing pixel coordinates")
        step = np.diff(axis)
        if step[0] == 0 or not np.allclose(step, step[0], rtol=1e-5, atol=1e-8):
            raise Reject("nonuniform pixel pitch or missing scan rows")
        return abs(float(step[0]))*1e-9

    with np.load(path, allow_pickle=False) as data:
        names = set(data.files)
        if {"height_m", "dx_m", "dy_m"} <= names:
            return (data["height_m"], data["dx_m"].item(), data["dy_m"].item(),
                    data["retrace_m"] if "retrace_m" in names else None)
        if {"Htr", "Hrt", "x", "y"} <= names:
            x, y = data["x"], data["y"]
            h = data["Htr"]
            if h.shape != (y.size, x.size):
                raise Reject("coordinate shape mismatch")
            return h*1e-9, pitch(x), pitch(y), data["Hrt"]*1e-9
        raise Reject("expected a measured height NPZ or fold-test case file")


class TwinError(RuntimeError):
    """The server refused a request; the message says why."""


def _f32(b64, shape=None):
    a = np.frombuffer(base64.b64decode(b64), dtype=np.float32) if b64 else np.zeros(0, np.float32)
    return a.reshape(shape) if shape is not None else a


def _arr(values):
    return np.array([np.nan if v is None else v for v in values], dtype=float)


class Twin:
    """A connection to the server, as one user (the API key's)."""

    def __init__(self, url: str, key: str = "", timeout: float = 60.0):
        self.url = url.rstrip("/")
        self.session = requests.Session()
        if key:
            self.session.headers["Authorization"] = f"Bearer {key}"
        self.timeout = timeout

    # ---- plumbing -----------------------------------------------------------------------------------------------
    def _call(self, method, path, json=None, params=None, timeout=None, raw=False):
        r = self.session.request(method, self.url + path, json=json, params=params, timeout=timeout or self.timeout)
        if r.status_code >= 400:
            try:
                msg = r.json().get("error", r.text)
            except ValueError:
                msg = r.text
            raise TwinError(f"{r.status_code}: {msg}")
        return r if raw else r.json()

    # ---- settings -----------------------------------------------------------------------------------------------
    def schema(self) -> dict:
        """Every setting with its label, unit and limits, the image channels, the sweepable parameters."""
        return self._call("GET", "/api/me")

    def settings(self) -> dict:
        """The present settings: {'scan': {...}, 'params': {...}, 'force': {...}, 'tune': {...}}."""
        return self._call("GET", "/api/settings")["settings"]

    def set(self, scan=None, params=None, force=None, tune=None) -> dict:
        """Change some settings (they also act on a running image).  Returns the server's answer."""
        body = {k: v for k, v in dict(scan=scan, params=params, force=force, tune=tune).items() if v}
        return self._call("PUT", "/api/settings", json=body)

    def reset_parameters(self):
        return self._call("POST", "/api/settings/reset", json={"part": "params"})

    # ---- runs ---------------------------------------------------------------------------------------------------
    def image(self, hold: bool = False, params: dict | None = None, **scan) -> "Run":
        """Start an image.  scan settings as keywords (points, lines, aspect, scan_size,
        scan_rate, setpoint_ac, gain, ...), Parameters as params={...}.
        hold=True: the scan waits after every line until run.next()."""
        body = dict(kind="image", hold=hold, settings=dict(scan=scan, params=params or {}))
        return Run(self, self._call("POST", "/api/runs", json=body)["id"])

    def force_curve(self, params: dict | None = None, **force) -> "Run":
        """Start an AC force curve: force_dist, velocity, trig_ratio, x, y, dwell, sample_rate, lpf."""
        body = dict(kind="force", settings=dict(force=force, params=params or {}))
        return Run(self, self._call("POST", "/api/runs", json=body)["id"])

    def runs(self) -> list[dict]:
        return self._call("GET", "/api/runs")["runs"]

    def run(self, run_id: str) -> "Run":
        return Run(self, run_id)

    def delete_run(self, run_id: str):
        """Delete a run and its files on the server, for good (a run in progress must be stopped first)."""
        return self._call("DELETE", f"/api/runs/{run_id}")

    def download_run(self, run_id: str, folder: str = ".") -> str:
        """Save every file of a finished run on this computer, as <folder>/<run id>.zip.  Returns the path."""
        return Run(self, run_id).download_all(folder)

    def tune(self, auto: bool = False) -> dict:
        """AC Mode: a frequency sweep (auto=True: also set drive frequency and amplitude).  Arrays as numpy."""
        r = self._call("POST", "/api/tune", json={"kind": "auto" if auto else "single"}, timeout=180)
        t = r["tune"]
        return dict(frequency=_f32(t["f"]), amplitude=_f32(t["amplitude"]), phase=_f32(t["phase"]), f0=t["f0"], q=t["q"],
                    drive_frequency=t["drive_freq"], settings=r["settings"])

    # ---- sweeps -------------------------------------------------------------------------------------------------
    def sweep(self, x: dict, y: dict | None = None, single: bool = False, **scan) -> dict:
        """A sweep (x) or grid (x and y) of images, run one after another on the server.  An axis:
        {'key': 'gain', 'start': 5, 'stop': 40, 'steps': 4, 'spacing': 'log'} or {'key': 'setpoint_ac', 'values': [...]}.
        single=True: all the steps of x within ONE image, in equal blocks of lines (scan order); each line then
        carries its value (Line.sweep) and twin.batch(id)['runs'] has a row per step.
        Keywords: scan settings for all of them.  Returns the sweep; twin.batch(id) follows it."""
        body = dict(x=x, settings=dict(scan=scan))
        if y:
            body["y"] = y
        if single:
            body["single"] = True
        return self._call("POST", "/api/batches", json=body)

    # ---- favourite settings -------------------------------------------------------------------------------------
    def favorites(self) -> list[dict]:
        """Your saved settings: [{name, created, mode, summary}]."""
        return self._call("GET", "/api/favorites")["favorites"]

    def save_favorite(self, name: str, note: str = "") -> list[dict]:
        """Save all the present settings (mode, scan, Parameters, force curve, tune) under a name."""
        return self._call("POST", "/api/favorites", json=dict(name=name, note=note))["favorites"]

    def load_favorite(self, name: str) -> dict:
        """Make a favourite's settings the present ones; returns them."""
        from urllib.parse import quote
        return self._call("POST", f"/api/favorites/{quote(name, safe='')}/load", json={})["settings"]

    def delete_favorite(self, name: str) -> list[dict]:
        from urllib.parse import quote
        return self._call("DELETE", f"/api/favorites/{quote(name, safe='')}")["favorites"]

    def batch(self, batch_id: str) -> dict:
        """A sweep with each run's values, status and metrics."""
        return self._call("GET", f"/api/batches/{batch_id}")

    def wait_batch(self, batch_id: str, poll: float = 5.0) -> dict:
        while True:
            b = self.batch(batch_id)
            if b["ended"] and all(r["status"] not in ("queued", "running") for r in b["runs"]):
                return b
            time.sleep(poll)


class Line:
    """One scan line: line (its row in the image), number (its place in the scan order), data[channel][direction]
    (numpy, one value per pixel), metrics (dict)."""

    def __init__(self, d: dict, units: dict):
        self.number, self.line, self.setpoint = d["number"], d["line"], d.get("setpoint")
        self.sweep = d.get("sweep")           # a sweep within the image: the value this line was scanned with
        self.metrics = d.get("metrics") or {}
        self.units = units
        self.data = {c: {dd: _arr(v) for dd, v in dirs.items()} for c, dirs in d["data"].items()}

    def __repr__(self):
        return f"<Line {self.line} (#{self.number}) {list(self.data)}>"


class Run:
    """A run on the server."""

    def __init__(self, twin: Twin, run_id: str):
        self.twin, self.id = twin, run_id

    def state(self) -> dict:
        return self.twin._call("GET", f"/api/runs/{self.id}")

    @property
    def status(self) -> str:
        return self.state()["status"]

    def wait(self, poll: float = 2.0) -> dict:
        """Until the run has ended; returns its state."""
        while True:
            st = self.state()
            if st["status"] not in ("queued", "running"):
                return st
            time.sleep(poll)

    def lines(self, after: int = 0, channels=None, follow: bool = True):
        """The scan lines from number `after` on, each as soon as it is scanned (follow=True: until the run ends).
        channels: list of channel names (default all)."""
        n = after
        while True:
            r = self.twin._call("GET", f"/api/runs/{self.id}/lines", timeout=60, params=dict(
                after=n, wait=25 if follow else 0, channels=",".join(channels or [])))
            for d in r["items"]:
                line = Line(d, r["units"])
                n = d["number"] + 1
                yield line
            ended = r["status"] not in ("queued", "running")
            if not follow or (ended and n >= r["lines_done"]):
                return

    def set(self, scan=None, params=None) -> dict:
        """Change settings of this running image (acting at once, from the next line, or restarting it)."""
        return self.twin._call("POST", f"/api/runs/{self.id}/settings", json=dict(scan=scan or {}, params=params or {}))

    def next(self, scan=None, params=None) -> dict:
        """With hold=True: apply these settings (optional) and scan the next line."""
        return self.twin._call("POST", f"/api/runs/{self.id}/next", json=dict(scan=scan or {}, params=params or {}))

    def hold(self, on: bool = True) -> dict:
        return self.twin._call("POST", f"/api/runs/{self.id}/hold", json={"hold": on})

    def stop(self):
        return self.twin._call("POST", f"/api/runs/{self.id}/stop", json={})

    def metrics(self) -> dict:
        return self.twin._call("GET", f"/api/runs/{self.id}/metrics")["metrics"]

    def image(self, channel="Height", direction="Trace") -> np.ndarray:
        """A whole channel [line, point] (NaN where not scanned)."""
        r = self.twin._call("GET", f"/api/runs/{self.id}/image", params=dict(channel=channel, direction=direction))
        return _f32(r["data"], (r["lines"], r["points"])).astype(float)

    def force_curve(self) -> dict:
        """A force-curve run: its columns as numpy arrays."""
        r = self.twin._call("GET", f"/api/runs/{self.id}/curve")
        return {k: _f32(v) for k, v in r["data"].items()}

    def download(self, name: str, path: str | None = None) -> str:
        """images.h5, curve.csv or settings.json, saved to path (default: <run id>_<name>)."""
        path = path or f"{self.id}_{name}"
        r = self.twin._call("GET", f"/api/runs/{self.id}/files/{name}", raw=True, timeout=600)
        with open(path, "wb") as f:
            f.write(r.content)
        return path

    def download_all(self, folder: str = ".") -> str:
        """Every file of this run, saved as <folder>/<run id>.zip.  Returns the path."""
        import os
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"{self.id}.zip")
        r = self.twin._call("GET", f"/api/runs/{self.id}/download", raw=True, timeout=600)
        with open(path, "wb") as f:
            f.write(r.content)
        return path

    def delete(self):
        """Delete this run and its files on the server, for good."""
        return self.twin.delete_run(self.id)

    def __repr__(self):
        return f"<Run {self.id}>"


# =============================================================================
# [P1 + P3]  ARC v6.1 | route, scan loop, line reflexes and inference
# =============================================================================

def route(cfg,task,k):
    row=cfg['p'+str(task)]
    ctrl.A0_NM=(5.,30.)
    ctrl.set_policy_interface(1,'full')
    rule=ctrl.fixed_rule(task,k>=ctrl.STIFF_K,ctrl.SOFT_K<=k<ctrl.STIFF_K,k<ctrl.SOFT_K)
    if rule:
        return ctrl.HoldPolicy(),rule[0],'fixed + reflex (probe override)',rule[1]
    if task==1:
        actor=ctrl.NumpyActor(P1_ACTOR)
        return actor,dict(row['start']),row['controller'],None
    return ctrl.HoldPolicy(),dict(row['start']),row['controller'],None


def run13(twin,task,cfg,st,lines,folder):
    sc,pa=st['scan'],st['params']
    points=int(sc['points'])
    pol,start,used,override=route(cfg,task,float(pa['k']))
    limit=cfg[f'p{task}']['limit_nN']
    meta=dict(problem=task,selected=cfg[f'p{task}']['controller'],used=used,override=override,
              start=start,operating_limit_nN=limit,force_source='estimated',lines_requested=lines)
    write_json(folder/'controller.json',meta)
    print('Running',used,'on',pa['probe'],'at',limit,'nN estimated-force setting')
    be=ctrl.TwinBackend(twin=twin,points=points,frame_lines=lines,model_channels=False)
    tune=be.tune()
    if not be.drive_per_V or not 0<be.drive_per_V<math.inf:
        raise ValueError('Invalid drive calibration')
    f0=tune['f0_Hz'] if np.isfinite(tune['f0_Hz']) else float(pa['f0'])
    q=tune['Q'] if np.isfinite(tune['Q']) else float(pa['Q'])
    if min(f0,q)<=0:
        raise ValueError('Invalid tune')
    gain=ctrl.TWIN_CRITICAL_GAIN.get(pa['probe'],ctrl.DEFAULT_CRIT_GAIN)
    inst=ctrl.Instrument(ki_crit=gain*ctrl.KI_PER_TWIN_GAIN,rate_max=ctrl.rate_max(f0,q,points),
                         quiet_ringing_nm=ctrl.QUIET_RINGING_NM,scan_size_m=float(sc['scan_size']))
    units=ctrl.OursUnits(be,ctrl.KI_PER_TWIN_GAIN)
    loop=ctrl.LineLoop(task,limit,inst,lines,start,score_limit_nN=10.,crash_feedback=False)
    t0=time.monotonic()
    obs=loop.begin(units)
    ring=ctrl.ringing_metric(loop.settle_out['amp_error_nm'])
    if np.isfinite(ring):
        inst.quiet_ringing_nm=max(ctrl.QUIET_RINGING_NM,float(ring))
    records=[]
    heights=[loop.settle_out]
    for _ in range(lines-1):
        action=pol(obs)
        if not np.isfinite(action).all():
            raise ValueError('Nonfinite controller action')
        obs,_,rec,out,_=loop.step(units,action)
        records.append(rec)
        heights.append(out)
    run=be.run
    if run.status in BUSY:
        try:
            run.next(scan={})
        except TwinError:
            if run.status not in SUCCESS:
                raise
    end=run.wait()
    if end['status'] not in SUCCESS or be.lines_used!=lines or int(end.get('lines_done',lines))!=lines:
        raise RuntimeError('Incomplete frame')
    heights.sort(key=lambda row:row['row'])
    if [row['row'] for row in heights]!=list(range(lines)):
        raise RuntimeError('Missing or duplicate image rows')
    aspect=[float(x) for x in str(sc['aspect']).split(':')]
    width=float(sc['scan_size'])
    np.savez_compressed(folder/'height.npz',height_m=np.array([h['height_trace_nm'] for h in heights])*1e-9,
                        retrace_m=np.array([h['height_retrace_nm'] for h in heights])*1e-9,
                        dx_m=width/points,dy_m=width*aspect[1]/aspect[0]/lines)
    summary=dict(meta,status='completed',run_id=run.id,lines_received=len(heights),invols_m_per_V=be.invols,
                 wall_image_s=time.monotonic()-t0,estimated_peak_nN=float(max(max(h['fmax_est_nN']) for h in heights)),
                 phase_below_90_fraction=float(np.mean([h['phase_deg']<90 for h in heights])),line_records=records)
    return summary,0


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

C = ctrl = sys.modules[__name__]      # the modules use config as `C.`; here it is this file


####################################################################################################
# REFLEX CONTROLLER (knobs, reflexes, arbiter, observation)
# (from ac_rl_2026-12-15/acrl/controller.py)
####################################################################################################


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
        if C.GAIN_MODE == "time":                       # fraction of the critical gain, any rate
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
    if C.GAIN_MODE == "time":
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


class NumpyActor:
    def __init__(self, path):
        d = path   # dict: from the weights file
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


TWIN_CRITICAL_GAIN = {"AC240": 45.0, "AC160": 50.0}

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
    1: {"setpoint": 0.85, "A0_nm": 5.0, "rate": 1.0},
    3: {"setpoint": 0.85, "A0_nm": 5.0, "rate": 2.0},
}   # Twin 2026-12-16, AC160 TipCheck 1 um 64x16: 20 nm (v5 grid start) gave 10-21 nN on most lines even at
    # setpoint 0.98, 0.25 Hz; 5 nm, setpoint 0.85, 2 Hz, gain 20 gave 6.4-9.2 nN (pixel 0 excluded), 66-84 %
    # attractive. v5 under-predicts AC160 force (HANDOFF gap 3), so no PPO for this class in P1/P3.
DEFAULT_CRIT_GAIN = 45.0           # twin gain where ringing starts, for probes not measured yet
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


# =============================================================================
# [P2]  Repulsive imaging | recovery controller and fitted GP
# =============================================================================

CHANNELS = ["Height", "Amplitude", "Phase", "MaxForce", "MinForce"]     # training
BLIND_CHANNELS = ["Height", "Amplitude", "Phase"]                        # all a judged controller gets

CFG = dict(
    rep_goal=100.0,      # % of pixels that must be repulsive (the share is scored, so every pixel)
    margin_goal=1.0,     # degrees: the 99th-percentile phase must be below 90 - this
    touch_nN=0.1,        # training: a pixel counts as touching above this MaxForce
    touch_amp=0.5,       # run: ... or when the amplitude is nearer the setpoint than this part of the way to free
    blind=True,         # True in `run`: use no MaxForce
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


def p2_log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def describe(tap, ratio, f, bandit=None):
    head = f"tap {tap:5.1f} nm, setpoint {ratio:.2f} | repulsive {f['rep']:5.1f} % | "
    if "peak_nN" in f:
        return head + f"peak {f['peak_nN']:6.1f} nN | phase99 {f['phase99']:5.1f} | reward {reward(f):+.2f}"
    guess = f"predicted {2.0 ** bandit.predict_force(tap, ratio):6.1f} nN | " if bandit is not None else ""
    return head + guess + f"phase99 {f['phase99']:5.1f} | {'holds' if is_good(f) else 'fails'}"


def channels():
    return BLIND_CHANNELS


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
            p2_log(f"  try {used:2d}: " + describe(tap, ratio, f, bandit))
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
    state=run.wait()
    if (state["status"] not in {"done","finished","complete","completed","success","succeeded"}
            or [row["line"] for row in rows]!=list(range(lines))):
        raise RuntimeError("Incomplete P2 image")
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
            p2_log("  nothing held yet: searching a little more")
            n, run = search(mic, b, 8)
            used += n
            runs.append(run)
            continue
        p2_log(f"  confirming with a fresh landing: tap {w['tap_nm']:.1f} nm, setpoint {w['ratio']:.2f}")
        run, report = confirm_landing(mic, w["tap_nm"], w["ratio"])
        if w.get("recovery"):
            report["recovery"] = w["recovery"]
            report["predicted_peak_nN"] = w["predicted_peak_nN"]
        used += report["lines"]
        runs.append(run)
        b.confirmations.append(report)
        if report["passed"]:
            p2_log(f"  confirmed all {report['lines']} lines, worst line {report['worst_line_repulsive']:.2f}% repulsive")
            return dict(w, **{"confirm_" + k: v for k, v in report.items()}), b, used, runs
        p2_log(f"  rejected fresh landing: {report['reason']}")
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
                p2_log(f"  line {rows[-1]['line']}: only {rows[-1]['rep']:.1f} % repulsive, tapping harder: {new[0]:.1f} nm, {new[1]:.2f}")
                state.update(changes=state["changes"] + 1, since=0, at=new)
                return new
        return None

    run, rows, s = fixed_scan(mic, setting["tap_nm"], setting["ratio"], lines, guard=guard, **extra)
    s["setting_changes"] = state["changes"]
    return run, rows, s


# ---------------------------------------------------------------- 5. data and model files
FIELDS = ["task", "probe", "tap_nm", "ratio", "rep", "phase99", "peak_nN", "max_nN", "median_nN", "min_nN", "tr_nm", "err_nm"]


def load_data():
    with io.StringIO(P2_CSV) as fh:
        raw = [dict(task=r["task"], probe=r["probe"], **{k: float(r[k]) for k in FIELDS[2:]}) for r in csv.DictReader(fh)]
    groups = {}                                                  # repeated lines at one setting -> their average
    for r in raw:
        groups.setdefault((r["task"], r["probe"], round(r["tap_nm"], 1), round(r["ratio"], 3)), []).append(r)
    return [dict(task=k[0], probe=k[1], **{f: float(np.mean([r[f] for r in g])) for f in FIELDS[2:]}) for k, g in groups.items()]


def load_hyper():
    return dict(P2_FIT["hyper"])


def cmd_run(twin, args):
    t0 = time.time()
    mic = Microscope(twin)
    lines = args.lines or int(twin.settings()["scan"]["lines"])
    p2_log(f"probe {mic.probe}: tuning on resonance")
    mic.tune()
    setting, b, used, runs = find_setting(mic, load_data(), load_hyper())
    details = dict(probe=mic.probe, requested_lines=lines, practice_lines=used, setting=setting,
                   confirmations=b.confirmations, search=b.obs,
                   reads="Height, Amplitude, Phase" if CFG["blind"] else "also MaxForce (practice only)",
                   rule=dict(rep_goal=CFG["rep_goal"], margin_goal=CFG["margin_goal"]))
    if setting is None:
        reason = ("No fresh landing passed" if b.confirmations else "No search line qualified")
        p2_log(f"NO CONFIRMED SETTING: {reason}. Final image skipped.")
        out = dict(details, status="no_confirmed_setting", reason=reason, run_id=None,
                   image_lines=0, lines=[], result=None, seconds=time.time() - t0)


        return out
    p2_log(f"chosen: tap {setting['tap_nm']:.1f} nm, setpoint {setting['ratio']:.2f}, after {used} lines. Scanning {lines} lines.")
    run, rows, s = final_image(mic, b, setting, lines)

    s["predicted_peak_force_nN"] = float(2.0 ** b.predict_force(setting["tap_nm"], setting["ratio"]))
    st = twin.settings()
    out = dict(details, status="imaged", run_id=run.id, sample={k: st["params"].get(k) for k in ("profile",)},
               scan={k: st["scan"].get(k) for k in ("scan_size", "points", "scan_rate", "gain")},
               image_lines=len(rows), result=s, seconds=time.time() - t0, lines=rows)

    p2_log("RESULT (every pixel counted" + ("; the true_ lines were read from MaxForce after the image and chose nothing)"
                                         if CFG["blind"] and args.check_force else ")"))
    for k, v in s.items():
        print(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}")

    return out


# =============================================================================
# [P4]  P4_files_v2 | line-by-line gain tuner and runner
# =============================================================================

"""
gain_tuner.py -- Problem 4 (self-tuning feedback): choose the integral gain line by line.
Pure numpy + standard library. Reads ONLY Height, Amplitude, Phase (Trace and Retrace).

Dual-domain, physics-informed controller in log-gain space
----------------------------------------------------------
A. Per-line diagnostics (`diagnose`), all dimensionless:
   * lag fit: an integral loop that is too slow makes the trace lag behind the surface one way and
     the retrace the other way, so  Height_T - Height_R ~= -2 L d(height)/dx,  L = loop lag in
     pixels. A least-squares fit on the slope of the coherent height (Trace + Retrace)/2 gives L
     far below one pixel (it falls as 1/gain), and splits the trace-retrace difference into a lag
     part (more gain removes it) and a lag-free residual. Large lags (several pixels) come from
     the trace/retrace cross-correlation, trusted only when the slope fit agrees and the
     amplitude error is slow (ringing can fake a shift).
   * coherence-separated ringing: real features, even sharp TipCheck spikes, are coherent between
     trace and retrace and are absorbed by the lag fit; ringing and its precursors are incoherent
     and stay in the residual. Raw trace/retrace incoherence of the amplitude error is NOT used:
     well-tracked sharp edges leave mirrored errors (the TipCheck trap).
   * untracked: trace and retrace amplitude errors that are large, slow and the SAME in both
     directions mean the topography sits in the error channel: the loop barely tracks.
   * e_amp (amplitude error / setpoint), e_tr (trace-retrace / robust height scale), r_ring
     (single-line ringing index), p_para (amplitude near the free value on downhill edges),
     phase_flip (pixel jumps across 90 deg).
B. Control law on u = ln(gain), bounded by the instrument's limits:
   * deep jump: lag x pixel time = loop time; a loop far slower than the cantilever jumps in one
     line to half the amplitude time Q/(pi f0) (an untracked line: x10).
   * climb: x3 while the residual is still falling steeply, x1.6 while the lag dominates, x1.3
     near the top; no x3 once the loop is faster than a quarter of the amplitude time.
   * stop before ringing: the first warning is the lag-free residual rising above its running
     minimum while trace-retrace stops improving (about 0.6 of the ringing gain in simulation);
     the gain returns to the last quiet gain, at most `margin` below the warning.
   * descend: an ambiguous first line, or any ringing line, starts a downward test; the residual
     falling sharply marks the higher gain unstable (a ceiling), and the descent stops at the knee.
     Afterwards the gain never rises above the highest gain the descent showed quiet, nor above
     margin^2 x the lowest gain that warned or rang.
   * check before locking: a ringing line can look lag-limited (edge-excited ringing lands on
     opposite sides in trace and retrace and lines up with the slope), so a gain is locked only
     after a line at half of it or less has been seen; if none was, one is scanned first.
   * lock: no gain jitter once settled; Page-Hinkley tests on the residual and on the lag part
     re-open tuning when the sample changes (rougher terrain: climb; residual alone: cut).
C. Guards: noise-dominated lines never push the gain up; unreadable lines hold it; a retrace in
   reverse pixel order is detected; every threshold is a ratio or a physics time (no nanometre
   or gain constants); bounds come from the caller (run_p4.py reads them from twin.schema()).
"""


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
    lag_xc_px: float = float("nan") # lag from the trace-retrace cross-correlation peak (large lags)
    heavy_lag: bool = False         # the cross-correlation shows a clear trace/retrace shift
    xc_peak: float = float("nan")   # normalised trace/retrace correlation at its peak shift
    xc_zero: float = float("nan")   # ... and at zero shift
    err_coh: float = float("nan")   # correlation of trace and retrace amplitude errors
    untracked: bool = False         # the topography sits in the error channel (loop far too slow)
    reversed_retrace: bool = False  # the retrace arrived in reverse pixel order and was flipped
    lag_share: float = float("nan") # share of the trace-retrace difference explained by lag
    res: float = float("nan")       # std of the lag-free (incoherent) trace-retrace residual
    res_share: float = float("nan") # res / trr
    amp_hf: float = float("nan")    # share of amplitude-error energy in the top half of the band
    inc_hf: float = float("nan")    # incoherent share of the high-frequency height energy
    r_ring: float = float("nan")    # single-line ringing index 0..1 (sqrt(amp_hf inc_hf) res_share)
    p_para: float = float("nan")    # parachuting index 0..1
    phase_flip: float = float("nan")  # share of pixels where the phase jumps across 90 deg
    rough: float = float("nan")     # robust height scale used for e_tr

    def as_dict(self):
        return asdict(self)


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
    # (coherent but small errors also come from material contrast on a well-tracked line)
    d.untracked = bool(d.err_coh > 0.5 and d.e_amp > 0.02 and min(sT, sR) > 3.0 * max(noise_e, 1e-300))
    hfT, totT = _hf_energy(eT, HF_LO)
    hfR, totR = _hf_energy(eR, HF_LO)
    d.amp_hf = float((hfT + hfR) / (totT + totR)) if totT + totR > 0 else 0.0
    d.untracked = bool(d.untracked and d.amp_hf < 0.4)   # a slow loop leaves low-frequency error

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
    d.lag_px = -0.5 * beta
    # large lags (several pixels, beyond the linear fit): trace ~ retrace shifted by 2L
    s, c_pk, c_0 = _xc_shift(hT, hR, max(2, n // 4))
    d.lag_xc_px = 0.5 * s
    d.xc_peak, d.xc_zero = c_pk, c_0
    d._heavy_xc = bool(s >= 2.0 and c_pk >= 0.5 and c_pk - c_0 >= 0.1)
    d._reg_lag = d.lag_px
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
    d.heavy_lag = bool(getattr(d, "_heavy_xc", False) and d._reg_lag >= max(0.25 * d.lag_xc_px, 0.5)
                       and d.amp_hf < 0.5 and d.res_share < 0.9)
    if d.heavy_lag:
        d.lag_px = max(d.lag_px, d.lag_xc_px)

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
    # climbing (all factors are multiplicative steps in gain, i.e. additive in ln gain)
    f_fast: float = 3.0         # largest climb while the residual is still falling steeply
    f_mid: float = 1.6          # strongly lag-dominated, residual not rising
    f_slow: float = 1.3         # near the top / after any warning
    f_first: float = 1.5        # first step from an unknown position without deep-lag evidence
    res_fall: float = 0.7       # "falling steeply": residual below this x the previous line's
    lag_dom: float = 0.45       # lag-dominated line: res_share below this
    strong_lag: float = 0.25    # strongly lag-dominated: res_share below this
    xc_trust: float = 0.7       # a cross-correlation lag is trusted only when res_share is below this
    deep_tau_ratio: float = 0.5 # deep jump aims at a loop time of this x the amplitude time Q/(pi f0)
    deep_tau_floor: float = 2.5e-4  # ... and never faster than this (s)
    deep_min: float = 1.25      # deep jump only when the loop is at least this much slower than the aim
    deep_min_lag_px: float = 1.0    # ... and the lag is at least this many pixels (pixel-timing offsets)
    f_deep_max: float = 30.0    # largest deep jump
    f_deep_first: float = 10.0  # largest deep jump on line 0
    fast_loop_ratio: float = 0.25   # loop time below this x amplitude time: no more x3 steps
    flat_share: float = 0.85    # residual-dominated lines never push the gain up (flat guard)
    # stopping before ringing
    warn_rise: float = 1.6      # residual above warn_rise x its running minimum: first warning
    ring_rise: float = 4.0      # ... above ring_rise x: ringing
    lag_explains: float = 2.0   # a residual rise with a lag part this much above the 1/gain expectation
                                # is a rougher row, not a warning
    margin: float = 0.8         # stay at most margin x below a gain that warned; margin^2 below one that rang
    # descending (ambiguous line 0, or after ringing)
    probe_down: float = 0.3     # first downward probe
    probe_more: float = 0.55    # further probes while the residual keeps falling
    drop_ring: float = 2.5      # the residual fell this much: the higher gain was unstable
    drop_more: float = 1.4      # ... this much: the higher gain was in the warning zone
    knee_tol: float = 1.4       # gains whose residual is within this of the descent minimum are "quiet"
    max_probes: int = 5
    # locked
    lock_tol: float = 0.04      # |d ln g| below this for lock_lines lines: LOCKED
    lock_lines: int = 2
    ph_delta: float = math.log(1.5)   # Page-Hinkley drift allowance on ln(residual / reference)
    ph_h: float = 1.5 * math.log(4.0) # alarm level
    lag_regrow: float = 3.0     # lag part grew this much and dominates: re-climb
    hold_cut: float = 0.8


class GainTuner:
    """Line-by-line integral-gain tuner in log-gain space.

        t = GainTuner(g0, g_min, g_max, dt_px=..., tau_amp=...)
        for each line:  g_next = t.update(diagnose(...))

    dt_px (s): time per pixel, 1 / (2 x scan rate x points); tau_amp (s): amplitude time constant of
    the cantilever, 2Q/w0 = Q/(pi f0). Both optional (they enable the physics-based deep jump).
    The gain always stays inside [g_min, g_max]."""

    def __init__(self, g0: float, g_min: float = 0.0, g_max: float = float("inf"),
                 config: TunerConfig | None = None, dt_px: float | None = None, tau_amp: float | None = None):
        self.cfg = config or TunerConfig()
        g_max = float(g_max) if g_max is not None and math.isfinite(float(g_max)) else 1e6
        g_min = float(g_min) if g_min is not None and math.isfinite(float(g_min)) else 0.0
        self.g_min = max(g_min, g_max * 1e-5, 1e-12)
        self.g_max = max(g_max, self.g_min * 1.0001)
        ok0 = g0 is not None and math.isfinite(float(g0)) and float(g0) > 0
        g0 = float(g0) if ok0 else math.sqrt(self.g_min * self.g_max)
        self.u_lo, self.u_hi = math.log(self.g_min), math.log(self.g_max)
        self.u = self._clip(math.log(g0))
        self._g_cache = (self.u, float(min(max(g0, self.g_min), self.g_max)))
        self.dt_px = dt_px if dt_px and dt_px > 0 else None
        self.tau_amp = tau_amp if tau_amp and tau_amp > 0 else None
        self.u_ceiling = self.u_hi
        self.state = "START"
        self.hist = []
        self.res_min = float("inf")
        self._ref_lag = None
        self.settled_at = None
        self.ringing_lines = 0
        self.warnings = 0
        self.log = []
        self._still = 0
        self._desc = None
        self._lock_ref = None
        self._ph_res = 0.0
        self._ph_lag = 0.0
        self._lagfit = []                     # (u, lag_px) of clean lag-dominated lines
        self._descended = False
        self._checked = False
        self._lock_move = False
        self._ceiling_set = False
        self._climb_limit = None

    # -- small helpers ---------------------------------------------------------------------------
    @property
    def g(self) -> float:
        if self._g_cache is None or self._g_cache[0] != self.u:
            self._g_cache = (self.u, float(min(max(math.exp(self.u), self.g_min), self.g_max)))
        return self._g_cache[1]

    def _clip(self, u):
        return float(min(max(u, self.u_lo), self.u_hi))

    def _lag_dom(self, d):
        c = self.cfg
        return bool(d.untracked or d.heavy_lag or (d.res_share < c.lag_dom and d.lag_px > 0))

    def _lag_offset(self):
        """Fit lag = s0 + k / gain on clean lines at two or more gains (pixel-timing offset s0)."""
        pts = self._lagfit[-6:]
        if len({round(u, 2) for u, _ in pts}) < 2:
            return 0.0
        x = np.array([math.exp(-u) for u, _ in pts])
        y = np.array([L for _, L in pts])
        A = np.c_[np.ones_like(x), x]
        try:
            s0, k = np.linalg.lstsq(A, y, rcond=None)[0]
        except np.linalg.LinAlgError:
            return 0.0
        return float(s0) if k > 0 and s0 > 0 else 0.0

    def _tau_loop(self, d):
        if not self.dt_px or not d.lag_px > 0:
            return None
        L = d.lag_px - self._lag_offset()
        return L * self.dt_px if L > 0 else None

    def _deep_factor(self, d, first):
        """Loop far slower than the cantilever: jump to a loop time of deep_tau_ratio x tau_amp."""
        c = self.cfg
        if self._descended:
            return None                         # a descent already located the useful band
        u = self.u
        lower = [(uu, L) for uu, L in self._lagfit if uu < u - 1e-9]
        if lower:                               # a real lag falls as 1/gain: check against lower gains
            uu, L = max(lower)
            if d.lag_px > 2.0 * L * math.exp(uu - u) + 0.1:
                return None
        if d.untracked and not (d.lag_px >= c.deep_min_lag_px and d.res_share < c.xc_trust):
            return min(c.f_deep_first if first else c.f_deep_max, 10.0)   # no usable lag: fixed step
        fitted = len({round(u, 2) for u, _ in self._lagfit[-6:]}) >= 2
        L = d.lag_px - self._lag_offset()
        trusted = self._lag_dom(d) or (fitted and d.res_share < 0.8 and d.lag_px > 0)
        if not trusted or L < (0.1 if fitted else c.deep_min_lag_px):
            return None
        tau = self._tau_loop(d)
        if tau is None:
            return None
        target = max(c.deep_tau_floor, c.deep_tau_ratio * self.tau_amp if self.tau_amp else c.deep_tau_floor)
        if tau < c.deep_min * target:
            return None
        return min(c.f_deep_first if first else c.f_deep_max, tau / target)

    def _verified_good(self, below):
        """Highest gain below `below` whose line was quiet (no warning, residual near the minimum)."""
        good = [h["u"] for h in self.hist if h["ok"] and not h["warn"] and h.get("quiet")
                and h["u"] < below - 1e-9]
        return max(good) if good else None

    def _needs_check(self, u):
        """No line so far was scanned at half this gain or less: nothing shows that this gain is not
        already ringing (a ringing line can look lag-limited, and two ringing lines look alike)."""
        lowest = min((h["u"] for h in self.hist if h["ok"]), default=u)
        return lowest > u + math.log(0.5) + 1e-9 and not self._checked

    def _set_ceiling(self, u):
        self.u_ceiling = min(self.u_ceiling, u)
        self._ceiling_set = True

    def _lock_at(self, n, u_target):
        """Move to u_target and lock there: the move is part of settling, not a new tuning step."""
        self._lock(n)
        self.settled_at = n + 1
        self._lock_move = True
        return u_target

    def _lock(self, n):
        if self.state != "LOCKED":
            self.state = "LOCKED"
            self._lock_ref = None
            self._ph_res = self._ph_lag = 0.0
        if self.settled_at is None:
            self.settled_at = n

    def _begin_descent(self, u, d, factor, why, verify=False):
        self.state = "DESCEND"
        self._desc = {"pts": [(u, d.res, d.e_amp)], "drop": False, "big": False, "u_start": u,
                      "from_ring": why.startswith("ring"), "upper_share": d.res_share,
                      "lag_px": max(d.lag_px, 0.0), "verify": verify}
        return u + math.log(factor), why

    # -- main ------------------------------------------------------------------------------------
    def update(self, d: LineDiag) -> float:
        """Feed the diagnostics of the line just scanned at gain self.g; returns the next gain."""
        c = self.cfg
        n = len(self.hist)
        u = self.u
        prev = next((h for h in reversed(self.hist) if h["ok"]), None)
        rec = {"u": u, "ok": bool(d.ok), "warn": False, "ring": False, "quiet": False}
        u_next, reason = u, ""
        if not d.ok:
            reason = "no usable data: hold"
        else:
            lag_now = d.lag_share * d.trr
            rec.update(res=d.res, res_share=d.res_share, lag_px=d.lag_px, trr=d.trr, lag_part=lag_now)
            base = self.res_min
            rise = d.res / base if math.isfinite(base) and base > 0 else float("nan")
            above = prev is not None and u > min(h["u"] for h in self.hist if h["ok"]) + 1e-9
            rougher = (self._ref_lag is not None and d.lag_share >= 0.5 and
                       lag_now > c.lag_explains * self._ref_lag[1] * math.exp(self._ref_lag[0] - u))
            ringing = (math.isfinite(rise) and above and
                       ((rise >= c.ring_rise and d.res_share >= 0.7) or rise >= 2 * c.ring_rise)
                       and (not rougher or d.res_share >= 0.9))
            improving = (prev is not None and u > prev["u"] + 1e-9 and prev.get("trr", 0) > 0
                         and d.trr < 0.9 * prev["trr"])
            slow_loop = d.untracked or d.heavy_lag or d.lag_px >= 1.0
            warning = (math.isfinite(rise) and above and not rougher and not improving and not slow_loop and
                       ((rise >= c.warn_rise and d.res_share >= 0.5) or rise >= 1.5 * c.warn_rise))
            if d.phase_flip >= 0.05 and d.amp_hf < 0.5 and ringing:
                ringing = False                    # regime flips (phase across 90 deg): not a gain problem
                reason = "phase regime flips: "
            if rougher and not ringing:
                self.res_min = max(d.res, 1e-300)
                self._ref_lag = (u, max(lag_now, 1e-300))
                rise, warning = 1.0, False
                if self.state == "LOCKED" and d.lag_px > 0:
                    self.state = "CLIMB"
            rec["ring"], rec["warn"] = bool(ringing), bool(warning or ringing)
            rec["quiet"] = bool(not rec["warn"] and (not math.isfinite(rise) or rise < c.knee_tol))
            if ringing:
                self.ringing_lines += 1
            if rec["warn"]:
                self.warnings += 1
            if d.lag_px > 0 and d.res_share < 0.8 and not rec["warn"]:
                self._lagfit.append((u, d.lag_px))

            if self.state == "START":
                if self._lag_dom(d):
                    u_next, reason = self._climb(d, prev, u, first=True)
                else:                                 # flat, near-critical or ringing: test lower first
                    u_next, reason = self._begin_descent(u, d, c.probe_down, "line 0 ambiguous: probe lower")
            elif self.state == "DESCEND":
                u_next, reason = self._descend(d, u, n)
            elif ringing:
                self._descended = True
                self._set_ceiling(u)
                good = self._verified_good(below=u)
                to = u + math.log(0.5) if good is None else min(good, u + math.log(c.margin ** 2))
                u_next, reason = self._begin_descent(u, d, math.exp(to - u), "ringing: back off and verify")
            elif warning and self.state != "LOCKED":
                self._set_ceiling(u)
                good = self._verified_good(below=u)
                u_next = u + math.log(c.margin)
                if good is not None:
                    u_next = min(u_next, max(good, u + math.log(c.margin ** 2)))
                self.state, reason = "BRACKET", "first warning: back off"
            elif self.state == "LOCKED":
                u_next, reason = self._locked(d, u)
            elif self.state == "BRACKET":
                self._lock(n)
                reason = "settled below the first warning"
            else:                                     # CLIMB / RETUNE
                u_next, reason = self._climb(d, prev, u)
                if u_next <= u + 1e-9:
                    self._lock(n)
            if not ringing and d.res > 0 and d.res < self.res_min:
                self.res_min = d.res
                self._ref_lag = (u, max(lag_now, 1e-300))
        if self.state != "DESCEND":
            u_next = min(u_next, self.u_ceiling + 2 * math.log(c.margin) if self._ceiling_set else self.u_ceiling)
        u_next = self._clip(u_next)
        if (d.ok and self.state == "LOCKED" and self._needs_check(u_next) and abs(u_next - u) < c.lock_tol):
            self.settled_at = None
            u_next, reason = self._begin_descent(u, d, 0.5, "check before locking: half the gain", verify=True)
            u_next = self._clip(u_next)
        if self._lock_move:
            self._lock_move = False              # a move that ends in a lock: stays LOCKED
            self._still = 0
        elif abs(u_next - u) < c.lock_tol:
            self._still += 1
            if self._still >= c.lock_lines and self.state not in ("DESCEND", "START"):
                self._lock(n)
        else:
            self._still = 0
            self.settled_at = None
            if self.state == "LOCKED":
                self.state = "RETUNE"
        rec.update(state=self.state, u_next=u_next, reason=reason)
        self.hist.append(rec)
        self.log.append({"line": n, "gain": math.exp(u), "next_gain": math.exp(u_next), "state": self.state,
                         "reason": reason, **({k: getattr(d, k) for k in ("e_amp", "e_tr", "r_ring", "p_para",
                                                                         "lag_px", "res_share", "amp_hf", "inc_hf",
                                                                         "phase_flip")} if d.ok else {})})
        if u_next != u:
            self.u = u_next
        return self.g

    def _fast_loop(self, d):
        """The loop is already faster than a quarter of the cantilever's amplitude time (or the lag
        is below 0.1 px when that time is unknown): the ringing gain may be within a factor of 3."""
        tau = self._tau_loop(d)
        if tau is not None and self.tau_amp:
            return tau < self.cfg.fast_loop_ratio * self.tau_amp
        return d.lag_px < 0.1

    # -- climbing --------------------------------------------------------------------------------
    def _climb(self, d, prev, u, first=False):
        c = self.cfg
        if self.state not in ("CLIMB", "RETUNE"):
            self.state = "CLIMB"
        room = (self.u_ceiling + 2 * math.log(c.margin) - u) if self._ceiling_set else (self.u_hi - u)
        if self._climb_limit is not None:
            room = min(room, self._climb_limit - u)
        if room <= 0.02:
            return u, "at the safe ceiling"
        if d.res_share >= c.flat_share and not self._lag_dom(d):
            return u, "noise-dominated line: hold (flat guard)"
        deep = self._deep_factor(d, first)
        capped = self._ceiling_set                     # a warning or ringing was seen: small steps only
        if deep and not capped:
            tl = self._tau_loop(d)
            f, why = deep, (f"deep jump x{deep:.1f} (loop {tl * 1e3:.2g} ms)" if tl else f"deep jump x{deep:.1f} (untracked)")
        elif capped:
            f, why = c.f_slow, f"climb x{c.f_slow:.2f} (below a known limit)"
        else:
            lag_dom = self._lag_dom(d)
            stepped_up = prev is not None and u > prev["u"] + 1e-9
            falling = stepped_up and prev.get("res", 0) > 0 and d.res < c.res_fall * prev["res"]
            if lag_dom and first:
                f, why = c.f_first, f"first step x{c.f_first:.2f}"
            elif lag_dom and falling:
                lag_over_res = math.sqrt(max(1 - d.res_share ** 2, 0.0)) / max(d.res_share, 1e-6)
                f = min(c.f_fast, max(c.f_mid, math.sqrt(lag_over_res)))
                why = f"climb x{f:.2f} (lag-dominated, residual falling)"
                if self._fast_loop(d) and f > c.f_mid:
                    f, why = c.f_mid, f"climb x{c.f_mid:.2f} (loop already fast: small steps)"
            elif d.lag_px > 0 and d.res_share < 0.6 and d.res <= 1.1 * self.res_min:
                f, why = c.f_mid, f"climb x{c.f_mid:.2f} (lag measurable, residual not rising)"
            else:
                f, why = c.f_slow, f"climb x{c.f_slow:.2f} (near the top)"
        return u + min(math.log(f), room), why

    # -- descending ------------------------------------------------------------------------------
    def _descend(self, d, u, n):
        c = self.cfg
        D = self._desc
        D["pts"].append((u, d.res, d.e_amp))
        (u1, r1, _), (u2, r2, _) = D["pts"][-2], D["pts"][-1]
        drop = r1 / r2 if r2 > 0 else 1.0
        upper_resid = D.get("upper_share", 1.0) >= 0.8       # the higher gain's line was residual-dominated
        deep_under = (d.untracked or (d.lag_px >= 1.0 and d.lag_px > 1.5 * D.get("lag_px", 0.0)
                                      and d.res_share < 0.9))
        D["upper_share"], D["lag_px"] = d.res_share, max(d.lag_px, 0.0)
        if deep_under and not D["big"]:
            self.state = "CLIMB"
            return D["u_start"] + math.log(c.f_first), "lower gain made the loop lag more: climb from the start"
        if drop >= c.drop_more and not upper_resid:
            drop = 1.0                                         # lag mismatch shrinking, not ringing going away
        if drop >= c.drop_ring:
            D["big"] = True
            self._set_ceiling(u1)
        if drop >= c.drop_more:
            D["drop"] = True
            self._descended = True               # a gain above was unstable: no more deep jumps
            self._set_ceiling(u1)
        probes = len(D["pts"]) - 1
        lag_dom = self._lag_dom(d)
        if D.get("verify") and probes == 1 and not D["drop"]:
            self._checked = True                 # the lock gain is not ringing: go back and lock
            return self._lock_at(n, D["u_start"]), "check passed (no drop at half the gain): lock"
        prev_lag = D.get("lag_part", 0.0)
        D["lag_part"] = d.lag_share * d.trr
        lag_up = probes >= 1 and D["lag_part"] > 1.5 * prev_lag and d.lag_share >= 0.5
        # 1. nothing got quieter but the loop now lags more: the start was below the knee -> climb
        if not D["drop"] and not D["from_ring"] and (d.untracked or (lag_dom and lag_up)):
            self.state = "CLIMB"
            return D["u_start"] + math.log(c.f_first), "lower gain only added lag: climb from the start"
        # 2. still getting quieter: keep descending
        if drop >= c.drop_more and probes < c.max_probes and (drop >= c.drop_ring or
                                                               not (lag_dom and d.res_share < c.strong_lag)):
            return u + math.log(c.probe_more), f"residual fell x{drop:.1f}: lower still"
        # 3. no change yet: one more probe (ringing that saturates can look the same at two gains)
        if not D["drop"] and probes < 2:
            return u + math.log(c.probe_down), "no change: probe once more"
        if not D["drop"] and D["from_ring"] and probes < c.max_probes:
            return u + math.log(c.probe_more), "after ringing and still no drop: lower"
        # 4. the residual stopped falling: settle at the highest quiet gain, below the ceiling
        rmin = min(r for _, r, _ in D["pts"])
        if D["drop"] or D["from_ring"]:
            quiet = [uu for uu, rr, _ in D["pts"] if rr <= c.knee_tol * rmin and uu < self.u_ceiling - 1e-9]
            target = max(quiet) if quiet else u
            target = min(target, self.u_ceiling + 2 * math.log(c.margin))
            if lag_dom and target > u + 0.05:
                self.state = "CLIMB"
                self._climb_limit = target       # never above the highest gain the descent verified quiet
                return min(u + math.log(c.f_slow), target), "below the limit and lag-limited: small step up"
            self._checked = True                 # the descent itself compared lower gains
            return self._lock_at(n, target), "descent found the knee: hold below it"
        # 5. no drop over a x0.09 span and not after ringing: noise floor; the gain does not matter here
        self._checked = True
        return self._lock_at(n, D["u_start"]), "no change over a wide range (noise floor): back to the start gain"

    # -- locked ----------------------------------------------------------------------------------
    def _locked(self, d, u):
        c = self.cfg
        if self._lock_ref is None:
            self._lock_ref = {"res": max(d.res, 1e-300), "lag": max(d.lag_share * d.trr, 1e-300)}
            return u, "locked"
        ref = self._lock_ref
        x = math.log(max(d.res, 1e-300) / ref["res"])
        self._ph_res = max(0.0, self._ph_res + x - c.ph_delta)
        y = math.log(max(d.lag_share * d.trr, 1e-300) / ref["lag"])
        self._ph_lag = max(0.0, self._ph_lag + y - 0.5 * math.log(c.lag_regrow)) if self._lag_dom(d) else 0.0
        if self._ph_res > c.ph_h:
            self._ph_res = 0.0
            self._lock_ref = None
            if y > math.log(c.lag_explains) and d.lag_px > 0:     # rougher terrain, loop too slow for it
                self.state = "CLIMB"
                self._climb_limit = None
                self.res_min, self._ref_lag = max(d.res, 1e-300), (u, max(d.lag_share * d.trr, 1e-300))
                return u + math.log(c.f_first), "locked: new terrain (lag and residual up) -> re-climb"
            self._set_ceiling(u)
            return u + math.log(c.hold_cut), "locked: residual drifted up (change point) -> cut"
        if self._ph_lag > math.log(c.lag_regrow):
            self._ph_lag = 0.0
            self._lock_ref = None
            self.state = "CLIMB"
            self._climb_limit = None
            self.res_min, self._ref_lag = max(d.res, 1e-300), (u, max(d.lag_share * d.trr, 1e-300))
            return u + math.log(c.f_first), "locked: lag grew (new terrain) -> re-climb"
        return u, "locked"


CONTROL_CHANNELS = ["Height", "Amplitude", "Phase"]      # observable channels only
FALLBACK_GAIN_RANGE = (0.0, 100.0)                       # the twin's range when schema() has none


# ------------------------------------------------------------------------------------------------
# settings and limits
# ------------------------------------------------------------------------------------------------
def _num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _limits_from(d):
    """(lo, hi) from a schema entry in any of the usual spellings, else None."""
    if not isinstance(d, dict):
        return None
    for lo_k, hi_k in (("min", "max"), ("minimum", "maximum"), ("lo", "hi"), ("low", "high")):
        lo, hi = _num(d.get(lo_k)), _num(d.get(hi_k))
        if lo is not None and hi is not None and hi > lo:
            return lo, hi
    for k in ("limits", "range", "bounds"):
        v = d.get(k)
        if isinstance(v, (list, tuple)) and len(v) == 2:
            lo, hi = _num(v[0]), _num(v[1])
            if lo is not None and hi is not None and hi > lo:
                return lo, hi
        if isinstance(v, dict):
            r = _limits_from(v)
            if r:
                return r
    return None


def find_limits(schema, key="gain", group="scan"):
    """Search twin.schema() for the limits of one setting. Prefers an entry inside `group`.
    Accepts {group: {key: {min,max}}}, lists of {key|name|id: key, min, max}, and similar."""
    found = []

    def walk(node, path):
        if isinstance(node, dict):
            for k, v in node.items():
                p2 = path + (str(k).lower(),)
                if str(k).lower() == key and isinstance(v, dict):
                    r = _limits_from(v)
                    if r:
                        found.append((p2, r))
                walk(v, p2)
            ident = next((str(node[k]).lower() for k in ("key", "name", "id", "setting") if k in node), None)
            if ident in (key, f"{group}.{key}"):
                r = _limits_from(node)
                if r:
                    found.append((path, r))
        elif isinstance(node, (list, tuple)):
            for i, v in enumerate(node):
                walk(v, path + (str(i),))

    walk(schema, ())
    if not found:
        return None
    found.sort(key=lambda f: 0 if group in f[0] else 1)
    return found[0][1]


def _group(settings, name):
    g = settings.get(name) if isinstance(settings, dict) else None
    return dict(g) if isinstance(g, dict) else {}


# ------------------------------------------------------------------------------------------------
# the scan
# ------------------------------------------------------------------------------------------------


def _status(run):
    try:
        return str(run.state().get("status"))
    except Exception:                                        # noqa: BLE001
        return "unknown"


def _go_on(run, scan, last):
    """Ask for the next line. The twin may hold a run even after its last line, so next() is sent
    after the last line too; a refusal then only matters if the run is still running."""
    try:
        run.next(scan=scan)
    except Exception:                                        # noqa: BLE001  (afm_client.TwinError)
        if not last and _status(run) in RUNNING:
            raise
RISK_MARGIN = {"low": 0.7, "normal": 0.8, "high": 0.9}   # gain kept at margin x a gain that warned


def run_self_tuning_scan(twin, points=None, lines=None, scan_rate=None, scan_size=None, setpoint=None,
                         init_gain=None, auto_tune="auto", config: TunerConfig | None = None, risk="normal",
                         log=print, quiet=False):
    """Scan one image, tuning the integral gain line by line. Returns (run, metrics, trace_log).
    setpoint: amplitude setpoint as a fraction of the free amplitude (None: keep the twin's).
    auto_tune: 'on' runs twin.tune(auto=True) first, 'off' never, 'auto' only if untuned."""
    settings = twin.settings() or {}
    try:
        schema = twin.schema()
    except Exception as e:                                   # noqa: BLE001
        schema, _ = None, log(f"note: schema() failed ({e}); using the fallback gain range")
    lim = find_limits(schema, "gain") if schema else None
    g_lo, g_hi = lim if lim else FALLBACK_GAIN_RANGE
    scan, tune_g = _group(settings, "scan"), _group(settings, "tune")
    untuned = not (_num(scan.get("drive_freq")) or 0) > 0 or not (_num(scan.get("drive_amp")) or 0) > 0
    tune_info = {}
    if auto_tune == "on" or (auto_tune == "auto" and untuned):
        Acquisition(twin).idle()
        t = twin.tune(auto=True) or {}
        tune_info = {k: t.get(k) for k in ("f0", "q", "drive_frequency") if k in t}
        settings = twin.settings() or settings
        scan, tune_g = _group(settings, "scan"), _group(settings, "tune")

    g0 = _num(init_gain) if init_gain is not None else _num(scan.get("gain"))
    if g0 is None or g0 <= 0:
        g0 = math.sqrt(max(g_lo, g_hi * 1e-3) * g_hi)
    g0 = min(max(g0, g_lo), g_hi)
    t_target = _num(tune_g.get("t_target"))
    sp_volts = _num(scan.get("setpoint_ac"))
    req = {}
    for k, v in (("points", points), ("lines", lines), ("scan_rate", scan_rate), ("scan_size", scan_size)):
        if v is not None:
            req[k] = v
    if setpoint is not None and t_target:
        sp_volts = float(setpoint) * t_target
        req["setpoint_ac"] = sp_volts
    ratio = sp_volts / t_target if sp_volts and t_target else None      # A_sp / A_free (dimensionless)
    n_lines = int(req.get("lines") or _num(scan.get("lines")) or 64)
    # physics for the first jumps: pixel time and the cantilever's amplitude time Q / (pi f0)
    params = _group(settings, "params")
    rate = _num(req.get("scan_rate") or scan.get("scan_rate"))
    pts = _num(req.get("points") or scan.get("points"))
    dt_px = 1.0 / (2.0 * rate * pts) if rate and pts else None
    f0 = _num(tune_info.get("f0")) or _num(params.get("f0"))
    q = _num(tune_info.get("q")) or _num(params.get("Q"))
    tau_amp = q / (math.pi * f0) if f0 and q else None
    if config is None:
        config = TunerConfig(margin=RISK_MARGIN.get(risk, 0.8))

    tuner = GainTuner(g0, g_lo, g_hi, config=config, dt_px=dt_px, tau_amp=tau_amp)
    Acquisition(twin).idle()
    run = twin.image(hold=True, mode="AC Mode", gain=tuner.g, **req)
    if not quiet:
        log(f"gain limits {g_lo:g}..{g_hi:g} ({'schema' if lim else 'fallback'}); start gain {tuner.g:.4g}; "
            f"{n_lines} lines; setpoint ratio {f'{ratio:.3g}' if ratio else 'unknown'}; pixel time "
            f"{f'{dt_px * 1e3:.3g} ms' if dt_px else 'unknown'}; amplitude time {f'{tau_amp * 1e3:.3g} ms' if tau_amp else 'unknown'}")
        log(f"{'line':>4s} {'gain':>9s} {'state':>12s} {'e_amp':>8s} {'e_tr':>8s} {'r_ring':>7s} {'p_para':>7s} {'lag px':>8s}  next")
    trace_log, done, t0 = [], 0, time.time()
    try:
        for line in run.lines(channels=CONTROL_CHANNELS):
            D = getattr(line, "data", {}) or {}
            g_used = tuner.g
            try:
                d = diagnose(D["Height"]["Trace"], D["Height"]["Retrace"], D["Amplitude"]["Trace"],
                             D["Amplitude"]["Retrace"], D.get("Phase", {}).get("Trace"),
                             D.get("Phase", {}).get("Retrace"), setpoint=None, setpoint_ratio=ratio)
            except Exception:                                # noqa: BLE001  never stop the scan on bad data
                d = LineDiag()
            g_next = tuner.update(d)
            rec = dict(tuner.log[-1])
            rec.update(row=getattr(line, "line", None), number=getattr(line, "number", None))
            m = getattr(line, "metrics", None) or {}
            rec["twin_line_metrics"] = {k: m[k] for k in ("error_rms", "trace_retrace_rms") if k in m}  # logged, never used
            trace_log.append(rec)
            done += 1
            if not quiet:
                def f(k, w=8):
                    v = rec.get(k)
                    return f"{v:{w}.3g}" if isinstance(v, float) and math.isfinite(v) else f"{'-':>{w}s}"
                log(f"{done - 1:4d} {g_used:9.4g} {rec['state']:>12s} {f('e_amp')} {f('e_tr')} {f('r_ring', 7)} "
                    f"{f('p_para', 7)} {f('lag_px')}  {g_next:.4g}  {rec.get('reason', '')}")
            last = done >= n_lines
            _go_on(run, {"gain": float(g_next)}, last)
            if last:
                break
    finally:
        if done < n_lines or _status(run) in RUNNING:        # never leave a held run behind
            try:
                run.stop()
            except Exception:                                # noqa: BLE001
                pass
    try:
        metrics = run.metrics()
    except Exception as e:                                   # noqa: BLE001
        metrics = {"error": str(e)}
    gains = [r["gain"] for r in trace_log]
    settle = next((i for i in range(len(gains)) if all(abs(math.log(g / gains[-1])) < math.log(1.1)
                                                        for g in gains[i:])), None) if gains else None
    summary = {"lines_scanned": done, "settling_line": settle, "final_gain": tuner.g,
               "ringing_lines": tuner.ringing_lines, "gain_limits": [g_lo, g_hi],
               "error_rms": (metrics or {}).get("error_rms"),
               "trace_retrace_rms": (metrics or {}).get("trace_retrace_rms"),
               "seconds": round(time.time() - t0, 1), **({"tune": tune_info} if tune_info else {})}
    if isinstance(metrics, dict):
        metrics = dict(metrics, p4_summary=summary)
    if not quiet:
        log("summary: " + ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in summary.items()))
    return run, metrics, trace_log


# =============================================================================
# [P5]  p5_judge_ready | decision, acquisition, curve and image inference
# =============================================================================

"""Blind P5 inference. No network, instrument controls, true tip or sample labels."""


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


"""Acquisition shared by the blind entry and the development operator."""


SUCCESS = {"done", "finished", "complete", "completed", "success", "succeeded"}
TERMINAL = SUCCESS | {"failed", "error", "cancelled", "canceled", "stopped", "aborted"}
BUSY = {"running", "queued", "pending", "paused", "held", "stopping"}

SCAN_CONTROLS = (
    "mode",
    "scan_size",
    "aspect",
    "points",
    "lines",
    "scan_rate",
    "scan_angle",
    "phase_offset",
    "setpoint_ac",
    "gain",
    "drive_amp",
    "drive_freq",
    "frame",
)


def same(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (float, int)) and isinstance(b, (float, int)):
        return math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-20)
    return a == b


class Acquisition:
    """Run one requested measurement at a time. No settings writes or cleanup."""

    def __init__(self, twin):
        self.twin = twin
        self.blocked = False

    def block(self, message):
        self.blocked = True
        raise RuntimeError(message)

    def idle(self, minutes=0.0):
        if self.blocked:
            raise RuntimeError("session blocked, no further writes")
        if not math.isfinite(minutes) or minutes < 0:
            self.block("invalid idle wait")
        end = time.monotonic() + minutes * 60
        while True:
            try:
                runs = self.twin.runs()
                if not isinstance(runs, list):
                    raise TypeError
                statuses = [str(r["status"]).lower() for r in runs]
            except Exception:  # noqa: BLE001  Unknown client errors must block further writes.
                self.block("cannot verify run status")
            if any(s not in TERMINAL | BUSY for s in statuses):
                self.block("unknown run status")
            if not any(s in BUSY for s in statuses):
                return
            if time.monotonic() >= end:
                self.block("account is busy")
            time.sleep(min(3.0, max(0.0, end - time.monotonic())))

    def before(self):
        self.idle()

    def after(self, method, kwargs):
        """Development runs can add restoration checks here."""

    def acquire(self, method, folder, **kwargs):
        self.before()
        try:
            run = method(**kwargs)
            write_json(folder / "run.json", {"id": run.id})
            end = time.monotonic() + 3900
            while True:
                status = str(run.state()["status"]).lower()
                if status in TERMINAL:
                    break
                if status not in BUSY or time.monotonic() >= end:
                    self.block("run terminal status not confirmed")
                time.sleep(2.0)
        except BaseException:
            self.blocked = True
            raise
        self.after(method, kwargs)
        if status not in SUCCESS:
            raise RuntimeError("acquisition ended with status " + status)
        return run


def save_frame(run, folder, dx, dy, include_ac):
    """Save measured channels from one completed run, in both directions."""
    fields = [("Height", "height_m", "retrace_m")]
    if include_ac:
        fields.extend(
            [
                ("Amplitude", "amplitude_m", "retrace_amplitude_m"),
                ("Phase", "phase_deg", "retrace_phase_deg"),
            ]
        )
    arrays = {}
    for channel, forward, reverse in fields:
        arrays[forward] = np.asarray(run.image(channel, "Trace"), float)
        arrays[reverse] = np.asarray(run.image(channel, "Retrace"), float)
    np.savez_compressed(folder / "height.npz", **arrays, dx_m=dx, dy_m=dy)
    return arrays


def read_scan(twin):
    scan = twin.settings()["scan"]
    if scan.get("mode") != "AC Mode":
        raise Reject("current scan must be AC Mode")
    return {k: scan[k] for k in SCAN_CONTROLS if k in scan}


# ---------------------------------------------------------------------------
# Judged run (Dec 17): our own controls, and re-imaging when tracking is poor.
# Organisers: we pick setpoint and the other control parameters, not the scan
# size, and we may take our own images, curves and sweeps at test time.
# ---------------------------------------------------------------------------
JUDGE_FIXED = ("scan_size", "points", "lines", "aspect", "scan_angle", "mode", "frame")
SCAN_WRITES = ("gain", "scan_rate", "setpoint_ac", "phase_offset")
TUNE_WRITES = ("t_target", "t_percent")
# Lever from the drive frequency alone (no params read). Ranges around the twin presets.
LEVERS = (("AC240", 40e3, 100e3), ("AC160", 200e3, 450e3), ("AC55", 1.0e6, 2.5e6))
CRITICAL_GAIN = {"AC240": 45.0, "AC160": 50.0}   # v6 twin measurements (TWIN_CRITICAL_GAIN)
GAIN_START = 0.55                                 # fraction of the critical gain
# Live twin sweep 2026-12-17 (AC240, lamellar 1 um, 256 x 32, setpoint 0.8 V): trace-retrace rms
# gain 10: 1.55 nm at 1 Hz, 0.81 nm at 0.5 Hz; gain 24.75: 1.00 nm at 1 Hz, 0.55 nm at 0.5 Hz;
# gain 33.75 (0.75 of critical) oscillated: 49 nm at 1 Hz, 48 nm at 0.5 Hz. So re-imaging only
# slows the scan and never raises the gain.
TIP_SPEED_START = 2.0e-6                          # m/s; lamellar at 2 um/s and gain 10 failed, so this
                                                  # is a start for the re-image ladder, not a proven cap
RATE_RANGE = (0.1, 2.0)                           # lines per second
MAX_IMAGE_SIM_S = 300.0                           # one image: lines / rate at most this
IMAGE_BUDGET_SIM_S = 600.0                        # all images together
MAX_IMAGES = 3
SETPOINT_BAND = (0.5, 0.9)                        # setpoint / free amplitude
SETPOINT_FRACTION = 0.8


def infer_lever(drive_freq):
    try:
        f = float(drive_freq)
    except (TypeError, ValueError):
        return None
    for name, lo, hi in LEVERS:
        if lo <= f <= hi:
            return name
    return None


def read_tune(twin):
    """Only the tune group (free amplitude target). Never params, tip or sample."""
    tune = twin.settings()["tune"]
    return {k: tune[k] for k in TUNE_WRITES if k in tune}


def write_scan(guard, values):
    bad = set(values) - set(SCAN_WRITES)
    if bad or set(values) & set(JUDGE_FIXED):
        raise RuntimeError("refusing to write scan keys " + ", ".join(sorted(bad)))
    guard.idle()
    guard.twin.set(scan=dict(values))     # the server's answer is not read


def write_tune(guard, values):
    bad = set(values) - set(TUNE_WRITES)
    if bad:
        raise RuntimeError("refusing to write tune keys " + ", ".join(sorted(bad)))
    guard.idle()
    guard.twin.set(tune=dict(values))


def clip_rate(rate, lines):
    floor = max(RATE_RANGE[0], lines / MAX_IMAGE_SIM_S)
    return min(RATE_RANGE[1], max(math.ceil(floor * 10000) / 10000, rate))


def first_controls(scan, tune, lever):
    """Controls for the first image. Returns only keys that change."""
    lines = int(scan["lines"])
    size = float(scan["scan_size"])
    out = {}
    if lever in CRITICAL_GAIN:
        out["gain"] = round(GAIN_START * CRITICAL_GAIN[lever], 2)
    rate = TIP_SPEED_START / (2.0 * size)
    judges = float(scan.get("scan_rate", rate) or rate)
    out["scan_rate"] = min(judges, round(clip_rate(min(rate, judges), lines), 4))
    free_v = tune.get("t_target")
    sp = scan.get("setpoint_ac")
    try:
        free_v, sp = float(free_v), float(sp)
        if free_v > 0 and not SETPOINT_BAND[0] <= sp / free_v <= SETPOINT_BAND[1]:
            out["setpoint_ac"] = round(SETPOINT_FRACTION * free_v, 4)
    except (TypeError, ValueError):
        pass
    return {k: v for k, v in out.items() if not same(scan.get(k), v)}


def next_controls(current, lever, lines):
    """Half the scan rate. The gain is not raised (0.75 of critical oscillated on the twin)."""
    rate = float(current["scan_rate"])
    out = {"scan_rate": min(rate, round(clip_rate(0.5 * rate, lines), 4))}
    return {k: v for k, v in out.items() if not same(current.get(k), v)}


def take_frame(guard, folder, include_ac=False):
    """One image with the present settings. Arrays in metres, or a Reject."""
    scan = read_scan(guard.twin)
    points, lines = int(scan["points"]), int(scan["lines"])
    w = float(scan["scan_size"])
    left, right = map(float, str(scan["aspect"]).split(":"))
    if (not np.isfinite([left, right, w]).all() or min(left, right, w) <= 0
            or not 16 <= points <= 1024 or not 16 <= lines <= 512):
        raise Reject("unsupported frame or missing scan geometry")
    dx, dy = w / points, w * right / left / lines
    folder.mkdir(parents=True)
    write_json(folder / "scan.json", scan)
    run = guard.acquire(guard.twin.image, folder, hold=False)
    arrays = save_frame(run, folder, dx, dy, include_ac)
    if any(a.shape != (lines, points) or not np.isfinite(a).all() for a in arrays.values()):
        raise Reject("incomplete frame")
    changed = not same(scan, read_scan(guard.twin))
    return dict(height=arrays["height_m"], retrace=arrays["retrace_m"], dx=dx, dy=dy,
                scan=scan, changed_during=changed, folder=folder)


def acquire_images(guard, out, lever, max_images=MAX_IMAGES, log=print):
    """Set our controls, image, and re-image (at most max_images) until tracking passes.
    Returns the best-tracking frame and a record of every image."""

    scan = read_scan(guard.twin)
    tune = read_tune(guard.twin)
    lines = int(scan["lines"])
    controls = first_controls(scan, tune, lever)
    record, frames, spent = [], [], 0.0
    current = dict(scan)
    for i in range(max_images):
        cost = lines / float(controls.get("scan_rate", current["scan_rate"]))
        if spent + cost > IMAGE_BUDGET_SIM_S:
            record.append(dict(image=i + 1, skipped="time budget", projected_s=cost))
            break
        if controls:
            write_scan(guard, controls)
            current.update(controls)
        log(f"image {i + 1}: gain {current.get('gain')}, rate {current.get('scan_rate')} Hz, "
            f"setpoint {current.get('setpoint_ac')} V, about {cost:.0f} s of scan time")
        try:
            frame = take_frame(guard, out / f"image_{i + 1}")
        except Reject as exc:
            record.append(dict(image=i + 1, controls=dict(controls), error=str(exc)))
            break
        spent += cost
        mismatch, limit = tracking_mismatch_nm(frame["height"], frame["retrace"])
        relief = float(np.ptp(np.percentile(frame["height"] * 1e9, [2, 98])))
        entry = dict(image=i + 1, set=dict(controls), gain=current.get("gain"),
                     scan_rate=current.get("scan_rate"), setpoint_ac=current.get("setpoint_ac"),
                     mismatch_nm=mismatch, limit_nm=limit, relief_nm=relief,
                     passed=bool(mismatch is not None and mismatch <= limit),
                     settings_changed_during=frame["changed_during"])
        record.append(entry)
        frame.update(entry)
        frames.append(frame)
        log(f"  trace/retrace mismatch {mismatch:.2f} nm (limit {limit:.2f}), relief {relief:.1f} nm")
        if entry["passed"] or relief < 5.0:
            break       # tracked, or no relief for tracking to matter
        controls = next_controls(current, lever, lines)
        if not controls:
            break
    write_json(out / "images.json", dict(lever=lever, images=record, scan_time_s=spent))
    if not frames:
        return None, record
    best = min(frames, key=lambda f: (not f["passed"], (f["mismatch_nm"] or 1e9) / max(f["limit_nm"] or 1, 1e-9)))
    return best, record


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def checked(a, dim):
    a = np.asarray(a, float)
    require(a.ndim == dim and a.size and np.isfinite(a).all(), "invalid measured data")
    return a


def response(phi, r, phi0=90.0):
    # Both quadratures divided by the drive. This assumes phase lag in degrees.
    t, t0 = np.deg2rad(phi), np.deg2rad(phi0)
    return r * np.cos(t0) - np.cos(t), np.sin(t) - r * np.sin(t0)


def curve_signature(z, a, p):
    """AC240 near resonance, approach only, nm and degrees. No absolute height."""
    z, a, p = [checked(v, 1) for v in (z, a, p)]
    require(
        len(z) == len(a) == len(p) and len(z) >= 60 and z[0] > z[-1] and a.min() > 0, "bad approach"
    )
    n = max(8, len(a) // 20)
    a0, p0 = np.median(a[:n]), np.median(p[:n])
    require(
        14.6 < a0 < 15.4 and abs(p0 - 90) < 1 and np.ptp(a[:n]) < 0.5 and np.ptp(p[:n]) < 2,
        "requires a stable 15 nm free baseline near resonance",
    )
    r = a / a0
    c, s = response(p - p0 + 90, r)
    bands = []
    for lower, upper in ((0.60, 0.70), (0.70, 0.80), (0.80, 0.90)):
        sel = (r >= lower) & (r < upper) & (c > 0.04) & (s > 0)
        require(sel.sum() >= 6, "missing approach band")
        bands.append(float(np.median(s[sel] / c[sel])))
    return {
        "response": float(np.mean(bands)),
        "bands": bands,
        "free_nm": float(a0),
        "free_phase_deg": float(p0),
    }


def approach_signature(data):
    """Separate approach and return from the measured ZSensor reversal alone."""
    z, a, phase = (checked(data[k], 1) for k in ("ZSensor", "Amplitude", "Phase"))
    require(z.shape == a.shape == phase.shape, "different curve lengths")
    z, a = z * 1e9, a * 1e9
    turn = int(np.argmin(z))
    require(
        0.45 * len(z) < turn < 0.55 * len(z)
        and np.all(np.diff(z[: turn + 1]) < 0)
        and np.all(np.diff(z[turn:]) > 0)
        and max(abs(z[0] - z[turn] - 30), abs(z[-1] - z[turn] - 30)) < 1,
        "expected a single 30 nm approach and return",
    )
    return curve_signature(z[: turn + 1], a[: turn + 1], phase[: turn + 1])


def predict(t, model):
    shape = "sphere" if t < model["split"] else "punch"
    fit = model[shape]
    est = float(np.exp(fit["slope"] * t + fit["intercept"]))
    return {
        "shape": shape,
        "radius_nm": est,
        "beyond_training": bool(t < fit["lo"] or t > fit["hi"]),
    }


"""One AC approach curve after the images: shape, and radius inside the calibrated protocol.

Channels read: ZSensor, Amplitude, Phase (Deflection is legal but unused). The approach is
found from the ZSensor reversal alone. Calibration: 11 real AC240 curves at a 15 nm free
amplitude, drive at resonance, phase offset 0 (balanced_live_patched, see P5_JSON).
"""


CURVE_CHANNELS = ("ZSensor", "Amplitude", "Phase")
CURVE_SETUP = {
    "force_dist": 30e-9,
    "velocity": 2e-7,
    "trig_ratio": 0.3,
    "sample_rate": 2000,
    "lpf": 1000,
    "dwell": 0.0,
}
CALIBRATED_LEVER = "AC240"
FREE_NM = 15.0
TUNE_TARGET_RANGE = (0.05, 5.0)     # V
EXTRAPOLATION = 0.05                # response units past the calibrated range still reported


def measured_curve(run):
    # The official Run.force_curve decodes every column. Use its endpoint and float
    # decoder, selecting only the allowed columns first.
    data = run.twin._call("GET", f"/api/runs/{run.id}/curve")["data"]
    return {k: _f32(data[k]).astype(float) for k in CURVE_CHANNELS}


def take_curve(guard, folder):
    folder.mkdir(parents=True)
    run = guard.acquire(guard.twin.force_curve, folder, **CURVE_SETUP)
    data = measured_curve(run)
    np.savez_compressed(folder / "measured.npz", **data)
    return data


def approach(data):
    z = np.asarray(data["ZSensor"], float) * 1e9
    a = np.asarray(data["Amplitude"], float) * 1e9
    p = np.asarray(data["Phase"], float)
    if not (z.shape == a.shape == p.shape and z.size >= 60 and np.isfinite(z).all()
            and np.isfinite(a).all() and np.isfinite(p).all()):
        raise ValueError("invalid curve arrays")
    turn = int(np.argmin(z))
    if turn < 30:
        raise ValueError("no approach segment before the ZSensor reversal")
    return z[:turn + 1], a[:turn + 1], p[:turn + 1]


def baseline(data):
    _, a, p = approach(data)
    n = max(8, len(a) // 20)
    return float(np.median(a[:n])), float(np.median(p[:n]))


def loose_response(data):
    """S/C in the 0.6-0.9 amplitude band, phase taken relative to the free phase.
    No requirement on the free amplitude, so it is only a shape cue."""
    _, a, p = approach(data)
    n = max(8, len(a) // 20)
    a0, p0 = np.median(a[:n]), np.median(p[:n])
    if a0 <= 0:
        raise ValueError("no free amplitude")
    r = a / a0
    c, s = response(p - p0 + 90, r)
    sel = (r >= .6) & (r < .9) & (np.abs(c) > .04)
    if sel.sum() < 12:
        raise ValueError("too few points in the 0.6-0.9 amplitude band")
    return float(np.median(s[sel] / c[sel])), float(np.mean(c[sel] > 0))


AC240_T_TARGET_V = 0.275             # 15 nm free amplitude at the twin's 54.5 nm/V (AC240)


def retune(guard, t_target_v):
    """Free amplitude target in volts, drive at resonance (t_percent 0), phase offset 0."""
    t_v = float(np.clip(t_target_v, *TUNE_TARGET_RANGE))
    write_tune(guard, {"t_target": t_v, "t_percent": 0.0})
    write_scan(guard, {"phase_offset": 0.0})
    guard.idle()
    guard.twin.tune(auto=True)          # its answer is not read
    return t_v


def curve_estimate(guard, out, lever, cal):
    """Shape (and, inside the calibrated protocol, radius) from AC approach curves."""
    log = {}
    data = None
    if lever == CALIBRATED_LEVER:
        try:
            t_v = retune(guard, AC240_T_TARGET_V)
            data = take_curve(guard, out / "curve_1")
            a0, p0 = baseline(data)
            log["curve_1"] = dict(t_target_v=t_v, free_nm=a0, free_phase=p0)
            if abs(a0 - FREE_NM) > 0.3 and a0 > 0:
                t_v = retune(guard, t_v * FREE_NM / a0)       # measured sensitivity
                data = take_curve(guard, out / "curve_2")
                a0, p0 = baseline(data)
                log["curve_2"] = dict(t_target_v=t_v, free_nm=a0, free_phase=p0)
            sig = approach_signature(data)
            pred = predict(sig["response"], cal)
            lo = cal[pred["shape"]]["lo"] - EXTRAPOLATION
            hi = cal[pred["shape"]]["hi"] + EXTRAPOLATION
            within = lo <= sig["response"] <= hi
            return dict(status="estimated", calibrated=True, shape=pred["shape"],
                        radius_nm=pred["radius_nm"] if within else None,
                        response=sig["response"], beyond_training=pred["beyond_training"],
                        confidence="medium" if not pred["beyond_training"] else "low",
                        reason=("calibrated AC240 curve" if within
                                else "calibrated curve, response outside the radius range"),
                        diagnostics=log)
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            log["calibrated_failed"] = str(exc)
    if data is None:
        data = take_curve(guard, out / "curve_loose")
    value, attractive = loose_response(data)
    shape = "punch" if value > cal["split"] else "sphere"
    log["attractive_fraction"] = attractive
    return dict(status="shape_only", calibrated=False, shape=shape, radius_nm=None,
                response=value, confidence="low",
                reason="uncalibrated curve shape (lever or protocol outside calibration)",
                diagnostics=log)


"""Height-only period folding, adapted from the team's p5_fold_test.
Inputs: registered height images in nm. No instrument, sample labels or truth channels.
A symmetric trapezoid's wall slope and a cone's slope cannot always be separated.
Fit the shallower observable slope directly. A punch has a flat plateau of unknown
width, so its radius is not a free parameter in the linear-edge alternative.
"""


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


"""Image-only P5 morphology from the team v6.1 evaluator, detached from the twin runner."""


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
       # the twin's tip shapes (Parameters/Lever & tip/tip_shape)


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


TOP_KEYS = ("status", "shape", "radius_nm", "half_angle_deg", "confidence", "route", "reason")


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
                # The final radius is now estimated even if the image alone returned a prior.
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
            cal = P5_CAL["curve"]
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


# =============================================================================
# [DATA]  Embedded model inputs | plain JSON and CSV
# =============================================================================

SELECTION_JSON = r'''{
  "archive_sha256": "7b7a9c6cae13fbba37442f500dcdf3adedc40caadc47c5364d7a9a6ce9d5399e",
  "engine_sha256": "de64b508a4cc88cf0a73547caa1a6dcdd513d83f2e3d1f0f92712a6da2662969",
  "p1": {
    "controller": "ppo:R1:s1",
    "checkpoint": "p1/runs/R1/v6_t1_L10_s1/best_ckpt/actor.json",
    "steps": 175000,
    "start": {
      "setpoint": 0.6,
      "A0_nm": 20.0,
      "rate": 1.0
    },
    "limit_nN": 8.0
  },
  "p3": {
    "controller": "fixed+reflex@10",
    "start": {
      "setpoint": 0.85,
      "A0_nm": 20.0,
      "rate": 2.0
    },
    "limit_nN": 10.0
  },
  "p2": {
    "controller": "GP + recovery",
    "confirmation_lines": 8,
    "settings": 320,
    "tasks": 43
  },
  "p5": {
    "controller": "Blind tip estimation",
    "source": "p5_judge_ready",
    "max_images": 3,
    "curve": true
  },
  "p4": {
    "controller": "Line-by-line integral gain tuning",
    "source": "P4_files_v2",
    "risk": "normal"
  }
}'''


P5_JSON = r'''{
  "image": {
    "sphere": {
      "slope": -8.959227246998527,
      "intercept": 6.868859749166894,
      "lo": 0.34048303502093186,
      "hi": 0.50875954768218
    },
    "punch": {
      "slope": -6.785040932233861,
      "intercept": 10.196383140991836,
      "lo": 0.9434667076195218,
      "hi": 1.1644358145442009
    },
    "split": 0.7261131276508509,
    "pitch_nm": 183.55715744435216
  },
  "curve": {
    "sphere": {
      "slope": -8.1214,
      "intercept": 6.5686,
      "lo": 0.338,
      "hi": 0.527
    },
    "punch": {
      "slope": -4.6318,
      "intercept": 8.4197,
      "lo": 0.975,
      "hi": 1.313
    },
    "split": 0.751,
    "model": "ln(radius_nm) = slope * S/C + intercept, per shape; shape = punch if S/C > split",
    "protocol": "AC240, free amplitude 15 nm (t_target 0.275 V), autotune at t_percent 0, phase_offset 0, CURVE_SETUP 30 nm at 200 nm/s, S/C median over amplitude bands 0.6-0.7, 0.7-0.8, 0.8-0.9",
    "fitted_on": "balanced_live_patched trial_00 to trial_10 raw.npz (11 real twin curves, AC240; sphere 10/25/45 nm and punch 10/25/45 nm; 10 lamellar, 1 flat)",
    "leave_one_out": "shape 11/11; radius median |error| 4.8% (one curve out), 7.8% (whole radius level out, max 43%)"
  }
}'''


P2_JSON = r'''{
 "hyper": {
  "Lt": 0.1269984565869442,
  "Lr": 0.3583647990424121,
  "shared": 0.924054227958663,
  "s_margin": 12.531521449386751,
  "s_force": 0.695877315027785,
  "n_margin": 8.0,
  "n_force": 0.20827582795800315,
  "offset": 0.8506668623137806,
  "shift_sd": 0.4
 },
 "loglik": -819.2289000998196,
 "rows": 320,
 "tasks": 43
}'''


P2_CSV = r'''task,probe,tap_nm,ratio,rep,phase99,peak_nN,max_nN,median_nN,min_nN,tr_nm,err_nm
AC240|stiff/soft,AC240,60.005,0.4,67.8,137.3,48.427,51.13,19.275,-9.932,0.36277,0.12246
AC240|stiff/soft,AC240,60.005,0.4,67.6,137.5,45.407,46.39,19.44,-9.772,0.37421,0.11578
AC240|stiff/soft,AC240,60.005,0.4,67.2,137.4,52.377,57.81,19.475,-9.707,0.40787,0.11239
AC240|stiff/soft,AC240,60.005,0.4,67.8,137.4,44.94,47.22,19.31,-9.604,0.37951,0.11747
AC240|stiff/soft,AC240,60.005,0.5,66.8,132.4,47.437,47.56,18.75,-10.03,0.37189,0.11216
AC240|stiff/soft,AC240,60.005,0.5,67,132.4,48.01,48.83,18.48,-9.957,0.35399,0.10945
AC240|stiff/soft,AC240,60.005,0.5,64.6,132.4,48.09,48.63,18.805,-9.997,0.52186,0.11236
AC240|stiff/soft,AC240,60.005,0.5,66.4,132.4,49.22,50.14,18.72,-10.17,0.37505,0.10893
AC240|stiff/soft,AC240,60.005,0.6,28.8,127.2,44.377,45.71,4.628,-9.558,1.4559,0.12939
AC240|stiff/soft,AC240,60.005,0.6,21,127.2,47.01,48.67,3.8205,-9.478,1.0167,0.13061
AC240|stiff/soft,AC240,60.005,0.6,26.8,127.2,48.75,53.15,4.668,-9.349,1.204,0.13243
AC240|stiff/soft,AC240,60.005,0.6,18.6,127.2,46.61,47.08,3.836,-9.622,0.96475,0.12269
AC240|stiff/soft,AC240,60.005,0.7,5,121.6,38.993,39.59,2.1215,-9.027,0.55414,0.12105
AC240|stiff/soft,AC240,60.005,0.7,5,121.6,38.237,39.43,3.2085,-9.025,0.52333,0.12736
AC240|stiff/soft,AC240,60.005,0.7,5.4,121.6,39.067,39.37,3.137,-9.043,0.52065,0.12416
AC240|stiff/soft,AC240,60.005,0.7,5,121.6,40.88,43.12,3.2465,-9.063,0.52516,0.12283
AC240|stiff/soft,AC240,60.005,0.8,0.8,115.3,29.44,29.67,2.222,-9.222,0.48658,0.12293
AC240|stiff/soft,AC240,60.005,0.8,0.8,115.3,32.483,38.89,1.584,-9.441,0.47489,0.12135
AC240|stiff/soft,AC240,60.005,0.8,0.8,115.3,30.4,30.73,1.223,-9.174,0.43758,0.12347
AC240|stiff/soft,AC240,60.005,0.8,0.6,115.3,29.36,31.07,1.399,-9.208,0.47118,0.12083
AC240|stiff/soft,AC240,70.005,0.15002,68.6,146.7,80.483,95.24,19.055,-8.551,0.64068,0.16165
AC240|stiff/soft,AC240,70.005,0.15002,68.8,146.9,59.513,61.75,19.185,-8.324,0.59079,0.14165
AC240|stiff/soft,AC240,70.005,0.15002,68.4,146.8,66.447,69.55,19.225,-8.285,0.49307,0.1366
AC240|stiff/soft,AC240,70.005,0.15002,69,146.9,67.067,70.35,19.07,-8.34,0.60143,0.14159
AC240|stiff/soft,AC240,70.005,0.2,69.4,144.9,66.863,70.4,20.995,-9.488,0.63576,0.13902
AC240|stiff/soft,AC240,70.005,0.2,69,144.9,63.067,65.14,20.76,-9.392,0.76114,0.14507
AC240|stiff/soft,AC240,70.005,0.2,68.6,144.8,78.597,90.91,21.01,-9.344,0.61359,0.13521
AC240|stiff/soft,AC240,70.005,0.2,70.6,144.9,79.65,84.15,20.92,-9.446,0.6604,0.139
AC240|stiff/soft,AC240,70.005,0.24998,70,142.5,73.49,89.66,22.06,-10.12,0.88087,0.1421
AC240|stiff/soft,AC240,70.005,0.24998,69.8,142.5,87.313,107.6,22.215,-10.22,0.79929,0.13778
AC240|stiff/soft,AC240,70.005,0.24998,68.8,142.5,78.423,99.81,21.985,-10.15,0.79955,0.14343
AC240|stiff/soft,AC240,70.005,0.24998,69.6,142.5,90.813,122.5,22.065,-10.34,0.70457,0.13878
AC240|stiff/soft,AC240,70.005,0.29996,69.4,140,65.157,67.12,22.87,-10.99,0.78621,0.13118
AC240|stiff/soft,AC240,70.005,0.29996,69.8,140.1,77.44,107.5,22.89,-10.92,0.77439,0.134
AC240|stiff/soft,AC240,70.005,0.29996,69.2,140,65.47,70.54,22.865,-10.99,0.79097,0.12833
AC240|stiff/soft,AC240,70.005,0.29996,69,140,81.29,110.9,22.82,-10.92,0.82417,0.13246
AC240|stiff/soft,AC240,70.005,0.4,68.4,135.1,72.563,89.65,23.78,-11.95,0.70454,0.1349
AC240|stiff/soft,AC240,70.005,0.4,68.8,135.2,61.407,62.96,23.6,-11.91,0.59316,0.12534
AC240|stiff/soft,AC240,70.005,0.4,68.6,135.2,76.847,98.58,23.6,-11.96,0.53793,0.12027
AC240|stiff/soft,AC240,70.005,0.4,68.6,135.1,62.777,68.28,23.69,-11.94,0.66069,0.12601
AC240|stiff/soft,AC240,80.006,0.3,99.6,86.803,157.47,157.7,26.24,-12.45,0.2294,0.12885
AC240|stiff/soft,AC240,80.006,0.3,99.6,86.471,157.17,170.9,26.32,-12.49,0.22959,0.13011
AC240|stiff/soft,AC240,80.006,0.3,99.4,88.375,154.27,157.3,26.36,-12.51,0.23221,0.12835
AC240|stiff/soft,AC240,80.006,0.3,99.4,89.181,134.53,154.4,26.355,-12.35,0.22313,0.12594
AC240|stiff/soft,AC240,80.006,0.4,99.2,89.098,155.7,158.1,27.52,-13.91,0.23199,0.12573
AC240|stiff/soft,AC240,80.006,0.4,98.6,92.112,150.83,155.8,27.23,-13.86,0.22849,0.12667
AC240|stiff/soft,AC240,80.006,0.4,98.6,91.254,150.3,156.6,27.405,-13.77,0.23045,0.12798
AC240|stiff/soft,AC240,80.006,0.4,98.2,91.467,163,166.3,27.33,-13.79,0.23138,0.12678
AC240|stiff/soft,AC240,80.006,0.5,75.4,97.799,126.03,131.2,27.405,-14.48,0.23512,0.12423
AC240|stiff/soft,AC240,80.006,0.5,74,98.919,127.63,136.3,27.555,-14.46,0.23437,0.12456
AC240|stiff/soft,AC240,80.006,0.5,74.6,98.694,128.6,132.9,27.325,-14.48,0.22711,0.12495
AC240|stiff/soft,AC240,80.006,0.5,73.2,100.9,139.03,144.5,27.23,-14.55,0.23644,0.12339
AC240|stiff/soft,AC240,80.006,0.6,69,120.3,65.657,68.7,26.305,-14.46,0.42758,0.1155
AC240|stiff/soft,AC240,80.006,0.6,68.8,120.1,69.817,84.31,26.365,-14.48,0.39219,0.11573
AC240|stiff/soft,AC240,80.006,0.6,68.8,120.4,57.507,59.35,26.175,-14.55,0.39545,0.11239
AC240|stiff/soft,AC240,80.006,0.6,68.6,120.2,72.79,89.81,26.24,-14.41,0.42385,0.11767
AC240|stiff/soft,AC240,80.006,0.65,68.4,120.8,54.127,55.26,25.26,-14.12,0.40199,0.11578
AC240|stiff/soft,AC240,80.006,0.65,68.4,120.8,58.307,63.96,24.985,-13.99,0.38796,0.10884
AC240|stiff/soft,AC240,80.006,0.65,68,120.8,57.36,59.8,25.005,-14.04,0.35917,0.11022
AC240|stiff/soft,AC240,80.006,0.65,68.2,120.8,54.25,55.27,25.3,-13.99,0.38771,0.11027
AC240|stiff/soft,AC240,100.01,0.3,100,67.992,219.77,221.3,32.965,-14.73,0.26231,0.1411
AC240|stiff/soft,AC240,100.01,0.3,100,67.002,215.87,221.7,32.88,-14.99,0.26323,0.13962
AC240|stiff/soft,AC240,100.01,0.3,100,67.881,214.97,218.2,33.3,-14.62,0.26613,0.14114
AC240|stiff/soft,AC240,100.01,0.3,100,67.162,198.63,216.4,33.03,-14.76,0.27433,0.13787
AC240|stiff/soft,AC240,100.01,0.4,100,70.54,221.03,227.3,34.595,-16.92,0.26769,0.13717
AC240|stiff/soft,AC240,100.01,0.4,100,71.4,222.17,227.4,34.28,-16.69,0.25674,0.13808
AC240|stiff/soft,AC240,100.01,0.4,100,71.24,219.67,227.8,34.57,-16.44,0.26533,0.13844
AC240|stiff/soft,AC240,100.01,0.4,100,70.91,223.2,225.2,34.47,-16.54,0.26492,0.14
AC240|stiff/soft,AC240,100.01,0.5,100,76.772,208.9,209.8,34.625,-18.08,0.26966,0.13711
AC240|stiff/soft,AC240,100.01,0.5,100,75.642,199.6,203.5,34.865,-17.93,0.26292,0.13465
AC240|stiff/soft,AC240,100.01,0.5,100,75.82,208.2,212.3,34.505,-18.01,0.27392,0.13553
AC240|stiff/soft,AC240,100.01,0.5,100,76.245,217.67,222.5,34.57,-17.84,0.27303,0.13867
AC240|stiff/soft,AC240,100.01,0.6,100,84.991,186.8,187.8,33.71,-18.66,0.25576,0.13174
AC240|stiff/soft,AC240,100.01,0.6,100,85.243,186.1,197.1,33.765,-18.6,0.24842,0.13178
AC240|stiff/soft,AC240,100.01,0.6,100,84.612,183.8,191.5,33.605,-18.58,0.25713,0.12916
AC240|stiff/soft,AC240,100.01,0.6,100,85.301,186.17,190.6,33.79,-18.44,0.25884,0.13228
AC240|stiff/soft,AC240,100.01,0.69973,70.4,97.8,125.33,132.8,31.55,-18.17,0.22931,0.1244
AC240|stiff/soft,AC240,100.01,0.69973,70.2,97.681,116.53,124.2,31.27,-17.84,0.23091,0.12349
AC240|stiff/soft,AC240,100.01,0.69973,71,97.194,133.97,138.3,31.495,-18.23,0.23742,0.12363
AC240|stiff/soft,AC240,100.01,0.69973,70.2,98.161,127.47,131.5,31.45,-17.97,0.22493,0.1232
AC240|stiff/soft,AC240,89.98,0.5001,100,83.433,171.5,177.2,31.22,-16.4,0.2408,0.12878
AC240|stiff/soft,AC240,89.98,0.5001,100,84.114,177.7,188.3,30.98,-16.43,0.24964,0.13058
AC240|stiff/soft,AC240,89.98,0.5001,100,83.419,178.43,181,31.14,-16.42,0.24512,0.12919
AC240|stiff/soft,AC240,89.98,0.5001,100,84.91,171,180.4,31.27,-16.27,0.23589,0.12923
AC240|stiff/soft,AC240,89.98,0.5001,100,85.734,180.13,183.1,31.18,-16.19,0.15272,0.065872
AC240|stiff/soft,AC240,89.98,0.5001,100,84.67,174.9,182.2,31.39,-16.16,0.14803,0.065251
AC240|stiff/soft,AC240,89.98,0.5001,100,84.035,176.07,183.4,31.255,-16.18,0.15125,0.06544
AC240|stiff/soft,AC240,89.98,0.5001,100,84.08,174.7,175.2,31.52,-16.37,0.14541,0.064686
AC240|stiff/soft,AC240,89.98,0.5001,100,87.087,179.93,186.3,31.515,-16.6,0.14425,0.033553
AC240|stiff/soft,AC240,89.98,0.5001,100,84.234,183.23,187.9,31.66,-16.77,0.14214,0.033024
AC240|stiff/soft,AC240,89.98,0.5001,100,84.151,175.67,180.6,31.73,-16.34,0.13999,0.033229
AC240|stiff/soft,AC240,89.98,0.5001,100,84.736,172.73,174,31.375,-16.12,0.14205,0.032982
AC240|stiff/soft,AC240,89.98,0.5001,100,86.28,184.57,188.4,31.745,-16.9,0.2374,0.01764
AC240|stiff/soft,AC240,89.98,0.5001,100,83.982,195.2,202.6,32,-17.04,0.2342,0.017214
AC240|stiff/soft,AC240,89.98,0.5001,100,84.975,187.17,190.8,31.785,-16.87,0.23951,0.016934
AC240|stiff/soft,AC240,89.98,0.5001,100,83.711,188.93,195.8,31.875,-16.99,0.23981,0.016893
AC240|sinusoidal,AC240,60.005,0.2,100,55.801,56.673,57.53,50.925,-5.592,0.080833,0.050696
AC240|sinusoidal,AC240,60.005,0.2,100,56.282,57.52,58.35,51.21,-5.618,0.081371,0.050672
AC240|sinusoidal,AC240,60.005,0.4,100,58.62,63.63,64.86,55.775,-6.713,0.082492,0.05063
AC240|sinusoidal,AC240,60.005,0.4,100,58.401,64.497,66.14,55.705,-6.715,0.084628,0.051896
AC240|sinusoidal,AC240,60.005,0.5,100,64.88,64.003,65.55,55.495,-7.364,0.083744,0.05237
AC240|sinusoidal,AC240,60.005,0.5,100,64.6,63.81,65.03,55.58,-7.372,0.083162,0.05022
AC240|sinusoidal,AC240,60.005,0.6,100,75.371,64.347,65.26,53.045,-8.024,0.083818,0.051918
AC240|sinusoidal,AC240,60.005,0.6,100,74.873,64.06,65.89,52.885,-8.043,0.082176,0.050407
AC240|sinusoidal,AC240,60.005,0.7,0,121.7,4.934,4.957,2.455,-8.159,0.31167,0.09011
AC240|sinusoidal,AC240,60.005,0.7,0.2,121.7,64.387,103.4,2.2095,-8.44,0.33498,0.085408
AC240|sinusoidal,AC240,60.005,0.8,0,115.4,4.057,4.068,1.2935,-7.954,0.21599,0.071319
AC240|sinusoidal,AC240,60.005,0.8,0,115.3,4.1553,4.247,1.414,-7.905,0.22528,0.072506
AC240|sinusoidal,AC240,40.003,0.2,0,144.2,1.3387,1.346,-0.00086625,-4.04,0.22715,0.10746
AC240|sinusoidal,AC240,40.003,0.2,0,144.3,1.4253,1.444,-0.00084935,-4.156,0.23747,0.099539
AC240|sinusoidal,AC240,40.003,0.3,0,142.4,1.871,1.907,-0.00045315,-4.574,0.2294,0.10038
AC240|sinusoidal,AC240,40.003,0.3,0,142.5,1.9383,1.982,-0.00047045,-4.569,0.23108,0.098397
AC240|sinusoidal,AC240,40.003,0.4,0,138.6,2.2953,2.328,-0.00026735,-5.017,0.24141,0.09916
AC240|sinusoidal,AC240,40.003,0.4,0,138.6,2.1633,2.166,-0.00027835,-4.953,0.21923,0.086764
AC240|sinusoidal,AC240,40.003,0.5,0,133.9,2.3833,2.409,-0.0001903,-5.22,0.22109,0.082681
AC240|sinusoidal,AC240,40.003,0.5,0,133.9,2.4223,2.467,-0.00019515,-5.193,0.21023,0.083577
AC240|sinusoidal,AC240,40.003,0.6,0,128.2,2.3033,2.337,-0.0001253,-5.362,0.21135,0.074055
AC240|sinusoidal,AC240,40.003,0.6,0,128.3,2.3513,2.529,-0.0001315,-5.48,0.18793,0.073726
AC240|sinusoidal,AC240,40.003,0.7,0,121.8,1.686,1.718,-0.00010095,-5.399,0.12126,0.054491
AC240|sinusoidal,AC240,40.003,0.7,0,121.8,1.7573,1.803,-9.632e-05,-5.413,0.12095,0.054964
AC160|stiff/soft,AC160,24.996,0.3,0.6,125.8,18.12,18.57,3.0105,-25.02,0.67313,0.19394
AC160|stiff/soft,AC160,24.996,0.3,0.6,125.8,17.98,18.62,3.024,-24.36,0.75557,0.18847
AC160|stiff/soft,AC160,24.996,0.4,0.2,125.4,19.93,20.26,3.481,-27.31,0.75928,0.17887
AC160|stiff/soft,AC160,24.996,0.4,0.2,125.3,20.3,21.23,3.4915,-26.84,0.80989,0.20228
AC160|stiff/soft,AC160,24.996,0.5,0,123.1,20.217,21.73,3.778,-28.68,0.78809,0.1903
AC160|stiff/soft,AC160,24.996,0.5,0,123,22.43,23.73,3.7955,-27.53,0.84754,0.18527
AC160|stiff/soft,AC160,24.996,0.6,0,119.4,20.293,21.34,3.902,-29.6,0.77657,0.19238
AC160|stiff/soft,AC160,24.996,0.6,0,119.3,19.883,21.14,3.8725,-30.02,0.83195,0.19493
AC160|stiff/soft,AC160,24.996,0.7,0,114.5,16.09,16.22,4.0995,-30.41,0.87678,0.20833
AC160|stiff/soft,AC160,24.996,0.7,0,114.5,16.267,16.34,4.08,-30.96,0.83989,0.21024
AC160|stiff/soft,AC160,24.996,0.8,0,108.5,15.58,15.94,4.1505,-31.53,1.0384,0.21196
AC160|stiff/soft,AC160,24.996,0.8,0,108.5,15.387,15.5,4.169,-31.45,0.95973,0.21278
AC160|stiff/soft,AC160,59.998,0.3,1.8,134.8,38.44,38.72,15.44,-38.65,0.60735,0.17483
AC160|stiff/soft,AC160,59.998,0.3,2,135.1,35.813,39.27,15.655,-39.96,0.60895,0.17819
AC160|stiff/soft,AC160,59.998,0.4,1.4,133.7,46.127,51.78,16.095,-46.24,0.65949,0.17998
AC160|stiff/soft,AC160,59.998,0.4,1.6,133.6,42.083,45.13,16.185,-44.66,0.68964,0.18482
AC160|stiff/soft,AC160,59.998,0.5,1.2,130.2,49.537,56,14.385,-50.64,0.6883,0.17773
AC160|stiff/soft,AC160,59.998,0.5,1,130.2,44.04,48.44,12.61,-50.52,0.69151,0.18184
AC160|stiff/soft,AC160,59.998,0.6,0.8,125.5,47.9,50.49,11.24,-53.69,0.70593,0.17839
AC160|stiff/soft,AC160,59.998,0.6,0.8,125.5,45.83,47.36,10.775,-54.12,0.7338,0.17689
AC160|stiff/soft,AC160,59.998,0.6998,0.8,119.9,50.22,50.7,10.88,-56.58,0.73148,0.18401
AC160|stiff/soft,AC160,59.998,0.6998,0.8,119.9,49.887,50.14,10.965,-57.71,0.75542,0.17954
AC160|stiff/soft,AC160,59.998,0.79987,0.6,112.9,49.76,50.7,10.75,-57.56,0.7597,0.18192
AC160|stiff/soft,AC160,59.998,0.79987,0.8,112.9,53.057,53.37,10.755,-58.78,0.81116,0.18431
AC160|stiff/soft,AC160,120,0.2,18.6,100.3,68.04,68.74,40.595,-53.61,0.36985,0.14579
AC160|stiff/soft,AC160,120,0.2,17.8,100.6,67.783,69.66,40.785,-62.47,0.37806,0.15059
AC160|stiff/soft,AC160,120,0.3,41.2,99.772,78.433,79.74,55.19,-71.14,0.40777,0.15366
AC160|stiff/soft,AC160,120,0.3,41.4,100.2,81.23,83.17,55.095,-69.93,0.39838,0.14839
AC160|stiff/soft,AC160,120,0.39993,41.8,99.082,88.88,89.46,64.285,-79.48,0.40985,0.15199
AC160|stiff/soft,AC160,120,0.39993,42.6,99.82,90.317,91.2,63.975,-80.56,0.40568,0.15165
AC160|stiff/soft,AC160,120,0.5,29.6,99.829,92.713,93.27,67.235,-89.2,0.4059,0.14913
AC160|stiff/soft,AC160,120,0.5,31.4,100.3,94.337,95.63,67.115,-89.72,0.43319,0.1575
AC160|stiff/soft,AC160,120,0.60007,5.2,100.8,96.473,99.57,70.35,-95.04,0.4332,0.15341
AC160|stiff/soft,AC160,120,0.60007,5.6,101.5,90.483,93.63,70.35,-95.07,0.43736,0.15794
AC160|stiff/soft,AC160,120,0.70013,2.8,101.3,90.903,92.34,69.64,-97.4,0.43871,0.15991
AC160|stiff/soft,AC160,120,0.70013,3,101.5,91.88,93.08,69.555,-97.37,0.44594,0.15867
AC160|stiff/soft,AC160,120,0.79987,2.4,101.9,89.933,92.38,63.68,-92.8,0.54662,0.16417
AC160|stiff/soft,AC160,120,0.79987,2.4,101.8,90.743,94.43,63.645,-92.79,0.58647,0.17397
AC160|stiff/soft,AC160,200.01,0.19992,100,85.812,117.2,122,89.495,-96.19,0.45998,0.16811
AC160|stiff/soft,AC160,200.01,0.19992,100,85.92,129.27,134.7,89.235,-115.5,0.47119,0.17616
AC160|stiff/soft,AC160,200.01,0.29998,100,82.6,138.57,140.9,115.15,-116.6,0.51523,0.17517
AC160|stiff/soft,AC160,200.01,0.29998,100,82.753,141.7,144.1,115.6,-120.5,0.50142,0.17076
AC160|stiff/soft,AC160,200.01,0.40004,100,81.6,168,168.2,133.7,-137,0.5189,0.17199
AC160|stiff/soft,AC160,200.01,0.40004,100,82.552,164.77,165.9,133.6,-135.3,0.52681,0.17412
AC160|stiff/soft,AC160,200.01,0.5001,100,82.474,186.2,192.9,146.5,-147.2,0.51994,0.17161
AC160|stiff/soft,AC160,200.01,0.5001,100,82.474,189.37,190.7,146.35,-147.1,0.52611,0.17534
AC160|stiff/soft,AC160,200.01,0.59996,100,84.042,200.47,201,153.1,-149,0.52534,0.17121
AC160|stiff/soft,AC160,200.01,0.59996,100,84.061,200.3,203.3,153.1,-146.2,0.55563,0.17457
AC160|stiff/soft,AC160,200.01,0.70002,100,87.971,206.73,211.8,149.65,-154.8,0.50676,0.16435
AC160|stiff/soft,AC160,200.01,0.70002,100,87.841,209,211.2,149.7,-152.9,0.50192,0.16302
AC160|stiff/soft,AC160,200.01,0.80008,98,91.584,158.9,163.4,130.65,-145.4,0.51115,0.16009
AC160|stiff/soft,AC160,200.01,0.80008,98,91.95,163.27,166,130.4,-149.3,0.51807,0.1614
AC160|sinusoidal,AC160,24.996,0.3,0,126.1,7.9093,8.115,2.9855,-18.4,0.09833,0.058503
AC160|sinusoidal,AC160,24.996,0.3,0,126.2,8.057,9.25,3.0155,-18.22,0.10217,0.061183
AC160|sinusoidal,AC160,24.996,0.5,0,123.2,10.223,10.45,3.7565,-24.25,0.10368,0.059451
AC160|sinusoidal,AC160,24.996,0.5,0,123.4,10.083,10.57,3.779,-23.94,0.11395,0.063739
AC160|sinusoidal,AC160,24.996,0.7,0,114.7,12.89,12.95,4.077,-29.03,0.10166,0.058461
AC160|sinusoidal,AC160,24.996,0.7,0,114.7,12.673,13.46,4.0775,-28.94,0.097984,0.060153
AC160|sinusoidal,AC160,24.996,0.8,0,108.7,13.517,13.86,4.168,-30.79,0.10093,0.059946
AC160|sinusoidal,AC160,24.996,0.8,0,108.7,13.057,13.28,4.133,-30.57,0.10906,0.060427
AC160|sinusoidal,AC160,24.996,0.9,0,101.3,13.927,14.48,4.363,-32.49,0.1029,0.058925
AC160|sinusoidal,AC160,24.996,0.9,0,101.3,13.823,14.7,4.3875,-32.43,0.1009,0.057877
AC160|sinusoidal,AC160,79.999,0.10001,0,111.1,16.163,16.26,13.88,-21.78,0.10818,0.062814
AC160|sinusoidal,AC160,79.999,0.10001,0,111,16.257,16.36,13.87,-21.57,0.12112,0.068353
AC160|sinusoidal,AC160,79.999,0.19998,0,117.6,45.51,50.74,22.69,-33.08,0.1268,0.063629
AC160|sinusoidal,AC160,79.999,0.19998,0,116.7,35.36,47.45,22.71,-33.38,0.13165,0.066358
AC160|sinusoidal,AC160,79.999,0.3,0,117.6,33.833,35.62,29.495,-41.94,0.14154,0.066029
AC160|sinusoidal,AC160,79.999,0.3,0,118,75.503,87.08,29.62,-41.95,0.14963,0.066249
AC160|sinusoidal,AC160,79.999,0.40001,0,118.2,38.49,38.81,34.235,-48.33,0.15971,0.069837
AC160|sinusoidal,AC160,79.999,0.40001,0,117.81,64.083,82.63,34.405,-48.74,0.17477,0.072033
AC160|sinusoidal,AC160,79.999,0.49983,0,117.3,42.033,42.16,36.765,-53.48,0.17945,0.070107
AC160|sinusoidal,AC160,79.999,0.49983,0,117.7,50.327,63.14,36.81,-54.2,0.17671,0.072786
AC160|sinusoidal,AC160,79.999,0.59989,0,119.5,44.737,44.87,36.93,-57.19,0.21838,0.067223
AC160|sinusoidal,AC160,79.999,0.59989,0,118.9,44.203,44.47,36.86,-56.99,0.20072,0.066554
AC160|sinusoidal,AC160,79.999,0.80002,0,113.9,38.673,39.36,17.255,-55.04,0.1409,0.061551
AC160|sinusoidal,AC160,79.999,0.80002,0,113.9,38.22,39.11,17.195,-55.8,0.12783,0.059564
AC160|sinusoidal,AC160,120,0.1,43.4,101.9,77.693,78.02,43.81,-29.33,0.08778,0.057966
AC160|sinusoidal,AC160,120,0.1,45.6,102,83.027,87.48,43.54,-29.29,0.087027,0.05774
AC160|sinusoidal,AC160,120,0.2,100,81.896,120.63,125,80.72,-46.55,0.094446,0.059688
AC160|sinusoidal,AC160,120,0.2,100,81.633,118.63,122.7,80.165,-46,0.092262,0.057155
AC160|sinusoidal,AC160,120,0.3,100,74.471,120.57,123.3,95.175,-59.21,0.094615,0.059499
AC160|sinusoidal,AC160,120,0.3,100,75.572,118.17,119.1,95.185,-58.34,0.094886,0.059513
AC160|sinusoidal,AC160,120,0.39993,100,77.72,137.57,145.7,98.67,-67.55,0.097133,0.060432
AC160|sinusoidal,AC160,120,0.39993,100,77.813,129.43,138.8,99.44,-68.07,0.096417,0.060829
AC160|sinusoidal,AC160,120,0.5,99.6,85.993,137.27,138.6,100.25,-75.53,0.094537,0.05744
AC160|sinusoidal,AC160,120,0.5,99.2,89.642,130.7,132.2,99.385,-76.74,0.094976,0.05922
AC160|sinusoidal,AC160,120,0.60007,58.4,101,154.43,170.9,77.23,-80.09,0.10812,0.057151
AC160|sinusoidal,AC160,120,0.60007,59.8,100.8,139.4,148.4,78.43,-79.74,0.10516,0.057342
AC160|sinusoidal,AC160,120,0.79987,0,103.4,68.87,69.31,63.395,-79.3,0.15616,0.065259
AC160|sinusoidal,AC160,120,0.79987,0,102.7,69.52,70,63.455,-79.66,0.15026,0.063708
AC55|sinusoidal,AC55,79.997,0.15,0,128.2,63.247,64.32,50.475,-82.62,0.14726,0.065764
AC55|sinusoidal,AC55,79.997,0.15,0,129.2,64.723,65.86,50.935,-83.99,0.16628,0.071874
AC55|sinusoidal,AC55,79.997,0.25,0,132.8,88.253,89.07,71.625,-114.5,0.17641,0.069165
AC55|sinusoidal,AC55,79.997,0.25,0,132.41,89.063,89.79,71.805,-112.9,0.18448,0.072565
AC55|sinusoidal,AC55,79.997,0.35007,0,132.5,106.4,107.1,88.085,-133.9,0.21051,0.080446
AC55|sinusoidal,AC55,79.997,0.35007,0,133.2,107.87,108.6,85.41,-135.8,0.2288,0.078406
AC55|sinusoidal,AC55,79.997,0.5,0,130.3,125.63,126.7,96.54,-158,0.25375,0.081199
AC55|sinusoidal,AC55,79.997,0.5,0,130.3,126.03,126.7,98.295,-157.1,0.251,0.078516
AC55|sinusoidal,AC55,130,0.1,10.8,104.6,118.77,120.6,77.495,-97.41,0.10305,0.060253
AC55|sinusoidal,AC55,130,0.1,10.6,104.5,130.63,135.4,77.66,-96.86,0.11458,0.066125
AC55|sinusoidal,AC55,130,0.20002,48.4,106.5,201.97,204,134.65,-153,0.086801,0.055628
AC55|sinusoidal,AC55,130,0.20002,44.4,107,199.27,201.5,131.65,-153.2,0.091311,0.05591
AC55|sinusoidal,AC55,130,0.30003,62.8,105.7,246.97,248.9,181.5,-193.4,0.090246,0.056582
AC55|sinusoidal,AC55,130,0.30003,63.6,105.4,254.8,259.5,174.6,-195.3,0.089443,0.055441
AC55|sinusoidal,AC55,130,0.40004,59.2,104.3,270.2,278.3,194.9,-223.4,0.084976,0.053593
AC55|sinusoidal,AC55,130,0.40004,61.2,103.5,276.27,281.4,196.2,-226.1,0.089057,0.055526
AC55|sinusoidal,AC55,200.01,0.099993,100,64.601,271.33,276.1,231.7,-136.6,0.093528,0.056657
AC55|sinusoidal,AC55,200.01,0.099993,100,65.58,274.87,278.7,232.65,-136.7,0.098744,0.060146
AC55|sinusoidal,AC55,200.01,0.15002,100,58.561,339.37,348.4,290.1,-177.9,0.093131,0.058416
AC55|sinusoidal,AC55,200.01,0.15002,100,59.37,340.03,342.7,288.9,-177.6,0.097327,0.060063
AC55|sinusoidal,AC55,200.01,0.19999,100,55.862,412.83,414.2,333,-210.2,0.09794,0.060255
AC55|sinusoidal,AC55,200.01,0.19999,100,56.081,395.1,415,333.35,-210.5,0.098728,0.059287
AC55|sinusoidal,AC55,200.01,0.29998,100,55.061,438.87,441.1,394.6,-257,0.095728,0.058245
AC55|sinusoidal,AC55,200.01,0.29998,100,55.6,444.83,447.1,397.35,-266,0.098395,0.059585
AC55|stiff/soft,AC55,261.6,0.075,100,88.94,257.57,265.2,194.2,-237.7,0.42406,0.14485
AC55|stiff/soft,AC55,261.6,0.075,100,89.17,259.67,260.5,193.65,-242.8,0.41376,0.13972
AC55|stiff/soft,AC55,261.6,0.125,100,87.221,352.63,357.2,283.7,-312.1,0.41728,0.145
AC55|stiff/soft,AC55,261.6,0.125,100,87.25,332.7,333.4,285.2,-300.3,0.44127,0.14331
AC55|stiff/soft,AC55,261.6,0.175,100,85.17,417.67,440.5,362,-370.5,0.47264,0.14687
AC55|stiff/soft,AC55,261.6,0.175,100,84.842,418.1,428.9,361.3,-366.4,0.47202,0.14738
AC55|stiff/soft,AC55,261.6,0.24,100,82.402,509.2,512.2,442.55,-431.4,0.48346,0.15177
AC55|stiff/soft,AC55,261.6,0.24,100,81.604,506.3,514.3,443.2,-427.6,0.47556,0.1467
AC240|lamellar,AC240,89.179,0.1,100,37.165,81.087,81.89,64.3,-5.696,0.15945,0.10119
AC240|lamellar,AC240,69.414,0.1,100,51.032,79.233,85,50.41,-5.688,0.1616,0.10389
AC240|lamellar,AC240,56.807,0.1,93.387,146,78.57,88.18,38.57,-5.001,0.88253,0.10875
AC240|lamellar,AC240,66.022,0.35,100,55.37,100.85,103.2,60.34,-6.832,0.15878,0.10219
AC240|lamellar,AC240,76.732,0.1,100,43.501,69.207,70.53,55.72,-5.438,0.15961,0.10193
AC240|lamellar,AC240,76.7,0.1,100,43.708,68.623,68.87,55.91,-5.509,0.15757,0.10111
AC240|lamellar,AC240,76.7,0.1,100,43.822,71.72,73.05,55.95,-5.451,0.16146,0.10392
AC240|lamellar,AC240,76.7,0.1,100,45.56,71.18,72.53,55.78,-5.508,0.15887,0.10199
AC240|lamellar,AC240,76.7,0.1,100,44.131,70.647,71.6,56.03,-5.445,0.15673,0.10129
AC240|lamellar,AC240,76.7,0.1,100,43.512,69.15,70.53,55.9,-5.437,0.15945,0.10195
AC240|lamellar,AC240,76.7,0.1,100,44.747,68.05,69.1,55.75,-5.466,0.16185,0.10237
AC240|lamellar,AC240,76.7,0.1,100,46.061,71.983,72.81,55.95,-5.479,0.15982,0.10255
AC240|lamellar,AC240,76.7,0.1,100,46.307,69.49,70.14,55.91,-5.458,0.16108,0.10281
AC240|lamellar,AC240,76.7,0.1,100,45.904,72.243,79.12,55.82,-5.576,0.16034,0.10316
AC240|lamellar,AC240,76.7,0.1,100,45.561,71.673,72.67,55.94,-5.427,0.15931,0.1019
AC240|lamellar,AC240,76.7,0.1,100,44.967,69.327,71.03,56.12,-5.448,0.15824,0.10179
AC240|lamellar,AC240,76.7,0.1,100,43.717,65.187,68.75,55.91,-5.406,0.16068,0.10194
AC240|lamellar,AC240,76.7,0.1,100,44.423,66.913,67.72,55.99,-5.423,0.16136,0.10241
AC240|lamellar,AC240,76.7,0.1,100,44.449,70.15,71.1,55.92,-5.529,0.15847,0.10181
AC240|lamellar,AC240,76.7,0.1,100,48.46,69.98,72.77,55.99,-5.529,0.15966,0.10313
AC240|lamellar,AC240,76.7,0.1,100,44.945,69.473,71.13,56.01,-5.452,0.16029,0.10188
AC240|lamellar,AC240,40,0.5,2.8056,133.6,114.9,115.3,-0.0001817,-5.979,0.5417,0.12862
AC240|lamellar,AC240,40,0.5,2.6052,133.6,114.5,118.5,-0.0001838,-5.93,0.47898,0.12258
AC240|lamellar,AC240,40,0.5,2.2044,133.6,118.87,121.1,0.8021,-5.975,0.57348,0.12729
AC240|lamellar,AC240,40,0.5,3.4068,133.5,118.73,120.9,0.1724,-5.995,0.48417,0.12382
AC240|lamellar,AC240,40,0.5,2.6052,133.6,121.63,124.5,0.01918,-5.951,0.52089,0.12868
AC240|lamellar,AC240,40,0.5,2.6052,133.6,122.8,133.5,0.5403,-5.983,0.53126,0.12923
AC240|lamellar,AC240,40,0.5,3.2064,133.6,118.4,120.9,-0.0001874,-6.016,0.49828,0.12139
AC240|lamellar,AC240,40,0.5,3.006,133.6,114.23,116.1,0.4086,-5.907,0.49624,0.12675
AC240|sinusoidal,AC240,60,0.55,100,69.342,65.37,69.37,54.53,-7.708,0.086804,0.052685
AC240|sinusoidal,AC240,60,0.55,100,68.803,62.16,63.26,54.35,-7.697,0.085851,0.051419
AC240|sinusoidal,AC240,60,0.55,100,69.36,63.23,63.33,54.41,-7.689,0.084476,0.050815
AC240|sinusoidal,AC240,60,0.55,100,68.931,63.803,65.41,54.64,-7.694,0.085731,0.051452
AC240|sinusoidal,AC240,60,0.55,100,68.851,63.347,65.34,54.75,-7.708,0.083484,0.050218
AC240|sinusoidal,AC240,60,0.55,100,68.941,64.813,66.12,54.44,-7.682,0.083983,0.050758
AC240|sinusoidal,AC240,60,0.55,100,68.381,63.367,63.48,54.4,-7.695,0.083425,0.050258
AC240|blazed|1216001157-0,AC240,84.82049799365281,0.1,100.0,38.09401342902639,86.52947875016226,87.03820912637246,69.88652657777803,-5.468986215931816,0.2673600945400217,0.1377739424873448
AC240|blazed|1216001157-0,AC240,76.73179792327812,0.1,100.0,43.66166520458024,78.74935615890736,79.16886838366358,63.40525231571718,-5.335119031174907,0.2650280546261078,0.13737253893643683
AC240|blazed|1216001157-0,AC240,62.794916501680824,0.1,100.0,59.743903130392326,69.53066200833857,69.70457705004773,50.18190076872489,-5.056135921662015,0.25890167939323855,0.1363255277022945
AC240|blazed|1216001157-0,AC240,56.80663233050878,0.1,100.0,74.17105144726526,62.905812949695985,64.70739983996337,41.684497092433595,-4.912715581844788,0.2537635717839892,0.13579054206218813
AC240|blazed|1216001157-0,AC240,54.03016850345356,0.1,22.645290581162325,145.22476797897968,134.58839114191406,137.78438846075954,-0.004586494547111263,-4.875193866518559,0.8215724902044426,0.14231542894720184
AC160|stiff/soft|1216001236-1,AC160,300.0,0.65,100.0,70.33341826205873,283.0859474217919,283.7326328334695,249.45072028961812,-203.81855338480446,0.2684074190885265,0.07510839175870516
AC160|stiff/soft|1216001236-1,AC160,143.10794480393568,0.35,100.0,88.95065143115957,93.84569584503663,94.77951275850576,83.1678510225316,-77.53995775824461,0.1306308402808592,0.06471479115218935
AC160|stiff/soft|1216001236-1,AC160,150.87767932958695,0.35,100.0,86.834117086123,101.35267478076254,101.45622326375552,90.41300638164837,-80.96296866021312,0.11572813963715473,0.06532909946326215
AC160|stiff/soft|1216001236-1,AC160,143.10794480393568,0.25,85.17034068136272,91.0152288996815,76.19775681570785,76.28308192861418,66.647715558401,-64.49204514385826,0.11273156909400854,0.05577757034313109
AC160|stiff/soft|1216001236-1,AC160,143.10794480393568,0.3,98.59719438877755,90.21851981749433,85.67169050527609,86.37688969588669,74.79303911357677,-71.31032707765081,0.10424759112146095,0.056774984659010014
AC160|stiff/soft|1216001236-1,AC160,150.87767932958695,0.25,100.0,88.56316991101937,82.02225735190704,82.20480136498912,72.97174579822816,-67.19024834313001,0.1209315748984689,0.06459915716330375
AC160|stiff/soft|1216001236-1,AC160,159.06925468791755,0.2,100.0,88.22419285211032,75.24205885672554,75.33905605016155,68.86722856488734,-62.9614535577831,0.10052972018801157,0.05444230972164143
AC160|stiff/soft|1216001236-1,AC160,159.06925468791755,0.25,100.0,86.22083496508696,88.85419799730032,88.9230311937554,79.08899378238017,-71.32763712906852,0.11596207412862743,0.06732478605236984
AC160|stiff/soft|1216001236-1,AC160,167.70557380920462,0.1,98.59719438877755,90.0687589383783,48.70990333017533,48.7195627316409,43.16745242824457,-41.73819923287292,0.10103803438325157,0.06191309902249842
AC160|stiff/soft|1216001236-1,AC160,176.81078308849894,0.1,100.0,88.36855434049198,52.081298293448675,52.21734587600668,47.626975637168066,-45.45365066371123,0.09641300984457875,0.059616594099774343
AC160|stiff/soft|1216001236-1,AC160,176.81078308849894,0.15,100.0,85.25995811359516,70.85854266628155,70.95599191052277,65.32809019365077,-58.39475624017854,0.11563225333222367,0.06893452452448924
AC160|stiff/soft|1216001236-1,AC160,167.70557380920462,0.15,100.0,87.38122822229444,66.80402177843855,67.34983255453193,60.43218861567409,-55.189040357336296,0.11466530133010899,0.06461194947998289
AC55|lamellar|1216001407-2,AC55,261.0,0.1,100.0,82.971008334779,251.13949071224138,251.23364399384036,234.8237324429852,-207.03130989059218,0.09755890743570275,0.05835769434473868
AC55|lamellar|1216001407-2,AC55,261.0,0.05,100.0,84.597876926757,152.83385249171837,152.89208650250754,135.28280991231102,-128.70804200809997,0.09586767427054575,0.05967355590287729
AC55|lamellar|1216001407-2,AC55,223.86078696958046,0.05,100.0,87.1405241788035,127.3482833190861,127.77418026222934,102.79251162640296,-107.79162331377901,0.10075123233434347,0.060267541838021015
AC55|lamellar|1216001407-2,AC55,215.43308762206925,0.05,100.0,87.8793931162711,122.0045150972411,122.07329587355466,95.88341155630994,-104.51418036275557,0.10206536049321377,0.06034958942491306
AC55|lamellar|1216001407-2,AC55,232.61817623183975,0.05,100.0,86.40885168490817,133.10453908678434,133.1641889314617,111.59897991381946,-112.91643624473622,0.09914150597353956,0.060304383480371204
AC240|TipCheck|1216001433-3,AC240,80.67483691834016,0.1,100.0,54.50316593030422,85.11527203350192,88.14410957800224,22.17173232662342,-8.290850074962107,0.5030052614245711,0.33275143038991767
AC240|TipCheck|1216001433-3,AC240,62.794916501680824,0.1,100.0,74.28147319063726,27.575189881110038,32.38079619363236,15.525490881086556,-5.9014484152618945,0.5043117224377481,0.3185797741557514
AC240|TipCheck|1216001433-3,AC240,59.72577110373697,0.1,97.79559118236473,138.02315808201857,37.88222956749933,42.48971186348295,13.715610902252646,-6.62032088834781,0.7831444918520397,0.3004389784250154
AC240|TipCheck|1216001433-3,AC240,66.02177695795955,0.1,100.0,70.01415553512786,41.69759001498397,42.959375219390644,15.998490310228368,-6.915400982449136,0.43093572628780036,0.2891632787667849
AC240|TipCheck|1216001433-3,AC240,80.67483691834016,0.7,92.18436873747495,116.16649251832077,64.40703981874874,78.74673190759667,28.148095870448934,-12.61975865715408,0.5102694912131709,0.2617006546035744
AC160|lamellar|1216001502-4,AC160,300.0,0.65,100.0,51.98517080583627,590.3749939373621,603.6063694524037,322.76017623791915,-145.66157424808583,0.09207487938436346,0.046353713310420076
AC160|lamellar|1216001502-4,AC160,176.81078308849894,0.1,100.0,50.843213857160094,196.1138222013977,197.28513315648686,141.33778870071112,-39.46236320059646,0.0860116172290082,0.04483425409983543
AC160|lamellar|1216001502-4,AC160,80.0,0.3,0.4008016032064128,119.14678724993907,148.24857875955453,159.77614563794782,28.549914351080428,-42.92299630311405,0.14079548273224518,0.04898211406280642
AC160|lamellar|1216001502-4,AC160,159.06925468791755,0.1,100.0,59.25308254311207,160.4300957499497,162.8969401754725,111.53398929739754,-36.45948947953769,0.08612824185844571,0.04456117573228012
AC160|lamellar|1216001502-4,AC160,104.20684338789403,0.15,3.006012024048096,106.89949261493962,109.73650965875073,110.82136652184873,26.773428899650277,-34.10831848081064,0.08362321916378591,0.04171319590166337
AC160|lamellar|1216001502-4,AC160,143.10794480393568,0.1,100.0,73.32492920955171,158.02387107797784,171.11384573468553,77.63221833961364,-33.645064367629146,0.08568836916205202,0.04392365472479874
AC160|lamellar|1216001502-4,AC160,128.7482229434366,0.1,97.99599198396794,93.1128162977662,112.75521326593984,114.8228071389192,83.04985262277238,-30.949275753932657,0.08358250662128791,0.04247389805013219
AC160|lamellar|1216001502-4,AC160,135.7383276108635,0.1,100.0,81.80408531179465,132.6955197137748,138.18826813749627,91.0110954352271,-32.49804208743404,0.08571199980928727,0.04339414895496087
AC55|stiff/soft|1216001630-5,AC55,261.0,0.2,100.0,82.7681046957945,467.99905558792426,473.937360290048,351.01390949774753,-402.4408356078748,0.6744475001808501,0.1983171037850868
AC55|stiff/soft|1216001630-5,AC55,261.0,0.05,100.0,83.75474003584733,228.5883758518894,235.06159207626675,131.81790144028997,-198.24435489267157,0.5679439318750314,0.19411310405053778
AC55|stiff/soft|1216001630-5,AC55,223.86078696958046,0.05,100.0,86.10578567163778,193.0898824405157,201.11140964538907,103.39365744655652,-158.65528429990874,0.5385668274736979,0.186816643744247
AC55|stiff/soft|1216001630-5,AC55,215.43308762206925,0.05,100.0,87.07719983991207,183.70498093348252,194.2801239741452,96.90642215601879,-152.97347070635263,0.5270661796364092,0.1859645588338028
AC55|stiff/soft|1216001630-5,AC55,207.3226663349704,0.05,100.0,88.43533690579983,173.20908606475328,184.9548596210168,88.85730706937366,-146.01957647811352,0.5103006913592362,0.18647005440403194
AC240|flat|1216001650-6,AC240,76.73179792327812,0.1,100.0,46.34445720150509,23.93336689722402,24.02560247710193,23.134009238853995,-6.142212852443828,0.03686760654976038,0.001539993428853633
AC240|flat|1216001650-6,AC240,62.794916501680824,0.1,100.0,63.19844775141978,18.40819214306381,18.499657402533387,17.468912066742433,-5.727446476166752,0.03679964711642426,0.0016042235385908257
AC240|flat|1216001650-6,AC240,59.72577110373697,0.1,100.0,69.80038237180378,16.607461334504404,16.641451483129295,15.802372842334659,-5.57882252166234,0.036852841251125985,0.0016752351152134724
AC240|flat|1216001650-6,AC240,51.38940628493756,0.15,0.0,146.5455483924909,-0.002418685866358699,-0.002398578698960988,-0.0024864544122945626,-3.527166231541799,0.03808858799057613,0.006611840684638719
AC240|flat|1216001650-6,AC240,56.80663233050878,0.1,0.0,146.0745868064762,-0.004010048595279304,-0.004002661245674167,-0.004139778817546806,-3.417647082453775,0.03845009000952628,0.005527699160346683
AC160|blazed|1216001711-7,AC160,269.89743257055534,0.1,100.0,43.10711461343174,88.92251757464328,89.01837177202967,85.89441467010411,-57.88447229106918,0.03760322359037039,0.004573510127101517
AC160|blazed|1216001711-7,AC160,128.7482229434366,0.1,0.0,95.84768311250973,26.031457037874777,26.053166440048834,25.84400147887095,-29.448244755920165,0.037287059321776984,0.00470656111023555
AC160|blazed|1216001711-7,AC160,167.70557380920462,0.1,100.0,69.07939535715906,42.29875876104389,42.325693710936214,41.425626559418355,-36.5772329135988,0.03684700928267279,0.004583940210698784
AC160|blazed|1216001711-7,AC160,135.7383276108635,0.1,98.99799599198397,89.98777484011846,27.45801502474045,27.465654707415176,27.383174525794818,-30.808573749487078,0.04249956021662407,0.004698437603468062
AC160|blazed|1216001711-7,AC160,143.10794480393568,0.1,100.0,83.89529073179114,31.721666450573025,31.722858471932348,30.031898957886128,-32.195466319223115,0.03846134705920352,0.004622817922186272
AC55|TipCheck|1216001841-8,AC55,261.0,0.25,97.59519038076152,92.10155826556927,802.7676326780926,809.6243469644273,364.2065842997558,-750.7778414273739,1.3292897488294526,1.0027994774750157
AC55|TipCheck|1216001841-8,AC55,261.0,0.05,99.59919839679358,85.81418463260808,220.2355647058029,231.5691917898203,118.09610753283641,-194.17634949982315,1.2035044324398347,0.4315330666992377
AC55|TipCheck|1216001841-8,AC55,232.61817623183975,0.05,100.0,86.25266195085473,145.48166944474144,149.51415192723792,100.80127101682679,-143.65938562175833,1.0296499127910457,0.3984617371439898
AC55|TipCheck|1216001841-8,AC55,223.86078696958046,0.05,100.0,87.51953498584177,160.49367659648433,171.33110692414883,98.34270074823324,-139.73510678590907,0.8702879083373459,0.3812486536528979
AC55|TipCheck|1216001841-8,AC55,241.7181528124448,0.05,100.0,86.54678127029,158.89399527833046,167.97232115279263,107.46632438290526,-199.5815355660303,1.099588334387325,0.4137451372395431
AC240|stiff/soft|1216001900-9,AC240,76.73179792327812,0.1,99.19839679358718,88.22775959273879,90.2138378800489,92.18226792494396,19.163815820203112,-8.46032850723768,0.32341787999226634,0.17190681354480292
AC240|stiff/soft|1216001900-9,AC240,80.67483691834016,0.1,100.0,75.26835465094054,98.17264434500153,98.64726654376429,20.34801886070685,-7.978619253000796,0.26840334594806753,0.17357669476453316
AC240|stiff/soft|1216001900-9,AC240,76.73179792327812,0.15,97.99599198396794,105.26355332093905,103.24004069202088,103.65483367247265,21.84300001564461,-9.258053832047692,0.40652572123773767,0.17227409604935265
AC240|stiff/soft|1216001900-9,AC240,89.17919334839956,0.1,100.0,66.17234546400151,112.92318408945447,114.15638094803886,22.792185251642838,-8.432299384595847,0.27701319129620444,0.17662086725329443
AC240|stiff/soft|1216001900-9,AC240,108.9718758171639,0.1,100.0,51.66961452001009,144.20057756575474,144.67305467566786,28.127308337690167,-9.373408623995552,0.2938677225871591,0.18091380844034607
AC160|stiff/soft|1216001927-10,AC160,196.53108375783967,0.1,100.0,83.49904080548058,1039.0002810159522,1068.1126552571952,118.31850036050581,-78.8069362523884,0.4403791188176144,0.2061652204869413
AC160|stiff/soft|1216001927-10,AC160,159.06925468791755,0.1,97.1943887775551,91.35265885329275,475.1440602410444,504.92784726408246,85.48883077951186,-56.72909985464939,0.37250387565045745,0.19377777378269653
AC160|stiff/soft|1216001927-10,AC160,167.70557380920462,0.15,100.0,87.24826449732065,797.8639648254542,804.9619765085341,125.38122769994195,-69.86918786141145,0.3771697863097907,0.20062880811625083
AC160|stiff/soft|1216001927-10,AC160,167.70557380920462,0.1,99.79959919839679,89.38253212278757,603.0567445251781,625.1034846251125,119.9121528144988,-58.563203936037695,0.37805561934558257,0.19384098410243514
AC160|stiff/soft|1216001927-10,AC160,159.06925468791755,0.15,99.39879759519037,89.56208132529876,700.025649571077,729.3157162924842,107.26862986408861,-66.88745915949627,0.37295667341786776,0.19301912054849268
AC160|stiff/soft|1216001927-10,AC160,150.87767932958695,0.2,98.59719438877755,90.05242122054798,648.883842603751,655.5328368230779,117.43911065723952,-73.14390125104329,0.3586983707283553,0.19320366824773885
AC160|stiff/soft|1216001927-10,AC160,176.81078308849894,0.1,100.0,87.68079325033665,665.733389646521,668.9347810524908,101.70664799217919,-60.121056356998515,0.3778876037288206,0.20280159775377904
AC55|lamellar|1216002056-11,AC55,261.0,0.05,99.79959919839679,84.70698934785246,252.8050513113394,266.74158509368687,134.47050305268084,-278.71972134903336,0.4931821570070545,0.14853499556731345
AC55|lamellar|1216002056-11,AC55,232.61817623183975,0.05,99.79959919839679,86.15056142801969,207.96658641071713,217.2150839271779,111.30348486281287,-255.29991522047513,0.47052931481953353,0.15358188170786619
AC55|lamellar|1216002056-11,AC55,215.43308762206925,0.05,99.79959919839679,86.6154029558932,200.58108022287504,207.04304674446064,96.11849747420075,-238.19863750814588,0.4699003978030854,0.1649164610244733
AC55|lamellar|1216002056-11,AC55,207.3226663349704,0.05,99.79959919839679,87.49322589863938,202.4864807801222,207.44548209754035,89.49018028281824,-241.1837775450482,0.4772577194867743,0.16991253409888518
AC55|lamellar|1216002056-11,AC55,223.86078696958046,0.05,99.79959919839679,85.71795316430878,205.73952593002397,217.02220438639097,102.89434903335346,-251.96682416445813,0.4709289449932096,0.15988531778469398
AC240|stiff/soft|1216002117-12,AC240,80.67483691834016,0.1,100.0,49.04448909338686,350.2097700012785,386.13111014550014,47.932280534748266,-10.427862544440586,0.5475765605627685,0.3034054082923821
AC240|stiff/soft|1216002117-12,AC240,62.794916501680824,0.1,99.79959919839679,72.27916445948306,251.31272571198085,278.4528900822249,36.3049040827366,-8.882741278980863,0.5301261764619049,0.29854470534879646
AC240|stiff/soft|1216002117-12,AC240,59.72577110373697,0.1,96.79358717434869,132.49138261026914,244.76787351633797,282.09290307980456,33.79307804603876,-8.836797177395443,0.6570509986569858,0.2928046385609391
AC240|stiff/soft|1216002117-12,AC240,66.02177695795955,0.1,100.0,65.61744734823853,281.4327244830775,314.01786557677184,38.832330597646234,-8.884351225374646,0.5326781011525494,0.29797921540184064
AC240|stiff/soft|1216002117-12,AC240,62.794916501680824,0.15,97.79559118236473,100.25896543636767,303.78850089015503,331.02479629235347,41.04021736263345,-9.43246813240644,0.5775358584188016,0.2950507666579256
AC160|TipCheck|1216002145-13,AC160,207.20131138866057,0.1,100.0,69.60741813655831,883.8859425689167,923.8734897683157,98.81218546626536,-78.79209627585165,0.7366492778367405,0.4256903496401003
AC160|TipCheck|1216002145-13,AC160,167.70557380920462,0.1,100.0,81.34395770455468,318.23308808721566,466.82437339059555,73.67046675150135,-58.767141990458576,0.7164488503493296,0.38557235148240543
AC160|TipCheck|1216002145-13,AC160,135.7383276108635,0.1,90.18036072144288,94.99563809289805,126.92631940351981,149.15202419571915,48.75231081355145,-38.6394448064018,0.6626998916506703,0.36042425023729235
AC160|TipCheck|1216002145-13,AC160,143.10794480393568,0.15,99.39879759519037,89.20195492653144,131.94258254783125,134.49112339331242,70.0945602843314,-56.697799181151844,0.6061731738219087,0.3603202059353878
AC160|TipCheck|1216002145-13,AC160,143.10794480393568,0.2,97.79559118236473,94.98652781564537,277.2924010022405,291.4421568956139,80.60206552725386,-79.22366257053622,0.6799436170229888,0.3887570175641928
AC160|TipCheck|1216002145-13,AC160,150.87767932958695,0.1,100.0,87.37533193497435,102.25153791856326,104.72648547765378,64.42142659626067,-46.95650397505583,0.6676367342558124,0.36857272373529193
AC55|lamellar|1216002528-14,AC55,261.0,0.05,96.9939879759519,98.53649647188311,696.1481706993219,725.1322599428263,129.8271038919211,-299.6803541549192,1.2127229108380868,0.3935392939403563
AC55|lamellar|1216002528-14,AC55,261.0,0.25,98.79759519038076,93.07097130233547,765.1748806133642,777.0411972294875,391.5189546926214,-665.2666303054751,1.536212438925354,0.5912172303749974
AC55|lamellar|1216002528-14,AC55,223.86078696958046,0.05,97.1943887775551,99.59980397020583,606.9140240600731,619.6564416880962,101.00288010816888,-270.35670098091896,1.1328532819790271,0.39187640789141803
AC55|lamellar|1216002528-14,AC55,241.7181528124448,0.25,98.39679358717434,93.24078387594338,698.627425144586,705.1502986237185,360.9314467295076,-632.123809083172,1.5475485934686726,0.5755612645971215
AC55|lamellar|1216002528-14,AC55,215.43308762206925,0.3,98.19639278557113,95.91593753607837,654.6962608685557,658.1477648779921,357.73625341825914,-583.0500078134265,1.5163833699451634,0.6082668660130925
AC55|lamellar|1216002528-14,AC55,232.61817623183975,0.25,98.39679358717434,97.80955284476155,657.0089913290177,664.330430608142,343.45850030036166,-594.9757745300593,1.5569842246533392,0.6103002261754193
AC55|lamellar|1216002528-14,AC55,192.00632928214517,0.05,95.99198396793587,101.95108822893135,502.2444997714731,549.2348929506492,73.29177118705445,-246.5384905738596,1.1400143837554775,0.3941790625125873
AC55|lamellar|1216002528-14,AC55,192.00632928214517,0.3,96.59318637274549,100.37124780133314,559.1906697295899,566.403981060545,305.5361318528872,-501.77834298204766,1.5079833514437893,0.5936761873357553
AC55|lamellar|1216002528-14,AC55,261.0,0.2,98.39679358717434,93.41396658038211,667.0961776097325,670.48409586756,342.63257856790796,-611.3624709452375,1.6011669280857506,0.6221676363081997
AC55|lamellar|1216002528-14,AC55,251.17411865884606,0.25,98.59719438877755,92.41162692935787,719.6768493800415,725.6341589352153,375.58866247819185,-649.2146050834173,1.5421742995858605,0.5870492420553602
AC55|lamellar|1216002528-14,AC55,251.17411865884606,0.2,98.39679358717434,96.65447318925759,642.8168291677416,647.4888439663414,323.2751997059811,-573.2984239035948,1.5887641202216922,0.5876779686003082
AC55|lamellar|1216002528-14,AC55,207.3226663349704,0.2,96.79358717434869,96.95947064787269,497.7986518912935,502.08802167571065,264.21593682105527,-460.17431418370995,1.6572096825159897,0.6178315570956067
AC55|lamellar|1216002528-14,AC55,164.68462826146143,0.35,94.38877755511022,101.99982316264071,485.8626239042464,488.82976689914193,267.7395895535979,-471.71143928004153,1.5954571227236305,0.6416413086584717
AC55|lamellar|1216002528-14,AC55,164.68462826146143,0.05,18.637274549098194,103.51960455788854,654.1246025563169,694.7745765869568,59.48906731605839,-224.99672552790148,1.3477205141342565,0.4245647277557642
AC55|lamellar|1216002528-14,AC55,177.8215143386139,0.2,94.78957915831663,99.22478469477392,399.014231786772,399.9389545475543,211.95681197134783,-407.56636233526365,1.6279424697578522,0.6794480051516274
AC55|lamellar|1216002528-14,AC55,261.0,0.15,98.59719438877755,92.59810717726884,566.568748969229,567.831488119385,281.74457063686845,-529.1599192066575,1.6891086245606541,0.6094176977700525
AC240|lamellar|1216002549-15,AC240,80.67483691834016,0.1,100.0,44.832223206869784,29.451760731567266,31.021874006729643,24.708315933542792,-6.398642940516194,0.06492764170102006,0.037342336057401865
AC240|lamellar|1216002549-15,AC240,62.794916501680824,0.1,100.0,63.440077890570386,20.375185899800815,21.04089616694816,17.646303127618275,-5.695302880653003,0.06412823570490232,0.037472465889036806
AC240|lamellar|1216002549-15,AC240,59.72577110373697,0.1,84.76953907815631,146.34351282059424,23.549783310563416,32.94738816504787,15.911673165037218,-5.577716621607274,1.5668186472318912,0.038689552860533286
AC240|lamellar|1216002549-15,AC240,66.02177695795955,0.1,100.0,57.951325756003435,22.115964234548915,22.922616092142682,19.129590822812553,-5.808515427907558,0.0649466002706828,0.03742097427882408
AC240|lamellar|1216002549-15,AC240,62.794916501680824,0.15,100.0,59.56344105590675,24.960109762867734,25.96839252457714,20.86622495047264,-6.30044692026904,0.06533429190882613,0.03706968148905092
AC160|sinusoidal|1216002610-16,AC160,255.9985483250787,0.1,100.0,41.46519379146484,102.04360492400654,102.33037879181359,98.0639883338974,-49.74008101284186,0.07740634027112141,0.05173327218542889
AC160|sinusoidal|1216002610-16,AC160,143.10794480393568,0.1,100.0,84.14322222875047,39.58232410226353,39.7004297076141,32.56192159387561,-32.432420801644206,0.07868446409072408,0.051646168779435286
AC160|sinusoidal|1216002610-16,AC160,128.7482229434366,0.1,47.89579158316633,99.61826107470756,27.269032524488267,27.490441301685987,25.775850772244365,-29.700942178636897,0.0769537701986916,0.051644275795737805
AC160|sinusoidal|1216002610-16,AC160,150.87767932958695,0.1,100.0,76.94767440668394,44.17699062476473,44.19211659827121,40.20836007552674,-33.90024598795041,0.07811023937115939,0.05164378916359413
AC160|sinusoidal|1216002610-16,AC160,122.11808707864337,0.35,100.0,84.7988183228132,59.02396825882645,59.1087870886558,57.51720056110371,-62.61960840512822,0.0842318072375652,0.05174526491739113
AC55|stiff/soft|1216002732-17,AC55,261.0,0.25,100.0,78.35349708819801,499.4631012313204,503.4632979537742,403.5057551362233,-413.6870718011472,0.3308344575554847,0.10124163674759272
AC55|stiff/soft|1216002732-17,AC55,251.17411865884606,0.05,100.0,84.07484280394333,221.37172466009338,223.28794012995948,126.9323468366374,-170.9713667137829,0.2534075566822605,0.09789408376028955
AC55|stiff/soft|1216002732-17,AC55,232.61817623183975,0.05,100.0,84.7835597670259,198.0514901217766,199.35315320147205,112.15174831807484,-154.8346269397042,0.23831486750031222,0.0926116671622069
AC55|stiff/soft|1216002732-17,AC55,215.43308762206925,0.05,100.0,85.45839862534542,184.65418722694733,186.02092184587966,97.03645695445657,-145.91101525826517,0.2336345853177014,0.08947189465613058
AC55|stiff/soft|1216002732-17,AC55,199.51757852370963,0.05,100.0,87.01185567250164,165.48295127564214,166.31049533993888,78.29985589330994,-135.08712218428454,0.22971491481443826,0.09458302278011255
AC240|flat|1216002753-18,AC240,80.67483691834016,0.1,100.0,40.94122018740411,33.53605405532852,33.73426936729103,31.847159987087377,-5.966067048691914,0.0368442705186473,0.001519218928492434
AC240|flat|1216002753-18,AC240,62.794916501680824,0.1,100.0,59.531921382838426,24.77989482632385,24.89501268741115,23.50543482190292,-5.515746565813711,0.03691715633219527,0.0014847683036863161
AC240|flat|1216002753-18,AC240,59.72577110373697,0.1,100.0,65.359997893953,23.19855171286842,23.306128007578202,21.582579119380675,-5.430863821927753,0.03686694559321441,0.001495051174620723
AC240|flat|1216002753-18,AC240,54.03016850345356,0.1,0.0,145.53436225231616,-0.004188619082426363,-0.0041718501015355625,-0.004305991596576634,-3.264215092359252,0.038766761155970206,0.0046569898107034135
AC240|flat|1216002753-18,AC240,59.72577110373697,0.15,0.0,147.05055332980447,-0.0020724170845728743,-0.0020693846947011066,-0.0021170236388390394,-4.039250669909731,0.03794006000677316,0.006572406187680463
AC160|blazed|1216002813-19,AC160,196.53108375783967,0.1,100.0,58.60799885489648,56.027700252062516,56.05993207157855,54.39139428265963,-42.411706776851695,0.0366059838382723,0.008640372527791445
AC160|blazed|1216002813-19,AC160,150.87767932958695,0.1,100.0,78.93369064828167,34.843654698466025,34.85326112892586,34.31087149723348,-33.75647386320528,0.04161327632164257,0.00863350637563543
AC160|blazed|1216002813-19,AC160,128.7482229434366,0.1,0.0,96.12387025868782,26.080918430303257,26.08544683100106,25.8428678439448,-29.467146335522546,0.04061516588690282,0.008713336246107387
AC160|blazed|1216002813-19,AC160,143.10794480393568,0.1,100.0,84.46024932974196,32.07997906936658,32.13830267942134,30.200642633151052,-32.215221840399074,0.0372511371777684,0.008631592728379541
AC160|blazed|1216002813-19,AC160,135.7383276108635,0.15,100.0,83.08221633170653,41.284454351206485,41.30368903662774,39.39161298633395,-40.862879319026106,0.04682121819645871,0.008632050784873085
AC55|TipCheck|1216002944-20,AC55,261.0,0.25,98.19639278557113,91.8496064754597,802.4288225350164,812.8789471124992,367.9763790443794,-766.3287951461722,1.3837721089382635,1.1881710115165867
AC55|TipCheck|1216002944-20,AC55,261.0,0.05,99.59919839679358,85.95142802049824,217.7854712081955,228.67490481055304,118.67231964177715,-192.76426008729572,1.2981522459402055,0.4405434871515239
AC55|TipCheck|1216002944-20,AC55,241.7181528124448,0.05,100.0,85.82477369029633,162.5662373141131,170.4853635366406,106.68500290273565,-168.3044531231923,1.0837531542200451,0.40196240170991365
AC55|TipCheck|1216002944-20,AC55,223.86078696958046,0.05,100.0,87.38209155740292,156.29096330815926,166.21572433845014,98.2950569652479,-139.19830486083924,0.9465559516998705,0.38799741421589756
AC55|TipCheck|1216002944-20,AC55,232.61817623183975,0.05,100.0,87.15977506069571,145.57837934268082,153.62822499725087,102.25419489308094,-184.10913621960614,1.150657384640056,0.4199082261869199
AC240|stiff/soft|1216003005-21,AC240,76.73179792327812,0.1,100.0,69.3374296659466,192.80978872513197,203.6549310422207,26.439561900566275,-10.94842217256904,0.3248012291182877,0.1690026079569796
AC240|stiff/soft|1216003005-21,AC240,66.02177695795955,0.1,66.13226452905812,146.78534236919728,124.36527822529365,145.84233638017713,21.871625810028032,-10.106568199378817,0.2997368509079732,0.15661727986483903
AC240|stiff/soft|1216003005-21,AC240,72.98147771278968,0.1,98.99799599198397,76.53494441569775,176.85073447339428,194.49402290419005,24.910135095579164,-10.573857576173731,0.5296773266515421,0.16844759875262413
AC240|stiff/soft|1216003005-21,AC240,72.98147771278968,0.15,100.0,70.48978673408567,204.0837728676456,226.0333313967504,28.078158530288157,-11.570793136146943,0.3725387201559216,0.16193633316156483
AC240|stiff/soft|1216003005-21,AC240,84.82049799365281,0.1,100.0,60.241625466286656,219.88595907691592,233.75673351107952,29.412446550447317,-11.934740088289708,0.33973007675833894,0.1705765773896251
AC160|lamellar|1216003026-22,AC160,196.53108375783967,0.1,100.0,58.30454915203945,86.39816345833238,92.11111446865016,60.69480592080008,-46.26380853258618,0.0608876189479229,0.030799211580434006
AC160|lamellar|1216003026-22,AC160,150.87767932958695,0.1,100.0,82.3073894001944,49.11517921681125,49.44618129688171,33.74470011878013,-36.241580773427195,0.053816928105201674,0.02929000751028429
AC160|lamellar|1216003026-22,AC160,143.10794480393568,0.1,99.79959919839679,87.94670049543537,45.29349814265789,45.96678228400574,30.169969435056853,-34.22043342150872,0.054243561045823,0.028925387715402342
AC160|lamellar|1216003026-22,AC160,115.82938273484997,0.3,97.79559118236473,96.16571066030009,58.64045134178002,59.988356275112146,48.18767398789919,-59.207308077358064,0.06733421904962253,0.02945405885241488
AC160|lamellar|1216003026-22,AC160,159.06925468791755,0.1,100.0,78.04007462193995,52.65422605344193,53.01357622559933,40.59867238809129,-37.75407846771075,0.05445200029462548,0.029984060630630666
AC55|stiff/soft|1216003412-23,AC55,261.0,0.05,96.79358717434869,100.22470030162377,334.3705190489923,339.6646315061745,138.03951181995998,-342.31961963062463,2.5829733479091868,0.6267867271265812
AC55|stiff/soft|1216003412-23,AC55,261.0,0.25,98.19639278557113,94.9073901608121,859.696255194634,872.2256008308262,452.07734567511386,-767.9439068576055,3.134277014052062,1.0346042810342426
AC55|stiff/soft|1216003412-23,AC55,223.86078696958046,0.05,96.9939879759519,110.0217426759341,341.54359952211735,346.8497572938533,103.06939337487903,-312.8064879668528,3.064910899735914,0.6638588822609103
AC55|stiff/soft|1216003412-23,AC55,241.7181528124448,0.25,97.99599198396794,94.28265597751324,771.4141168654705,773.6052809535793,407.59968019042964,-711.2366210958678,3.128490814065612,1.0616577618476084
AC55|stiff/soft|1216003412-23,AC55,215.43308762206925,0.3,97.1943887775551,97.5629839575132,751.5346454688596,758.6002848904608,389.7264967631845,-675.2570447049545,3.0516153301474014,1.114331340367417
AC55|stiff/soft|1216003412-23,AC55,251.17411865884606,0.25,98.39679358717434,92.91613371863963,819.5490250779181,832.0310279627328,425.2761642530841,-730.2057490175524,3.1261644294454722,1.0702506747248777
AC55|stiff/soft|1216003412-23,AC55,232.61817623183975,0.25,97.79559118236473,95.71767464827639,752.4048250778882,763.7423542087515,390.2658207416069,-683.6198436757953,3.125228240720154,1.1113995870519982
AC55|stiff/soft|1216003412-23,AC55,261.0,0.2,97.99599198396794,93.50597821413378,754.6802674910195,759.4612522687712,388.5959746190054,-691.1092128228415,3.202733371449435,1.080887124671809
AC55|stiff/soft|1216003412-23,AC55,192.00632928214517,0.3,94.78957915831663,98.25678889555607,652.3764267673668,662.5792104656454,332.29109218731935,-590.2805562027838,2.9933537873319342,1.11595989688016
AC55|stiff/soft|1216003412-23,AC55,184.77785645349832,0.15,91.98396793587175,95.44908021717352,383.7522065359473,386.76709151680393,192.08335814215545,-424.589597924104,2.3342869134344983,0.8938051404547509
AC55|stiff/soft|1216003412-23,AC55,171.12705801755828,0.2,90.18036072144288,98.6688350217591,436.93499459427466,439.9654187189219,210.5555372263476,-448.78871442567623,2.4723475784928164,1.0796684758763788
AC55|stiff/soft|1216003412-23,AC55,177.8215143386139,0.05,29.058116232464933,121.85571135106909,706.5117863562879,714.8060241498499,64.7698627522243,-233.04192353770648,5.959984508428663,0.8276883170033542
AC55|stiff/soft|1216003412-23,AC55,177.8215143386139,0.3,90.98196392785572,99.12148296424277,589.1177514261832,605.5974466034515,291.20701674557165,-528.2168150621553,3.0266440530098606,1.0708458822740816
AC55|stiff/soft|1216003412-23,AC55,192.00632928214517,0.2,92.78557114228457,96.2905474357017,524.0629115510272,524.9412602251202,254.30339324901823,-499.10935623862946,2.6495635353924887,1.1029322612051897
AC55|stiff/soft|1216003412-23,AC55,184.77785645349832,0.25,91.58316633266533,98.0015853570785,570.2563273028694,578.099512615518,279.98917434586303,-512.6566595659459,2.9460241517327335,1.0114877847504193
AC55|stiff/soft|1216003412-23,AC55,251.17411865884606,0.2,98.19639278557113,94.70745649717892,730.4884218317362,731.1587154223421,372.0720521911677,-674.1602392699851,3.15535274460981,1.0919861063342242
AC240|lamellar|1216003433-24,AC240,80.67483691834016,0.1,100.0,39.39013949552011,50.4665015325989,50.822194032095624,46.481207146358905,-5.67814813521399,0.05139965360596298,0.026519997979609872
AC240|lamellar|1216003433-24,AC240,40.0,0.1,0.0,139.71204664836043,0.6810138526294841,0.7328414262612524,-0.005681987504313499,-3.527193575032701,0.1325099370362505,0.060009666449955965
AC240|lamellar|1216003433-24,AC240,48.87771316407384,0.1,3.2064128256513023,143.70480183959134,49.71893125162267,50.187555679879495,-0.004646996268042234,-4.831576483009388,0.3580442475996365,0.08940764257358029
AC240|lamellar|1216003433-24,AC240,62.794916501680824,0.1,98.59719438877755,146.44251132127204,59.08791319025976,101.62980127555853,35.2695968543,-5.303033512042295,0.37541001980868577,0.02922538846076778
AC240|lamellar|1216003433-24,AC240,76.73179792327812,0.1,100.0,42.045350326469624,48.27740904688824,49.6289097597182,44.31255665863901,-5.611231205849941,0.051517024399255804,0.02650924208612086
AC160|blazed|1216003454-25,AC160,196.53108375783967,0.1,100.0,56.73590217676735,65.97121926418633,66.23593388100373,56.76868816274737,-41.438074462846814,0.12766083354783667,0.0758238657261103
AC160|blazed|1216003454-25,AC160,150.87767932958695,0.1,100.0,78.04977223846153,44.13444738022266,44.285518168621174,33.20315956145063,-33.88304172898468,0.12952799303318338,0.0760414625525173
AC160|blazed|1216003454-25,AC160,135.7383276108635,0.1,27.85571142284569,90.77900910424526,37.419092409702024,37.613956353533716,27.421358500168118,-31.172741485126426,0.1256866248934497,0.07609207059099224
AC160|blazed|1216003454-25,AC160,143.10794480393568,0.1,100.0,84.20819758269916,40.727797007270794,40.80540965350665,28.90356655908346,-32.329800760997955,0.1287943571982236,0.07609250476646262
AC160|blazed|1216003454-25,AC160,115.82938273484997,0.3,11.823647294589177,91.57247985041239,54.118015008118824,54.16057632815118,48.785491321677675,-55.516411456394295,0.13671458598069258,0.07394105393121585
AC55|stiff/soft|1216003709-26,AC55,261.0,0.25,100.0,79.70152839345282,461.18860298778264,463.45868896975145,451.4827159899723,-355.3889822046272,0.08092685109853216,0.036985321844901706
AC55|stiff/soft|1216003709-26,AC55,261.0,0.05,100.0,88.24229069100947,172.27527571778012,173.27465347221388,137.63542859775558,-119.18421899162514,0.051965069238042866,0.02430905864963814
AC55|stiff/soft|1216003709-26,AC55,261.0,0.1,100.0,87.14808792501432,277.5444024854861,282.30148857647,237.07053540693803,-201.2458120059354,0.06446309594557498,0.029676466730215113
AC55|stiff/soft|1216003709-26,AC55,251.17411865884606,0.05,100.0,88.4246799137349,161.0278080196163,162.74119046056754,130.09692807116258,-114.04614397319287,0.05064306544287119,0.023154670151645147
AC55|stiff/soft|1216003709-26,AC55,232.61817623183975,0.05,100.0,89.32738732197342,144.42253731942102,146.04832106822295,112.9527075746111,-98.78418863597564,0.04866296167733063,0.021355908668795606
AC55|stiff/soft|1216003709-26,AC55,241.7181528124448,0.05,100.0,89.01925282033635,154.01970413052703,155.52070229770527,120.45862112665661,-105.93405113305921,0.04877084218089037,0.022280480165749978
AC55|stiff/soft|1216003709-26,AC55,232.61817623183975,0.1,99.19839679358718,89.7428930970376,205.85230659148075,205.99394732841597,199.1054728992149,-168.21164088419758,0.05545834023197528,0.025157925713961055
AC55|stiff/soft|1216003709-26,AC55,241.7181528124448,0.1,99.39879759519037,88.40294914997651,228.50453587402214,236.903750013915,214.2034825789048,-179.16588469314314,0.05719215232154908,0.0265664375270487
AC55|stiff/soft|1216003709-26,AC55,251.17411865884606,0.1,100.0,87.4254898405758,254.6065328048555,266.0748397558758,226.21726326129124,-190.09806633010987,0.06063283851015013,0.027908773078192683
AC240|stiff/soft|1216003731-27,AC240,80.67483691834016,0.1,100.0,52.65825288257518,116.30538436109934,117.68424342030043,28.05384105969179,-7.15840144532399,0.19656909642315287,0.12135012954021857
AC240|stiff/soft|1216003731-27,AC240,62.794916501680824,0.1,84.5691382765531,146.6336835617243,73.6259633747113,77.14032880884466,20.369340217098983,-7.370181063736761,1.724948963085284,0.11511377091084402
AC240|stiff/soft|1216003731-27,AC240,69.41445702169034,0.1,100.0,65.58579653584496,97.84880675959766,105.86351186491947,23.500509337599656,-6.684391895047598,0.19331746788235646,0.12054538656142355
AC240|stiff/soft|1216003731-27,AC240,72.98147771278968,0.1,100.0,60.6258338289957,99.91807253472935,105.54907662524337,25.04012092886477,-6.847671463355542,0.19484669009201874,0.12056776586607636
AC240|stiff/soft|1216003731-27,AC240,69.41445702169034,0.15,84.16833667334669,146.6621410263534,93.14747071650426,99.81841202778537,26.735839347286028,-8.40298334425163,1.3584932435199588,0.11574504350562582
AC160|lamellar|1216003754-28,AC160,196.53108375783967,0.1,100.0,46.080951847048006,208.40166754733195,212.58322402094123,120.31137969777022,-50.993474489184365,0.09560400692971853,0.046197841180866915
AC160|lamellar|1216003754-28,AC160,150.87767932958695,0.1,100.0,61.938081779310814,136.11059046636964,147.073316977693,95.96522156494922,-39.64804347757989,0.08914600310126018,0.048387296825923944
AC160|lamellar|1216003754-28,AC160,128.7482229434366,0.1,99.19839679358718,83.4261138400607,102.19481857752434,106.40603903193764,56.634745006303284,-36.15100623069294,0.09709557125501175,0.04960308749120879
AC160|lamellar|1216003754-28,AC160,93.75053162224852,0.3,0.6012024048096193,108.8005739947896,106.57475304498759,121.6012148426534,37.00951998970691,-51.091784539738796,0.09685524121027263,0.04496395128368028
AC160|lamellar|1216003754-28,AC160,122.11808707864337,0.1,98.59719438877755,94.41464225897327,91.71977336077725,111.29204085726292,30.324179241523314,-33.59953387900584,0.09756349214296495,0.04864504634507318
AC55|sinusoidal|1216003919-29,AC55,261.0,0.25,100.0,68.9622623002969,433.01117733953816,433.06499600390543,431.6256065729938,-325.6021241035068,0.053579300787586014,0.027406099291272887
AC55|sinusoidal|1216003919-29,AC55,251.17411865884606,0.05,100.0,82.23318165931761,130.474483507942,130.50390253384364,126.03953646294998,-112.26859541455708,0.04801538356354466,0.027350763758946208
AC55|sinusoidal|1216003919-29,AC55,232.61817623183975,0.05,100.0,84.72898991486578,115.88725170070602,115.92131660461183,111.60889416261365,-101.04804060634012,0.047864006200507195,0.027330049108731398
AC55|sinusoidal|1216003919-29,AC55,223.86078696958046,0.05,100.0,86.16020375325265,108.99033771665393,109.15622930278573,103.4172717356763,-91.42812266003365,0.052646586328146,0.02733066877438927
AC55|sinusoidal|1216003919-29,AC55,207.3226663349704,0.05,100.0,88.36554605821173,94.76389474981023,94.79790027894329,89.49173314184969,-79.88485468830095,0.04879311414683217,0.02733380294929922
AC240|sinusoidal|1216003942-30,AC240,80.67483691834016,0.1,100.0,40.17442873356461,38.76797275953497,38.854537616331655,36.52423101481156,-5.841358253402681,0.03728930448680917,0.004264539159259806
AC240|sinusoidal|1216003942-30,AC240,62.794916501680824,0.1,100.0,58.369425823006196,28.97739604375617,29.008443001223505,27.295739064792023,-5.412097257600237,0.0375706081423552,0.004315454674256688
AC240|sinusoidal|1216003942-30,AC240,59.72577110373697,0.1,100.0,64.10426429306287,26.708720204832378,26.78433540390384,25.28255754467684,-5.322628917883653,0.037838050639128956,0.0043314382068576325
AC240|sinusoidal|1216003942-30,AC240,51.38940628493756,0.1,0.0,144.79863437534812,-0.0043370598670848986,-0.004331204097947668,-0.0044700459284667095,-3.129161060760681,0.03892078089496758,0.006370052616541548
AC240|sinusoidal|1216003942-30,AC240,56.80663233050878,0.1,0.0,146.12939719261013,-0.004023512808033435,-0.0040154015343269326,-0.004138905282554183,-3.4238292694258665,0.03966896327146903,0.006922079105555967
AC160|TipCheck|1216004009-31,AC160,186.410339896839,0.1,100.0,83.1976541755882,87.42711463623209,93.07366556233437,47.19800443057564,-75.57051700225155,0.7260171897935955,0.4244663184237718
AC160|TipCheck|1216004009-31,AC160,167.70557380920462,0.1,100.0,87.49323433165219,63.250295199923364,63.6265835703916,40.248870924845285,-55.59085434355324,0.7060141204397092,0.39675330836458705
AC160|TipCheck|1216004009-31,AC160,159.06925468791755,0.15,97.59519038076152,91.68306181239772,73.96833736824796,81.61755204319982,46.64984641754445,-75.40184416267681,0.6736006515545733,0.37744997966574867
AC160|TipCheck|1216004009-31,AC160,176.81078308849894,0.1,100.0,84.09759074305052,67.30242963207112,70.78539546816248,43.35583812405861,-66.93769484741921,0.6431698066987794,0.34854757926898156
AC160|TipCheck|1216004009-31,AC160,167.70557380920462,0.6,89.37875751503006,101.39233469257725,124.45189090720483,125.59190303903871,102.05744761735579,-118.37930260536648,0.7375415826314035,0.37663083903272976
AC55|flat|1216004135-32,AC55,261.0,0.25,100.0,37.88784749389904,473.05433324945403,473.5865680614077,469.6558868687633,-254.26456626949607,0.03719827872793444,0.0015268200421344534
AC55|flat|1216004135-32,AC55,241.7181528124448,0.05,100.0,51.03449176184327,186.11160715185667,186.53198518572518,178.19296680556815,-89.28873059971819,0.03731279532916809,0.0015823247327649956
AC55|flat|1216004135-32,AC55,158.48473701238436,0.05,0.0,93.63824049554994,56.88390939977929,56.89314675413384,56.77667526502019,-61.46804468021361,0.03737712904257648,0.0016044838170577221
AC55|flat|1216004135-32,AC55,171.12705801755828,0.05,100.0,87.07855109143279,62.740858255427234,62.755345039593514,62.63986698193687,-66.11903229830564,0.03713148403262872,0.001697347118729463
AC55|flat|1216004135-32,AC55,177.8215143386139,0.05,100.0,81.47275022812245,64.98835790525698,65.02678280906639,64.60529858664916,-68.25076104129285,0.037671386539446815,0.0015648359586094237
AC240|lamellar|1216004158-33,AC240,80.67483691834016,0.1,100.0,59.91270499889521,63.8719678714634,73.75930086488066,12.828700127476347,-11.242754952732152,0.5436593116858675,0.271331136028248
AC240|lamellar|1216004158-33,AC240,62.794916501680824,0.1,90.78156312625251,146.58125377287607,49.57580021553829,59.1863793118884,7.235182553140257,-10.097867383412195,1.3299923916170517,0.2633817549850822
AC240|lamellar|1216004158-33,AC240,72.98147771278968,0.1,100.0,64.15524664192547,62.11650578361432,71.81808908210252,10.877155251355104,-10.669031316310905,0.5309071864569186,0.27943762326178584
AC240|lamellar|1216004158-33,AC240,69.41445702169034,0.1,100.0,69.47004252735897,59.20955356863785,65.10127357262388,9.819412216465453,-10.424519031308257,0.5190786648887415,0.2803870113120002
AC240|lamellar|1216004158-33,AC240,76.73179792327812,0.1,100.0,61.89708992088699,65.33617755331763,73.41595585862736,11.871850315741991,-11.080096046808311,0.5405477599476055,0.2785659318829888
AC160|flat|1216004224-34,AC160,186.410339896839,0.1,100.0,65.59526150445633,48.88099395215044,48.91157955555922,48.71729571929126,-41.36871432708953,0.0377408635353526,0.002057441909728851
AC160|flat|1216004224-34,AC160,150.87767932958695,0.1,100.0,81.63312574404922,35.34660810936641,35.39598996565826,35.1344408470137,-33.767577342531,0.03827281622903894,0.0022549866645995807
AC160|flat|1216004224-34,AC160,143.10794480393568,0.1,100.0,86.33716460930026,31.01635827770242,31.04189449781665,30.7850822973364,-32.187130645788564,0.03741003844019115,0.002005395018187456
AC160|flat|1216004224-34,AC160,122.11808707864337,0.25,97.39478957915831,90.0376142391745,48.685664431039946,48.71027520081777,48.28365192950267,-51.647774892735924,0.0349839892690024,0.0018730050249018192
AC160|flat|1216004224-34,AC160,135.7383276108635,0.15,100.0,85.44728336329005,40.36078275604087,40.37823485250083,40.04272084272511,-40.87272771701003,0.03777554899371042,0.001980702112200708
AC55|stiff/soft|1216004349-35,AC55,261.0,0.25,100.0,76.78544547531666,488.77355232622944,494.21612541117014,432.1592504233896,-408.5248544711063,0.19871675536764752,0.08274826954469265
AC55|stiff/soft|1216004349-35,AC55,261.0,0.05,100.0,84.25465930948847,155.00339143415445,155.26666478666604,134.54905231775942,-135.57617329335753,0.13595812463140117,0.07861380480032619
AC55|stiff/soft|1216004349-35,AC55,232.61817623183975,0.05,100.0,86.23816214214804,134.1247491762054,134.63056541424248,111.39672335660323,-118.38795213313746,0.13475115636017054,0.07849447343219378
AC55|stiff/soft|1216004349-35,AC55,215.43308762206925,0.05,100.0,87.34686455011482,118.70641567837258,118.88478297949334,96.62700655290298,-106.24874642444857,0.13567495835839055,0.07771894506335256
AC55|stiff/soft|1216004349-35,AC55,207.3226663349704,0.05,100.0,88.0446744287797,112.67685193157467,112.7263685718357,89.29850517568151,-100.10311845060608,0.1373083574623228,0.07829088594992115'''


P1_JSON = r'''{"layers":[{"W":[[0.09746809303760529,-0.375398188829422,0.0890929251909256,-0.19642913341522217,0.2364889234304428,
-0.31562912464141846,0.0265241339802742,0.06771399825811386,0.27112239599227905,0.045347560197114944,-0.00462145172059536,
-0.13690966367721558,-0.023050842806696892,0.1800672709941864,0.29495158791542053,-0.07923050224781036,-0.055532198399305344,
0.18257100880146027,-0.014031614176928997,0.4693654179573059,-0.319397509098053,-0.031507708132267,0.14072160422801971,
-0.10540620982646942],[-0.3256712555885315,-0.12478817999362946,-0.17706851661205292,0.13308605551719666,-0.23726476728916168,
-0.054163988679647446,0.039248403161764145,-0.004331965930759907,0.0979519635438919,0.1662301868200302,-0.05851973220705986,
0.08358447998762131,-0.0057723321951925755,0.2304254025220871,-0.10115240514278412,-0.13158436119556427,0.202541321516037,
0.05412418022751808,0.07810820639133453,0.02757626213133335,0.01797841303050518,-0.15429949760437012,0.1261133998632431,
-0.21139514446258545],[0.14456529915332794,-0.009044197387993336,-0.26961857080459595,0.25344783067703247,
-0.031014172360301018,0.05996834859251976,-0.03126618266105652,-0.12869364023208618,0.18998022377490997,-0.03036932833492756,
-0.23641547560691833,-0.020617246627807617,0.082480289041996,0.1504192054271698,-0.21572358906269073,-0.030433913692831993,
-0.2308022379875183,-0.09137678146362305,0.13461807370185852,-0.2920495569705963,0.13557732105255127,-0.06809486448764801,
0.17239336669445038,-0.24319832026958466],[-0.3479701578617096,-0.18854445219039917,0.12649397552013397,-0.1305273175239563,
0.11153910309076309,0.0982087180018425,-0.07186700403690338,0.2878633141517639,-0.07527055591344833,-0.11629887670278549,
0.05830883979797363,0.011924810707569122,-0.009908175095915794,0.1305294930934906,-0.12287379056215286,-0.07975270599126816,
-0.10010241717100143,-0.13206005096435547,-0.24705404043197632,-0.11523262411355972,0.15241622924804688,-0.05219734460115433,
0.12224507331848145,0.17440898716449738],[-0.0031178605277091265,0.22277091443538666,-0.19659939408302307,
0.14017310738563538,-0.2056322544813156,0.055118072777986526,0.19279196858406067,-0.09872844815254211,0.05813229829072952,
-0.20545819401741028,0.1080055683851242,-0.1473035365343094,0.010293867439031601,0.28286221623420715,-0.00382901169359684,
-0.07048555463552475,0.09156589210033417,-0.35217636823654175,0.009343437850475311,-0.20103393495082855,-0.09022913128137589,
0.3560291826725006,-0.05322198197245598,0.19517245888710022],[-0.15163561701774597,-0.09421379119157791,0.26385578513145447,
0.18157824873924255,-0.34646347165107727,-0.07239575684070587,0.23518140614032745,0.17008183896541595,0.061931710690259933,
0.09024927020072937,-0.092140331864357,0.24806030094623566,-0.1921735554933548,-0.15409822762012482,0.291852205991745,
0.11526857316493988,0.07332494854927063,0.11044516414403915,0.10992126911878586,-0.0737481564283371,-0.2514137327671051,
-0.004290740471333265,-0.17845584452152252,-0.12892605364322662],[0.2205289602279663,0.18460139632225037,-0.20922397077083588,
-0.06736557185649872,0.21726782619953156,-0.3971802592277527,-0.12151920795440674,-0.15787860751152039,-0.013421820476651192,
-0.23048895597457886,-0.08742845058441162,0.2651037573814392,0.1955445110797882,-0.13738806545734406,-0.2184898853302002,
0.010478140786290169,-0.00024920946452766657,0.002046366222202778,-0.0032021242659538984,-0.08475758880376816,
0.12638404965400696,-0.0841950923204422,0.015226258896291256,-0.14322948455810547],[-0.12979549169540405,0.27836546301841736,
0.21535447239875793,-0.15135031938552856,0.23258784413337708,-0.381631076335907,-0.1269732564687729,-0.36873266100883484,
0.18288110196590424,-0.16062262654304504,-0.02518157660961151,-0.2570588290691376,0.13256919384002686,0.1379701793193817,
0.3133571147918701,-0.17535880208015442,-0.01459957379847765,-0.060257814824581146,0.1871582567691803,-0.0074477652087807655,
-0.11559030413627625,-0.12206599861383438,-0.09817705303430557,0.04016109183430672],[0.11050227284431458,-0.15538401901721954,
0.11308535188436508,0.22390830516815186,-0.09595600515604019,-0.1675659716129303,0.4782920479774475,-0.12969711422920227,
-0.2427636981010437,-0.04255625605583191,0.015872187912464142,0.09868069738149643,0.03963883966207504,-0.0017745238728821278,
0.1763003021478653,0.050103556364774704,0.03209657967090607,-0.16468892991542816,-0.002117266645655036,0.1340823620557785,
-0.10326261073350906,-0.1430571973323822,0.0095490338280797,-0.10578448325395584],[0.14977960288524628,-0.008723307400941849,
-0.13669323921203613,0.010148735716938972,-0.13417495787143707,0.08592816442251205,-0.16614897549152374,-0.16395804286003113,
0.04159318655729294,0.04170076176524162,0.11091405898332596,0.0835883840918541,0.4260435700416565,0.00216551311314106,
-0.029652895405888557,0.5115624666213989,-0.2894793152809143,-0.14410589635372162,0.17442592978477478,0.08710328489542007,
0.1464533507823944,-0.2309272289276123,-0.14911949634552002,0.10983426868915558],[-0.2359617054462433,-0.3087790310382843,
-0.09922881424427032,0.0168682262301445,-0.0019344512838870287,-0.03201204165816307,0.06430930644273758,-0.1384800374507904,
0.3896518647670746,-0.35235539078712463,0.4600713551044464,-0.058011021465063095,0.02146136201918125,-0.20726069808006287,
0.0298259686678648,-0.02035696431994438,-0.1989852339029312,0.12682601809501648,0.03638134524226189,0.031490031629800797,
-0.061387740075588226,-0.14358453452587128,0.4346265494823456,-0.3073604106903076],[0.24695301055908203,-0.1406194418668747,
0.11979816854000092,0.1779364049434662,0.5150055289268494,0.20156213641166687,0.29693806171417236,0.16231553256511688,
-0.08011241257190704,-0.08272217959165573,-0.4262097179889679,0.009207108989357948,-0.1035875603556633,-0.09677451103925705,
-0.14410439133644104,-0.008628089912235737,0.10016577690839767,-0.12819086015224457,0.31738579273223877,-0.22075799107551575,
0.026175422593951225,-0.24275746941566467,0.041556213051080704,-0.15046820044517517],[-0.058794889599084854,
0.08367327600717545,-0.013996985740959644,-0.099144347012043,0.22133685648441315,-0.054975248873233795,-0.27657637000083923,
0.1083962470293045,0.26627498865127563,-0.24108797311782837,-0.13042689859867096,0.110011525452137,-0.17508885264396667,
-0.13805252313613892,0.26010259985923767,-0.15813741087913513,-0.3062054514884949,-0.18385088443756104,-0.19610849022865295,
-0.22871482372283936,-0.027936577796936035,0.09665723145008087,0.16855916380882263,0.2123798131942749],[-0.3952893614768982,
0.1425211876630783,-0.24988166987895966,-0.06353256106376648,0.28327614068984985,-0.21613234281539917,0.02710665948688984,
-0.031577445566654205,-0.03202866390347481,0.1750325709581375,0.02665034495294094,0.1769622266292572,-0.08279872685670853,
-0.1799602210521698,0.06966156512498856,0.04481804370880127,0.19857542216777802,-0.0469110868871212,-0.048810191452503204,
-0.17305701971054077,-0.008388795889914036,-0.316436767578125,0.16168561577796936,-0.015267332084476948],[-0.018504805862903595,
0.11266195774078369,-0.13561296463012695,-0.06073271483182907,0.10010706633329391,0.15464960038661957,-0.15166907012462616,
-0.12505406141281128,-0.08168726414442062,0.538627564907074,0.10822021961212158,0.11143934726715088,-0.12031617015600204,
-8.293477003462613e-05,0.18866583704948425,-0.26127177476882935,-0.10508666187524796,0.247537761926651,0.18310146033763885,
0.09006857126951218,0.1933245211839676,-0.4055047929286957,-0.425392210483551,-0.16898894309997559],[-0.15464921295642853,
-0.3826305568218231,0.2840282618999481,0.0451509952545166,0.0467936210334301,-0.31395423412323,-0.09060489386320114,
-0.005160235334187746,-0.023375123739242554,0.07701331377029419,-0.09127962589263916,-0.2681376338005066,-0.007885217666625977,
0.04952390119433403,-0.2856590449810028,0.13168925046920776,-0.07272431999444962,-0.1490575671195984,-0.12361390143632889,
-0.007998187094926834,0.10462256520986557,-0.06832904368638992,-0.17931708693504333,0.25810593366622925],[-0.29326218366622925,
0.09576115012168884,0.20629802346229553,0.11353686451911926,0.25634363293647766,0.1260484904050827,-0.31209152936935425,
0.22054089605808258,-0.29257258772850037,-0.23149555921554565,0.17196092009544373,-0.21553602814674377,0.015119493938982487,
0.23979322612285614,-0.19161300361156464,0.3577856421470642,0.1327599734067917,-0.055803053081035614,0.34083765745162964,
0.31791314482688904,-0.03483742102980614,-0.07986028492450714,-0.04307442903518677,-0.05929499492049217],[0.19178727269172668,
0.008551742881536484,0.012486233375966549,0.1550852507352829,-0.23668992519378662,-0.048874542117118835,-0.03879078850150108,
0.0029453241731971502,-0.056487660855054855,-0.0545763224363327,-0.11410381644964218,-0.27375078201293945,
-0.011726323515176773,0.013184878043830395,-0.31678423285484314,-0.30820849537849426,-0.15069960057735443,
0.12151291221380234,-0.26982587575912476,0.2263503521680832,-0.17396633327007294,-0.12811033427715302,0.10756967961788177,
0.24505454301834106],[-0.11234356462955475,0.12079564481973648,-0.20495641231536865,0.12630197405815125,-0.09770648181438446,
0.004736580420285463,0.1589164137840271,0.13259044289588928,0.14569248259067535,0.022714823484420776,-0.20169924199581146,
-0.27460017800331116,0.2300584614276886,-0.19230005145072937,0.3481464087963104,0.3005710244178772,-0.3090018928050995,
-0.040383562445640564,0.09771295636892319,0.19849145412445068,0.1916283220052719,0.012950301170349121,-0.2435152679681778,
-0.13054722547531128],[0.19413498044013977,-0.0395730696618557,0.1759777069091797,-0.02035902440547943,-0.0033598877489566803,
-0.12554185092449188,-0.08665589243173599,-0.20307102799415588,-0.10852312296628952,-0.399707555770874,-0.18654349446296692,
-0.1641499400138855,0.15762299299240112,-0.019866997376084328,0.3336395025253296,0.1683034598827362,-0.032218825072050095,
-0.06350409984588623,0.28701505064964294,-0.14659477770328522,-0.0899915099143982,-0.2981105446815491,0.07347378879785538,
0.27773934602737427],[-0.09645077586174011,-0.2559395730495453,0.005996848456561565,0.033724620938301086,-0.07138656079769135,
-0.05240718647837639,-0.07972557842731476,-0.19550730288028717,-0.03442947566509247,0.29234856367111206,-0.17970509827136993,
-0.0816773772239685,0.09765443205833435,-0.08323889225721359,-0.07667212933301926,0.14838440716266632,0.007804887369275093,
-0.1949494630098343,-0.38633930683135986,-0.12830236554145813,-0.11909505724906921,0.04121721535921097,0.07529305666685104,
0.021580655127763748],[0.10977500677108765,0.1292477697134018,-0.1429857462644577,0.04206353798508644,-0.07920211553573608,
-0.252463698387146,0.01290810015052557,0.0657559409737587,0.3178062438964844,0.17083102464675903,0.01419634185731411,
-0.1766177862882614,0.3048332929611206,0.14351385831832886,-0.2728145718574524,0.21866104006767273,0.21940496563911438,
0.13947732746601105,-0.22889888286590576,0.1630648821592331,0.4562464654445648,-0.282306432723999,0.14774897694587708,
-0.09025298058986664],[0.00443806080147624,-0.2625023424625397,-0.10377342253923416,-0.47883880138397217,-0.2470969706773758,
0.20684725046157837,0.14972709119319916,-0.12392592430114746,-0.3850628435611725,-0.12040649354457855,-0.0426776297390461,
-0.21183261275291443,-0.25886714458465576,-0.13530920445919037,0.23126327991485596,-0.13869306445121765,-0.01588372327387333,
-0.08028432726860046,-0.2209979146718979,0.05744779482483864,0.15443263947963715,-0.5374047160148621,0.15021565556526184,
-0.04253951460123062],[0.1679590940475464,0.0013602233957499266,-0.20469675958156586,0.13342425227165222,0.10621657967567444,
-0.29030752182006836,-0.034845978021621704,-0.031878866255283356,0.08039317280054092,0.17256677150726318,-0.09339091926813126,
-0.23861858248710632,0.07000714540481567,-0.1732197254896164,0.14427095651626587,-0.061701007187366486,-0.24837245047092438,
0.10020376741886139,-0.08477142453193665,-0.0895773321390152,-0.2833182215690613,0.19839854538440704,-0.23064321279525757,
-0.1613025963306427],[0.12344232201576233,-0.10158304125070572,0.08607294410467148,0.03811898082494736,-0.1253008097410202,
-0.2710557281970978,-0.010058972984552383,0.05785161629319191,-0.1293162852525711,0.1338486671447754,-0.18002061545848846,
-0.13163408637046814,-0.06948995590209961,-0.14611265063285828,0.15206781029701233,0.39128756523132324,-0.008908732794225216,
0.24135331809520721,-0.012194710783660412,-0.2093750387430191,0.19960343837738037,0.08830278366804123,0.13107001781463623,
0.010514567606151104],[-0.1774377077817917,0.021774262189865112,0.19645945727825165,-0.33073726296424866,0.11585288494825363,
-0.0824323520064354,-0.09549028426408768,0.05550926551222801,0.02894180454313755,-0.01339853648096323,0.09333692491054535,
0.04965611919760704,0.08029895275831223,-0.09476611763238907,-0.12067753821611404,-0.05194449424743652,0.08998425304889679,
0.08587998151779175,-0.06273800879716873,-0.0742616355419159,-0.1685684621334076,0.03306959941983223,-0.31786295771598816,
0.2905782461166382],[0.07832228392362595,-0.19165430963039398,0.14956620335578918,-0.23965655267238617,-0.023491976782679558,
-0.11898922175168991,-0.20457543432712555,-0.052504926919937134,0.04151172935962677,-0.04651706665754318,-0.017694635316729546,
0.14113329350948334,-0.05085379257798195,0.44310668110847473,-0.02362513542175293,-0.014646514318883419,0.17881953716278076,
-0.07062598317861557,0.08339196443557739,-0.10987473279237747,0.1662703901529312,0.14073805510997772,0.06643413007259369,
-0.19621792435646057],[-0.2316027134656906,-0.3214147388935089,0.14167420566082,0.03566713258624077,-0.296675443649292,
0.03260806202888489,-0.053505949676036835,-0.22128362953662872,0.3060305714607239,-0.11026634275913239,-0.2762717306613922,
0.3517868220806122,0.09946758300065994,-0.07534041255712509,-0.0516761839389801,-0.04472200945019722,0.12606830894947052,
-0.2443721741437912,0.3484903872013092,0.18818172812461853,0.009995789267122746,-0.0409536249935627,-0.02000400610268116,
0.2932523787021637],[-0.23339417576789856,-0.0004297777486499399,0.06961053609848022,0.12505319714546204,0.26826155185699463,
0.3497544527053833,0.10422863811254501,0.025369949638843536,0.09171108901500702,-0.1018974706530571,-0.09783424437046051,
0.11340729892253876,0.31037285923957825,0.20233222842216492,-0.05791596695780754,-0.09832941740751266,-0.37417009472846985,
0.26594188809394836,-0.09567298740148544,0.1644906848669052,0.24556811153888702,-0.12057898193597794,-0.31479138135910034,
-0.13443975150585175],[-0.08986625075340271,-0.2461874932050705,-0.2281310111284256,0.35259705781936646,0.03259911388158798,
-0.029127223417162895,0.26743385195732117,0.11515805125236511,0.1198263168334961,-0.06192277371883392,0.17189975082874298,
-0.21660350263118744,0.07773426175117493,0.07335488498210907,-0.04211438447237015,-0.055949866771698,-0.1682153195142746,
-0.14500650763511658,-0.02203438989818096,0.03450425714254379,0.02955126203596592,-0.1784527599811554,0.01585623063147068,
0.24713940918445587],[0.12869760394096375,-0.1389589160680771,-0.0649065226316452,-0.1994616538286209,0.04435744136571884,
0.007565517444163561,0.2687259018421173,0.05492885410785675,0.1734696328639984,0.1985301971435547,0.36531415581703186,
-0.24474118649959564,-0.016619065776467323,-0.2213081270456314,0.022074541077017784,-0.15616872906684875,-0.0683356374502182,
-0.37595030665397644,0.10045742988586426,-0.2165432721376419,0.22524869441986084,-0.029858501628041267,-0.04917240887880325,
-0.0632036104798317],[-0.12614847719669342,0.09776076674461365,0.12824250757694244,0.10457272082567215,0.03608820214867592,
-0.045579805970191956,-0.23168417811393738,0.18673424422740936,0.2629348337650299,0.05397310480475426,-0.45892757177352905,
-0.30304408073425293,-0.3742275536060333,-0.1598069816827774,-0.14163057506084442,-0.16622242331504822,-0.08508223295211792,
0.012702448293566704,-0.15569575130939484,-0.0639614686369896,0.258536696434021,-0.07395002990961075,-0.025517474859952927,
-0.09671404212713242],[0.027303485199809074,0.4139086604118347,0.03095841035246849,0.19816267490386963,0.007143068127334118,
-0.26121219992637634,-0.09714390337467194,0.15624450147151947,-0.2265753448009491,-0.026147907599806786,-0.033765580505132675,
0.41525667905807495,-0.0689922571182251,-0.2198675274848938,-0.05028827488422394,0.02526850625872612,-0.34301483631134033,
0.013873554766178131,0.1544942706823349,0.04535660147666931,-0.06363537907600403,-0.10336312651634216,0.3779805302619934,
0.2833133339881897],[0.178754985332489,0.07925695180892944,0.15107619762420654,-0.08562879264354706,-0.06648188829421997,
-0.047420624643564224,-0.07014188915491104,-0.4179677665233612,0.06014946103096008,-0.2826562225818634,0.012372534722089767,
0.23905415832996368,-0.3375467360019684,-0.08600804209709167,0.2086140364408493,0.11106694489717484,0.05691910907626152,
-0.06748362630605698,-0.2293052226305008,0.30829960107803345,0.5365527868270874,0.03588945418596268,0.17838779091835022,
-0.07279398292303085],[0.3194177746772766,0.007504898589104414,-0.3201715052127838,0.05983973294496536,0.2959981858730316,
0.24632152915000916,-0.07552926987409592,-0.22149941325187683,-0.1120801493525505,0.0857304036617279,0.08720871061086655,
-0.09339291602373123,-0.12120597809553146,0.14552998542785645,0.07065004855394363,0.07275936752557755,0.12333739548921585,
0.13556523621082306,-0.22035324573516846,0.009568003937602043,0.20481844246387482,-0.004143755417317152,0.033411093056201935,
0.2182001769542694],[0.15134836733341217,-0.05621400475502014,0.008041063323616982,-0.04391809180378914,0.10894957929849625,
0.3378959894180298,-0.07558903098106384,-0.3311375081539154,-0.07280176132917404,0.21926595270633698,-0.121125727891922,
0.14228881895542145,0.29803144931793213,0.14640261232852936,-0.019297625869512558,-0.10134364664554596,-0.00201920373365283,
-0.11323752999305725,-0.32699647545814514,-0.14522656798362732,-0.6615152359008789,-0.11089374870061874,0.19472786784172058,
-0.06633903831243515],[-0.17237389087677002,-0.039389871060848236,-0.01917104609310627,-0.01125591341406107,
0.05549218878149986,-0.1590002328157425,0.48015889525413513,-0.2934863269329071,-0.08721861988306046,-0.23702268302440643,
-0.2428796887397766,-0.21142423152923584,-0.07879054546356201,0.3136126399040222,-0.28619030117988586,0.05741722881793976,
-0.11301538348197937,-0.12187594920396805,0.015846848487854004,0.15288133919239044,-0.15347757935523987,0.0784207209944725,
-0.006900403182953596,-0.08405058830976486],[-0.24406051635742188,0.25576451420783997,0.29457563161849976,
-0.03089011460542679,0.21738040447235107,0.22567304968833923,0.3719983994960785,0.022440558299422264,0.008374666795134544,
0.09339562058448792,-0.08793827146291733,0.07727767527103424,0.1182464063167572,-0.07315835356712341,0.02508576214313507,
0.02047266624867916,-0.2925397753715515,0.18601439893245697,-0.12096647173166275,-0.03226909786462784,0.05632424354553223,
0.08570017665624619,0.25639766454696655,-0.14261259138584137],[-0.16944432258605957,-0.16072453558444977,-0.22009733319282532,
-0.14548978209495544,0.2268742173910141,-0.14502392709255219,-0.14938360452651978,0.017793387174606323,-0.31544229388237,
-0.0036455057561397552,-0.06386218965053558,0.2955970764160156,-0.031561389565467834,0.14137840270996094,-0.05575396865606308,
-0.0694393441081047,-0.1543513536453247,-0.09913370758295059,0.09664490073919296,0.07415581494569778,-0.02332575060427189,
-0.07895894348621368,0.0504370741546154,-0.16262812912464142],[0.09081658720970154,-0.2261342704296112,-0.2524259090423584,
-0.18913067877292633,-0.001307487371377647,-0.1831866353750229,0.27247554063796997,0.25849270820617676,0.05591008812189102,
-0.3430951237678528,0.09054993093013763,0.39310598373413086,0.26738205552101135,-0.037994228303432465,-0.2372264862060547,
-0.1292380541563034,-0.014691037125885487,0.22836193442344666,-0.09203332662582397,-0.023640984669327736,-0.13495467603206635,
-0.1191384494304657,-0.3328925371170044,0.03701214864850044],[0.033245064318180084,-0.16750270128250122,-0.1780666708946228,
0.2561812102794647,0.16761451959609985,0.020283278077840805,0.007515165023505688,0.2742626667022705,-0.06779923290014267,
-0.37216833233833313,-0.1367855817079544,0.09317310154438019,-0.03737141564488411,-0.006315133068710566,0.33449462056159973,
-0.10022585093975067,0.44558653235435486,-0.19055087864398956,-0.05518987029790878,0.0391252264380455,0.06833022832870483,
0.08944062888622284,-0.13890138268470764,-0.28333839774131775],[0.011317894794046879,0.12518809735774994,0.0008255448774434626,
-0.046163372695446014,0.32393020391464233,0.047540683299303055,0.1600954234600067,0.18758481740951538,0.1794450283050537,
0.23060870170593262,-0.018997302278876305,0.4604664444923401,0.18360395729541779,0.39350706338882446,0.39962396025657654,
0.08687947690486908,-0.045503463596105576,-0.2526511549949646,-0.16057641804218292,-0.00391671247780323,0.030411887913942337,
0.22074013948440552,-0.07396692782640457,0.0866914615035057],[0.09785193204879761,0.3528277277946472,0.11429721862077713,
-0.17859429121017456,0.03090449795126915,-0.032338399440050125,0.21568913757801056,0.276210755109787,0.22775320708751678,
0.13655757904052734,-0.0781695768237114,0.2098277360200882,0.26420432329177856,0.06206751987338066,0.056114260107278824,
-0.1356787383556366,0.23261474072933197,-0.1641564816236496,-0.16373080015182495,0.12722148001194,0.06466466933488846,
-0.31964802742004395,0.03905704244971275,0.4330422282218933],[-0.08457886427640915,0.17439763247966766,-0.06254301220178604,
-0.03387335315346718,-0.17477059364318848,0.058404695242643356,-0.08035609126091003,0.07755318284034729,0.36202606558799744,
-0.006200951058417559,0.01696866936981678,0.12509262561798096,-0.09187313169240952,0.08818408101797104,-0.042461033910512924,
0.194774329662323,0.04735907167196274,0.27873626351356506,0.09912454336881638,-0.21060597896575928,-0.2673703134059906,
-0.2023308426141739,0.06453957408666611,-0.24768564105033875],[0.21705414354801178,-0.12691769003868103,0.1909402459859848,
-0.2905500531196594,0.2182968705892563,0.11344736814498901,-0.11286550015211105,0.039271462708711624,0.2502468228340149,
0.27776795625686646,-0.0358898863196373,0.2203783094882965,-0.1027090847492218,0.03699984401464462,-0.0044782632030546665,
0.2715998589992523,-0.2908904254436493,-0.36640647053718567,-0.04937722906470299,0.12212661653757095,-0.15174375474452972,
-0.13417375087738037,-0.0110553577542305,-0.04158223420381546],[-0.16402021050453186,0.09175185114145279,-0.07912477105855942,
-0.1569761484861374,0.24566352367401123,0.34948375821113586,-0.05566892400383949,-0.2104562371969223,0.18054375052452087,
-0.049583274871110916,-0.08199676871299744,0.043171558529138565,0.031394343823194504,-0.01578916609287262,
-0.14695784449577332,-0.20750360190868378,0.06423313170671463,0.028117723762989044,0.2668898105621338,0.2971029281616211,
-0.2709513008594513,-0.044424306601285934,0.08278796821832657,0.15106697380542755],[0.18568773567676544,-0.29866546392440796,
-0.048720233142375946,0.08748192340135574,-0.04711078479886055,-0.0012821161653846502,-0.029441386461257935,
0.1929934024810791,-0.18258513510227203,0.1510259211063385,-0.24125328660011292,0.07011060416698456,-0.06624481081962585,
0.04247152805328369,0.12725414335727692,-0.09253149479627609,-0.1283370405435562,0.05882121995091438,0.22754891216754913,
0.4328770637512207,0.024816708639264107,0.14313456416130066,0.158929243683815,0.20412524044513702],[0.18287260830402374,
-0.03719596564769745,0.1389828473329544,-0.14539527893066406,0.09765399247407913,-0.08855108171701431,0.07496102899312973,
0.0212872177362442,0.25400570034980774,0.1547262966632843,-0.25105366110801697,-0.09598859399557114,0.02219179831445217,
-0.16945241391658783,-0.15563234686851501,0.004420211538672447,0.4638711214065552,0.13311302661895752,0.31302058696746826,
0.007285721134394407,0.05961538851261139,0.013566624373197556,0.05474492534995079,-0.11549754440784454],[-0.1197173222899437,
0.008410753682255745,-0.07356017082929611,0.20000243186950684,0.042873769998550415,-0.18946541845798492,0.042814046144485474,
0.3128906190395355,-0.1250210404396057,-0.01817895658314228,-0.12663552165031433,-0.1810823529958725,-0.07966108620166779,
0.12824197113513947,-0.09801515191793442,0.173556849360466,0.16063988208770752,-0.11264876276254654,-0.2965221703052521,
0.30057355761528015,-0.18207210302352905,-0.17031186819076538,0.1999484747648239,-0.1613806188106537],[-0.23344972729682922,
-0.17991282045841217,-0.36979442834854126,0.0016033865977078676,0.1962631493806839,0.06550753116607666,-0.18321183323860168,
0.10643387585878372,-0.10451260209083557,0.18642568588256836,0.06471405923366547,-0.10795986652374268,0.21103039383888245,
0.053632501512765884,0.24081240594387054,0.37738507986068726,0.13246417045593262,0.055968184024095535,0.13815690577030182,
-0.3239266872406006,-0.05150989070534706,-0.056403618305921555,0.24319548904895782,0.21606041491031647],[0.033376727253198624,
0.04640847444534302,0.03159714490175247,-0.30260205268859863,-0.042652636766433716,-0.32704880833625793,0.20913077890872955,
0.0326225571334362,-0.38911938667297363,-0.21723762154579163,-0.42659589648246765,-0.34025830030441284,0.18966202437877655,
-0.006465245503932238,0.0007392528932541609,-0.13537999987602234,0.019407154992222786,0.23568664491176605,
0.0397905670106411,-0.12974105775356293,0.24799837172031403,0.022074954584240913,-0.01465118769556284,-0.05469872057437897],
[0.17307709157466888,-0.09410043060779572,-0.013915244489908218,-0.39882680773735046,-0.006743132136762142,
-0.25625425577163696,0.030680131167173386,0.25705984234809875,0.021401936188340187,-0.012275394052267075,0.24596567451953888,
-0.001675802399404347,-0.5201612114906311,0.03333069384098053,-0.23564474284648895,0.18285828828811646,-0.21646763384342194,
-0.1560574173927307,0.026597781106829643,-0.12522345781326294,-0.15596728026866913,-0.09816589206457138,-0.22885161638259888,
-0.005786591675132513],[0.18050719797611237,0.11289732903242111,-0.026554593816399574,-0.31918174028396606,
-0.01163475401699543,0.36745068430900574,0.15778477489948273,0.3202463686466217,0.10426968336105347,-0.09223991632461548,
0.17411859333515167,-0.16944009065628052,0.26661792397499084,-0.18286822736263275,-0.04006783664226532,0.1884901374578476,
-0.07102825492620468,0.06583429127931595,0.1640753298997879,0.1541212499141693,-0.20417821407318115,0.26234474778175354,
0.29374679923057556,0.07217399775981903],[-0.028196655213832855,-0.044952623546123505,-0.12836810946464539,
-0.05988806486129761,-0.22027498483657837,0.09763067215681076,-0.14564019441604614,-0.13253441452980042,-0.060077179223299026,
-0.02201049029827118,-0.2406005561351776,0.02905619889497757,-0.16175073385238647,-0.1958361715078354,-0.013468564487993717,
0.08378984779119492,0.03331185504794121,-0.31693583726882935,0.022237975150346756,0.07649893313646317,-0.16222959756851196,
-0.1105111837387085,-0.20600050687789917,-0.08771871775388718],[0.23670163750648499,0.11174565553665161,0.20742732286453247,
0.2698015868663788,0.15211272239685059,-0.08339859545230865,-0.06650307029485703,-0.02608616277575493,-0.08076190203428268,
0.10650152713060379,0.485424280166626,-0.13844941556453705,0.007541147526353598,-0.09235209971666336,-0.06498081982135773,
-0.16581940650939941,0.19429422914981842,-0.028530875220894814,0.048994340002536774,-0.26439613103866577,0.05126204714179039,
-0.23535381257534027,0.007316837552934885,0.06925056129693985],[0.04870065301656723,-0.29518556594848633,0.1422254741191864,
0.2916628420352936,0.13309788703918457,-0.1255893111228943,-0.1851920187473297,-0.025267507880926132,0.07193954288959503,
0.09209787845611572,0.24894459545612335,0.21649280190467834,-0.006097767502069473,0.027019888162612915,0.18153931200504303,
-0.16950365900993347,-0.07786588370800018,0.2620988190174103,-0.00406850129365921,-0.1092512384057045,0.09854666888713837,
0.08324858546257019,0.023737814277410507,0.14497029781341553],[-0.09046155959367752,0.35792243480682373,0.2289426028728485,
0.06934460252523422,0.12703494727611542,-0.25951921939849854,0.16326026618480682,-0.21448154747486115,-0.04249121993780136,
0.18006311357021332,0.2018272876739502,-0.10539582371711731,-0.3594779670238495,-0.0752788782119751,-0.10932079702615738,
0.07396485656499863,0.03280997276306152,-0.04533199965953827,-0.06301922351121902,0.11887601017951965,-0.14651606976985931,
-0.11957085132598877,0.03739349544048309,0.05179574340581894],[-0.08151819556951523,0.28303250670433044,0.07701808959245682,
0.035789716988801956,-0.31928038597106934,-0.02382558584213257,-0.27778682112693787,0.3392123281955719,-0.15695084631443024,
0.20218847692012787,0.10038334876298904,-0.2006019651889801,0.3203115165233612,0.05184398218989372,0.1913823038339615,
-0.4435018002986908,-0.11896195262670517,-0.2789173722267151,0.18220576643943787,0.0025649394374340773,0.01989062875509262,
-0.14912506937980652,0.14732009172439575,-0.2863176465034485],[-0.15744300186634064,-0.06739843636751175,-0.10633870214223862,
-0.007135889958590269,0.2578175663948059,0.4118066132068634,0.12229525297880173,0.10062684118747711,0.18508335947990417,
0.011314500123262405,-0.024794671684503555,0.3656002879142761,-0.08216837048530579,-0.296125590801239,0.07084523886442184,
0.1682908833026886,0.16519145667552948,0.049483854323625565,-0.11390848457813263,0.04884801059961319,0.0007507510017603636,
-0.08379087597131729,0.11912286281585693,0.23806853592395782],[-0.1461503505706787,-0.06556429713964462,-0.007535574026405811,
-0.10802199691534042,-0.07492369413375854,-0.24882228672504425,0.09920545667409897,-0.14450949430465698,-0.24392135441303253,
0.33797988295555115,0.03298313543200493,0.20901653170585632,0.09101837128400803,0.03900403529405594,-0.13214199244976044,
-0.04468255117535591,-0.09362874925136566,0.11259027570486069,0.13587221503257751,0.05575668439269066,0.20773063600063324,
0.3383355438709259,0.29697805643081665,0.016511620953679085],[0.25587794184684753,-0.19512534141540527,0.27996334433555603,
0.030636828392744064,-0.09339720755815506,0.08508258312940598,0.0699484646320343,0.11426275968551636,0.06418314576148987,
0.033389776945114136,-0.07856447249650955,-0.05921817943453789,-0.16890162229537964,0.3224843144416809,-0.10235418379306793,
-0.15830419957637787,-0.1810479313135147,0.1804203987121582,0.26557379961013794,-0.2825295925140381,0.05400242656469345,
-0.21985897421836853,0.27803662419319153,0.062122710049152374],[0.3092101514339447,-0.11440907418727875,-0.15895001590251923,
0.22857046127319336,0.11974845081567764,0.052640657871961594,-0.19114314019680023,0.22973063588142395,0.051518604159355164,
-0.006203351076692343,0.019732391461730003,0.15961149334907532,0.05421862751245499,-0.20568136870861053,-0.12743782997131348,
-0.11282382905483246,0.12649039924144745,-0.1295660436153412,-0.055980950593948364,0.3774798810482025,0.04052433371543884,
0.11083678156137466,0.15034528076648712,-0.11014251410961151],[0.08997512608766556,0.1998094618320465,-0.3424436151981354,
-0.061904892325401306,-0.1497689038515091,0.012085662223398685,0.06388606131076813,0.10232498496770859,0.14197129011154175,
-0.05032700300216675,-0.11813117563724518,0.04518873989582062,-0.5098944306373596,0.5674020648002625,0.16615305840969086,
0.05841090530157089,-0.05454729497432709,0.16884812712669373,0.04683727025985718,0.013695532456040382,-0.006763617508113384,
-0.13317137956619263,0.05096243694424629,0.1497678905725479],[-0.17988187074661255,-0.08426123112440109,-0.26970306038856506,
2.1529187506530434e-05,0.1664571464061737,-0.07827622443437576,0.1458931714296341,-0.1280239373445511,0.06262882053852081,
0.14257843792438507,-0.09608359634876251,-0.26247090101242065,-0.20034083724021912,-0.15741804242134094,-0.09701453149318695,
-0.1980217695236206,0.09531570971012115,-0.16468025743961334,0.3003813922405243,0.2169642597436905,0.055144473910331726,
0.23895670473575592,0.14360541105270386,0.21962371468544006]],"b":[0.07485441863536835,-0.030527031049132347,
0.023485194891691208,0.06511949747800827,0.008673446252942085,0.010840040631592274,-0.0986844003200531,0.01937178522348404,
0.0014311157865449786,-0.0790010392665863,-0.007119439542293549,0.03522416949272156,-0.04177689552307129,0.05001087859272957,
-0.003154628910124302,0.03193652629852295,-0.07082065939903259,0.03193939849734306,-0.06140551343560219,0.05575472488999367,
0.002103526843711734,0.011231695301830769,0.02349969930946827,-0.007819880731403828,0.028430363163352013,-0.07014760375022888,
-0.06920821964740753,-0.006100935395807028,-0.0774606242775917,-0.002216742606833577,-0.01921757683157921,
-0.007555137854069471,-0.019979992881417274,0.04080066457390785,-0.0721174031496048,-0.013467453420162201,
0.016196371987462044,-0.11066966503858566,-0.06144306808710098,-0.03135465085506439,-0.06190301105380058,-0.008907537907361984,
0.025913378223776817,0.005140181165188551,0.005464640446007252,-0.007367833983153105,0.014143700711429119,
0.04217427223920822,0.0285432580858469,-0.06531847268342972,0.0006363111897371709,0.05538923665881157,-0.03529553487896919,
0.06439357995986938,0.0024515970144420862,-0.0014178254641592503,0.062049660831689835,-0.03199112042784691,
-0.04178309068083763,-0.011181406676769257,0.07138815522193909,-0.05564813315868378,0.04959770292043686,0.01681552082300186]},
{"W":[[0.10623105615377426,0.2557433247566223,-0.005076172761619091,0.1333083063364029,0.16517139971256256,
0.08050260692834854,-0.021971607580780983,0.4617338478565216,-0.1578519195318222,-0.17242331802845,-0.2857235372066498,
0.10666145384311676,0.20039381086826324,0.11744841933250427,-0.027230730280280113,-0.1300530731678009,0.11109507083892822,
-0.2111385017633438,-0.03778925538063049,0.17850154638290405,0.1227078065276146,-0.21150654554367065,-0.07548483461141586,
0.10970965027809143,0.0606020949780941,0.22287972271442413,0.2122049778699875,-0.049839552491903305,0.04514247551560402,
-0.24065886437892914,0.07412873208522797,0.09194952249526978,-0.10525300353765488,0.08108634501695633,0.3034560978412628,
0.02887195162475109,-0.007118998561054468,-0.2444106489419937,-0.09893401712179184,-0.2791265547275543,-0.0038426772225648165,
-0.0773153081536293,0.1706111878156662,-0.21532461047172546,0.08557102829217911,-0.16123349964618683,-0.11311709135770798,
0.18069100379943848,-0.08182260394096375,0.3453000485897064,0.055766861885786057,-0.394246906042099,-0.055463388562202454,
-0.08507507294416428,0.18654008209705353,0.04975275322794914,-0.021856488659977913,0.044271256774663925,-0.24976815283298492,
0.3399989604949951,-0.27988460659980774,0.015429036691784859,-0.08755568414926529,-0.37291815876960754],[-0.3456788659095764,
0.1473764330148697,-0.0016376455314457417,-0.06602513790130615,-0.2827340364456177,0.27234384417533875,0.2308211624622345,
-0.09540227055549622,-0.17917411029338837,-0.04242469370365143,0.5696122050285339,0.043866779655218124,0.13590195775032043,
0.040011897683143616,-0.01650853268802166,-0.13189849257469177,0.15265114605426788,-0.07231796532869339,0.3171095848083496,
0.16268043220043182,0.10098428279161453,-0.062155526131391525,-0.12400397658348083,-0.2069520205259323,-0.05006364732980728,
-0.0799693614244461,-0.10660185664892197,0.09402307868003845,-0.1571396291255951,0.09501177072525024,0.18406589329242706,
-0.1060737743973732,-0.23481152951717377,0.2572384178638458,0.05478131026029587,0.17278459668159485,-0.1491095870733261,
0.09566345810890198,0.15190425515174866,-0.015040328726172447,-0.0858585387468338,0.13896989822387695,0.1433418244123459,
-0.14135609567165375,0.044775862246751785,0.16439923644065857,-0.39444097876548767,-0.08923323452472687,-0.19575177133083344,
0.0672571212053299,0.039079874753952026,0.1447494626045227,-0.210148423910141,0.21191191673278809,0.06267345696687698,
-0.11829907447099686,-0.26796916127204895,-0.0774533674120903,0.08462342619895935,-0.00902606826275587,-0.16283385455608368,
0.31151747703552246,-0.23596450686454773,-0.251380056142807],[-0.03155937045812607,0.1348857581615448,0.09441962093114853,
-0.1902010589838028,-0.002126065781340003,0.23994293808937073,0.4711039066314697,-0.001512440387159586,-0.14451327919960022,
-0.047938596457242966,-0.09949249774217606,-0.12771272659301758,-0.13688179850578308,0.0006318823434412479,
-0.08845636993646622,0.05616142973303795,-0.26822006702423096,0.038446806371212006,-0.10286595672369003,0.02274380438029766,
0.1760614812374115,0.2734518051147461,0.00290683819912374,0.021019550040364265,-0.09804949164390564,0.04088571295142174,
-0.07204311341047287,0.15320736169815063,0.37096983194351196,-0.33275896310806274,0.1307917833328247,0.43784064054489136,
-0.16733220219612122,0.23326431214809418,-0.0013265437446534634,-0.06686585396528244,0.19650250673294067,0.34235939383506775,
0.1897081732749939,-0.05576460063457489,0.03224234655499458,0.0335376001894474,-0.0443127378821373,0.08029068261384964,
0.007009025663137436,-0.0487297885119915,-0.009957236237823963,-0.08051776885986328,0.3320314586162567,-0.16501131653785706,
-0.23520758748054504,-0.4389314651489258,-0.06992587447166443,0.15932627022266388,-0.44381090998649597,-0.16843751072883606,
0.03038730099797249,0.23262421786785126,0.17601393163204193,0.09141559898853302,-0.0646628588438034,0.1350356638431549,
0.006104936823248863,0.1264628767967224],[0.04478169232606888,0.12431302666664124,0.31246432662010193,0.13002033531665802,
0.1554933786392212,-0.11955749988555908,-0.18154576420783997,-0.06520602852106094,0.14502699673175812,0.4047638773918152,
0.07249673455953598,-0.09462755173444748,0.40395212173461914,-0.08803601562976837,-0.0294715017080307,-0.1935669332742691,
-0.07541054487228394,0.1491277515888214,-0.12034561485052109,0.16476435959339142,-0.041099898517131805,0.12269806861877441,
-0.005714495666325092,-0.011479998007416725,-0.271136999130249,-0.212714284658432,0.06766507774591446,-0.1717226803302765,
0.27003076672554016,-0.10417246073484421,-0.017646709457039833,-0.12105028331279755,-0.07400455325841904,0.12978985905647278,
0.21921882033348083,0.16626669466495514,-0.057881660759449005,0.2355531007051468,-0.00704888766631484,0.01923467218875885,
-0.11357837915420532,-0.10548850148916245,0.05496412143111229,-0.3835795223712921,-0.292157918214798,0.13539159297943115,
-0.1791553795337677,0.12981665134429932,0.07984073460102081,-0.10858499258756638,0.06653599441051483,-0.2573384642601013,
-0.186700239777565,-0.2760920226573944,0.06659093499183655,0.12254226207733154,0.17692527174949646,-0.18357183039188385,
0.17825748026371002,-0.32723093032836914,-0.17865169048309326,0.124829962849617,0.14731326699256897,0.24645306169986725],
[0.035494670271873474,-0.1587946116924286,0.14593686163425446,-0.04723263904452324,-0.060187309980392456,-0.0674508661031723,
0.14268100261688232,0.24951839447021484,0.2214304804801941,0.06289275735616684,0.0737476572394371,0.1541656106710434,
-0.2756265699863434,-0.23761147260665894,0.11497394740581512,-0.07575705647468567,-0.2604507505893707,0.17035813629627228,
-0.06909900158643723,0.02209051512181759,0.2625618577003479,-0.04597561061382294,-0.19089902937412262,-0.16865243017673492,
0.0045339204370975494,-0.1992664933204651,0.12195388972759247,0.2791796922683716,-0.20717617869377136,-0.11624190956354141,
0.0791185274720192,-0.23787617683410645,-0.15558508038520813,0.0171552412211895,0.4270254373550415,-0.05522609129548073,
0.05905693769454956,-0.09407281130552292,-0.1397324800491333,-0.09729890525341034,0.20130087435245514,-0.05408038571476936,
-0.2181272804737091,-0.19296516478061676,0.10522700101137161,0.22181227803230286,-0.0268197450786829,-0.0460779070854187,
0.2465861588716507,0.3069048523902893,-0.22815284132957458,0.08751480281352997,0.17704898118972778,0.16754452884197235,
0.0489722304046154,0.3694240152835846,-0.3217024803161621,0.07466547936201096,0.16332891583442688,-0.14375169575214386,
-0.0774911567568779,-0.24892961978912354,-0.1475921869277954,0.25080010294914246],[0.03359797224402428,0.15417170524597168,
-0.28050723671913147,0.10030524432659149,0.11295858025550842,-0.2149534821510315,-0.19336344301700592,-0.07088100165128708,
-0.45501136779785156,0.10308264940977097,-0.006705267354846001,0.02134876884520054,-0.03914593160152435,0.1208186075091362,
-0.04505394399166107,0.1383894681930542,0.058919236063957214,0.13820776343345642,0.4179835617542267,-0.17774535715579987,
-0.2357005625963211,-0.04151580482721329,-0.0630437433719635,-0.030932791531085968,-0.22079002857208252,-0.007398401852697134,
0.02361411601305008,-0.0882006585597992,-0.15618394315242767,0.13863331079483032,-0.21893703937530518,0.028395533561706543,
-0.1105332002043724,0.2054480016231537,0.34176281094551086,0.2510524094104767,-0.058438319712877274,0.07602853327989578,
-0.01718568243086338,-0.06699232757091522,0.4110316038131714,-0.03229350224137306,-0.13790377974510193,-0.09743040800094604,
0.0011241440661251545,0.282027930021286,-0.0020254303235560656,0.05927838757634163,0.23479107022285461,-0.008170041255652905,
-0.058609165251255035,-0.007298410404473543,-0.10470319539308548,-0.24848173558712006,-0.4488557279109955,
-0.08543465286493301,-0.07413292676210403,0.09521814435720444,0.009113677777349949,0.3315695524215698,0.23999357223510742,
-0.17958173155784607,-0.034267209470272064,0.11854688823223114],[-0.3206486999988556,-0.1944030374288559,0.26051414012908936,
0.0013485728995874524,-0.21851345896720886,-0.0687129870057106,-0.15350987017154694,0.05636843666434288,-0.34238356351852417,
0.39097654819488525,0.027067892253398895,-0.024489089846611023,0.05459526553750038,0.09952449798583984,0.016330011188983917,
0.2522585690021515,0.12935714423656464,-0.18283149600028992,-0.08678039908409119,0.4317370355129242,-0.12251961976289749,
-0.04082547500729561,0.09793094545602798,-0.19175975024700165,-0.09487538039684296,-0.00506737781688571,-0.06326049566268921,
0.23858202993869781,0.24903474748134613,0.08570591360330582,-0.20930224657058716,-0.21669992804527283,-0.06495238840579987,
-0.3643302619457245,-0.0520300567150116,0.1960391402244568,0.07124315947294235,-0.03646768629550934,0.388433039188385,
-0.35780468583106995,0.05841342732310295,0.04784184694290161,-0.08324278146028519,0.0946260467171669,-0.07510462403297424,
-0.036932915449142456,0.10948029905557632,0.027619214728474617,0.15922404825687408,-0.01523053739219904,-0.1656533181667328,
-0.1152123436331749,0.37828192114830017,0.04034974426031113,0.005211142357438803,-0.08473784476518631,0.042033739387989044,
-0.08201811462640762,-0.1429385244846344,-0.03587784618139267,-0.12173991650342941,-0.20282649993896484,-0.2321208268404007,
-0.11324603855609894],[0.16685335338115692,-0.08678989112377167,-0.1481020152568817,0.11906532943248749,0.0345785953104496,
-0.04113589972257614,-0.1218826174736023,-0.24451236426830292,-0.08912621438503265,-0.016886500641703606,0.10313255339860916,
-0.04762871935963631,-0.04165324196219444,0.1486966609954834,0.07641079276800156,0.09016484022140503,0.16133497655391693,
0.19130419194698334,-0.3035873770713806,0.1515100747346878,-0.07846689969301224,0.0294201597571373,-0.2157527357339859,
-0.11320381611585617,-0.02451387792825699,0.18317581713199615,0.23920580744743347,0.1653960943222046,-0.23585762083530426,
-0.14374005794525146,0.21812522411346436,-0.11079587787389755,-0.21649518609046936,0.10350515693426132,-0.23257873952388763,
-0.32419219613075256,-0.18005971610546112,-0.10450557619333267,-0.2274068295955658,-0.09668081253767014,0.06687043607234955,
-0.10094768553972244,-0.13289646804332733,0.1168980821967125,-0.10736251622438431,-0.13174113631248474,0.1716194599866867,
-0.22212626039981842,0.04509491100907326,-0.11920396983623505,-0.0814465805888176,-0.030749531462788582,-0.1553613841533661,
-0.45742103457450867,-0.11889499425888062,-0.08051541447639465,-0.32345426082611084,-0.07066146284341812,-0.3628232777118683,
-0.33078065514564514,-0.21948616206645966,0.08264987170696259,-0.24366115033626556,0.08105938881635666],[0.19154143333435059,
-0.1167629212141037,0.3061026930809021,-0.14023108780384064,-0.08424431830644608,-0.2233579158782959,-0.25052857398986816,
-0.34296610951423645,0.003162445966154337,-0.061126936227083206,0.19534437358379364,-0.03213304281234741,-0.1590062826871872,
-0.20303606986999512,-0.08526258915662766,-0.19393272697925568,-0.15174174308776855,-0.2611982822418213,0.08598141372203827,
-0.12488251179456711,-0.06956112384796143,0.014279951341450214,-0.1435120403766632,0.2183532416820526,0.036004967987537384,
-0.10845489054918289,0.18477801978588104,0.06313873082399368,0.13459967076778412,0.039220500737428665,0.1103685051202774,
-0.14001569151878357,-0.19020700454711914,0.2289782613515854,-0.12258543074131012,0.29724544286727905,0.27204999327659607,
-0.21235723793506622,-0.2762731611728668,-0.10441423952579498,0.10637593269348145,0.09426463395357132,0.24814322590827942,
0.027099445462226868,-0.1221403256058693,-0.2545199394226074,-0.30934077501296997,0.32401251792907715,0.17796535789966583,
-0.23081034421920776,-0.03240283206105232,-0.07334882020950317,0.026780368760228157,0.18915732204914093,0.00332822953350842,
-0.07330832630395889,-0.19318599998950958,0.189349964261055,-0.3160642087459564,-0.06715372204780579,0.24394945800304413,
-0.0718192383646965,0.016501298174262047,-0.043803416192531586],[-0.1785494089126587,-0.2240031361579895,0.11269228160381317,
0.09843967854976654,-0.14577600359916687,-0.026112448424100876,-0.23989716172218323,-0.04601004719734192,-0.22831283509731293,
-0.06981360912322998,-0.08855492621660233,0.3051881194114685,0.03707012161612511,0.4115588068962097,0.06665559858083725,
-0.1304076761007309,-0.2661301791667938,-0.011845463886857033,-0.05712178722023964,-0.09114859998226166,0.02787638083100319,
0.3167816996574402,-0.0027580352034419775,0.032082851976156235,0.11022568494081497,-0.29591065645217896,-0.02028091996908188,
-0.10210435837507248,-0.029715275391936302,-0.2548331320285797,-0.1583666354417801,0.1998179405927658,0.12994155287742615,
0.08313994854688644,-0.03328721597790718,-0.16449889540672302,0.003941893577575684,-0.1133250966668129,0.0863589271903038,
0.1485571265220642,0.22269129753112793,-0.2253909707069397,-0.2561268210411072,-0.42372065782546997,0.18291838467121124,
-0.5297368764877319,0.006698010489344597,0.14060737192630768,0.210459902882576,0.022411543875932693,0.0023522437550127506,
0.27749335765838623,-0.2257513850927353,0.1498839408159256,0.012151026166975498,0.022278044372797012,0.0015133273554965854,
-0.28790122270584106,-0.019749898463487625,-0.0027921656146645546,0.05217350274324417,0.25992029905319214,
-0.015954427421092987,-0.10363981127738953],[-0.2390241175889969,-0.13714376091957092,-0.029521692544221878,
0.12092506885528564,0.24356989562511444,0.1741040199995041,0.31311270594596863,-0.12339647114276886,-0.021557610481977463,
0.0909438207745552,0.3701172173023224,0.11387880891561508,0.1809983104467392,-0.0074181766249239445,-0.2113744467496872,
-0.05328741297125816,-0.07086843252182007,0.3014063835144043,-0.13929483294487,0.05270314961671829,0.10797639191150665,
-0.3981970250606537,-0.28192138671875,0.102436862885952,-0.10274238139390945,0.11898424476385117,0.11734705418348312,
0.01508115790784359,0.0670972466468811,0.14021088182926178,-0.15601567924022675,0.1351010948419571,0.18432918190956116,
-0.044329963624477386,-0.03582176938652992,-0.1562008559703827,-0.10127503424882889,-0.14613306522369385,0.021555572748184204,
-0.13647766411304474,-0.31337910890579224,-0.11129674315452576,-0.031313568353652954,-0.24765881896018982,
-0.23757731914520264,-0.19152118265628815,0.1596660166978836,0.1312374472618103,0.15474478900432587,0.007116538006812334,
-0.18341580033302307,0.17055220901966095,-0.0916910395026207,0.022741779685020447,0.028207603842020035,-0.045375194400548935,
-0.1947803795337677,0.12826286256313324,-0.11710386723279953,0.11693866550922394,0.35127273201942444,-0.19916483759880066,
0.30373191833496094,-0.1237039864063263],[-0.19459553062915802,-0.013933347538113594,-0.023717254400253296,
-0.08887450397014618,-0.0017252166289836168,-0.3388161361217499,0.06791572272777557,0.075612872838974,-0.1741219013929367,
0.3132387399673462,0.0842718780040741,-0.11630579084157944,-0.12507572770118713,-0.06507325172424316,-0.30599576234817505,
-0.036777593195438385,0.18665315210819244,-0.0020242310129106045,-0.0944334864616394,0.10668075084686279,0.05285170301795006,
-0.04778561368584633,-0.1637517213821411,-0.0057746246457099915,-0.12136730551719666,0.05197969079017639,0.24395990371704102,
-0.07449046522378922,-0.02990170381963253,-0.1096566841006279,0.26022469997406006,0.180603489279747,0.13044986128807068,
0.08687450736761093,-0.15649107098579407,0.3477095365524292,0.1540064811706543,0.12468665093183517,-0.031532201915979385,
0.16568836569786072,-0.04418422281742096,0.10416202992200851,0.14213046431541443,-0.3147079646587372,0.40347084403038025,
-0.03762860968708992,0.3299512267112732,-0.26212725043296814,-0.17038682103157043,-0.3636488616466522,0.1611613631248474,
0.08610349148511887,0.12050744891166687,-0.1358397752046585,0.24292942881584167,0.29928576946258545,-0.08378259092569351,
0.0034137412440031767,0.15244585275650024,0.339682936668396,-0.17175403237342834,-0.19086875021457672,-0.16648492217063904,
0.09195298701524734],[0.015271169133484364,-0.35068097710609436,0.13291044533252716,-0.17192067205905914,-0.14914929866790771,
0.4429612457752228,-0.2147471010684967,-0.10796372592449188,-0.14903655648231506,0.06564708799123764,0.12575919926166534,
-0.033614374697208405,0.0013331788359209895,0.159089595079422,-0.1715543568134308,0.0032676171977072954,-0.06161806732416153,
0.44810014963150024,-0.1529584527015686,0.12264224141836166,0.107545867562294,0.25004643201828003,-0.09933385252952576,
-0.12460841238498688,-0.11106889694929123,0.048503875732421875,0.016486329957842827,-0.21814750134944916,0.06309520453214645,
0.07999034225940704,0.03956671059131622,0.005808523390442133,-0.10816770792007446,-0.01756044290959835,0.24173042178153992,
-0.13591237366199493,0.2174612283706665,-0.20969119668006897,-0.08622530847787857,0.08899303525686264,0.11081044375896454,
0.0071526216343045235,0.13440531492233276,0.16941791772842407,0.23660190403461456,0.35149240493774414,0.24581195414066315,
0.20731893181800842,-0.3074554204940796,0.10696014016866684,0.1552465707063675,-0.059674352407455444,-0.08462701737880707,
0.11011762917041779,0.01883556880056858,0.16018344461917877,0.29555952548980713,0.16539517045021057,-0.3797875940799713,
0.08978472650051117,0.09572549909353256,0.13637368381023407,-0.039480697363615036,0.04782998189330101],[0.1928640753030777,
-0.03684864565730095,-0.3257654011249542,-0.059817079454660416,-0.3427070081233978,-0.20690393447875977,-0.06274253875017166,
0.12343225628137589,0.07602664083242416,-0.1085207536816597,0.07577306777238846,0.3151145279407501,-0.09909607470035553,
0.0019883261993527412,-0.18463309109210968,-0.007614692207425833,-0.09658906608819962,0.23293961584568024,
0.19663527607917786,0.030341386795043945,0.019293567165732384,-0.20167028903961182,-0.12933048605918884,0.027061045169830322,
0.02311580628156662,0.0994579941034317,0.12842921912670135,-0.2599014341831207,0.2025960087776184,0.0678902342915535,
0.3367159366607666,-0.1144690215587616,0.1263067126274109,-0.1426074355840683,-0.24908435344696045,-0.04279233515262604,
-0.16343393921852112,-0.08868591487407684,0.40021663904190063,-0.06581667810678482,0.17644330859184265,-0.2694301903247833,
0.09779030829668045,-0.23349055647850037,0.045646995306015015,0.058049123734235764,-0.21003767848014832,-0.13022996485233307,
0.1496051400899887,-0.05706929787993431,0.008929980918765068,-0.2692627012729645,0.18082429468631744,-0.01594533771276474,
-0.17215439677238464,0.16333676874637604,0.3136627674102783,0.11611730605363846,0.16336563229560852,-0.23941464722156525,
0.1795801818370819,0.1824740618467331,-0.17197935283184052,-0.0573001354932785],[-0.12045413255691528,-0.02856709063053131,
0.18528147041797638,0.23258894681930542,-0.2505742907524109,-0.09611628949642181,0.10505764186382294,0.005013986025005579,
0.1196976974606514,-0.19000928103923798,-0.19206151366233826,-0.0529639758169651,0.08762167394161224,-0.09545806050300598,
-0.14163097739219666,0.035069338977336884,0.2051437348127365,0.18837372958660126,0.03387550637125969,-0.04984771087765694,
-0.41548803448677063,-0.1144210621714592,0.02649041637778282,-0.045975930988788605,-0.23759759962558746,-0.2422507107257843,
0.13787841796875,-0.048382967710494995,0.12910237908363342,-0.09271983057260513,-0.19975411891937256,0.08918256312608719,
0.2930140495300293,0.0833992063999176,-0.07752059400081635,-0.05505109205842018,0.13779252767562866,0.09209082275629044,
0.12354552745819092,0.13757194578647614,0.06982465833425522,0.047969117760658264,0.20465272665023804,0.27416059374809265,
-0.011020323261618614,-0.04675012826919556,-0.14369472861289978,-0.1669023185968399,0.19504910707473755,0.4127367436885834,
0.06573143601417542,-0.2050645351409912,-0.1880825161933899,0.05511123314499855,0.30286651849746704,-0.055105339735746384,
-0.2581355571746826,0.04782295227050781,-0.08819681406021118,0.20002108812332153,0.16220782697200775,0.23214249312877655,
-0.2578096091747284,0.47504690289497375],[-0.017750900238752365,0.3855936825275421,-0.19929030537605286,0.1952524185180664,
-0.18738484382629395,0.15548762679100037,-0.3246365487575531,0.27309679985046387,0.10910526663064957,-0.13813163340091705,
0.07239788770675659,0.04670194536447525,-0.08380278199911118,-0.24178551137447357,-0.3761341869831085,0.21583965420722961,
-0.23080354928970337,-0.05970925837755203,-0.08927606046199799,0.08773735910654068,-0.10295765101909637,0.4339914619922638,
-0.037509363144636154,0.09355877339839935,0.18982766568660736,-0.041785113513469696,0.05170394107699394,0.05253620445728302,
-0.06446362286806107,0.06372464448213577,-0.1624334305524826,-0.20176814496517181,-0.3093906044960022,0.08668728172779083,
-0.2613992989063263,-0.07564448565244675,-0.1663207709789276,0.010893629863858223,0.10313644260168076,0.15259021520614624,
-0.22320377826690674,0.04667896404862404,-0.10835950076580048,-0.10551551729440689,-0.1517459750175476,0.0857534408569336,
0.20312997698783875,-0.010124396532773972,0.2080841064453125,-0.05612854287028313,-0.31720083951950073,0.013625545427203178,
-0.32510218024253845,0.08176198601722717,0.27493980526924133,0.16157972812652588,0.10179534554481506,0.015935754403471947,
-0.32146796584129333,0.26026180386543274,0.10674643516540527,-0.13082179427146912,0.04006495326757431,-0.046041134744882584],
[0.12348759174346924,-0.23605412244796753,-0.03524186462163925,-0.005112580023705959,-0.05872521921992302,
-0.07100148499011993,-0.010041720233857632,0.02405880019068718,0.15699730813503265,-0.24988238513469696,0.04096004739403725,
-0.14686444401741028,0.41465187072753906,0.22163274884223938,-0.21796733140945435,-0.33365076780319214,-0.31173136830329895,
-0.16855370998382568,-0.1461225301027298,0.1768835037946701,0.14710593223571777,0.12458952516317368,-0.0033630547113716602,
0.2742916941642761,0.004511942621320486,-0.12149251997470856,-0.06339235603809357,-0.20382900536060333,-0.24294167757034302,
0.23460185527801514,-0.23215237259864807,-0.0015146237565204501,0.08066507428884506,0.21870897710323334,-0.14120881259441376,
0.29288241267204285,0.03387146443128586,-0.14926303923130035,0.08023373037576675,-0.33330288529396057,-0.16654367744922638,
0.11309747397899628,-0.014577163383364677,0.08417318016290665,0.0807466134428978,0.26229551434516907,0.3022083640098572,
-0.15096469223499298,0.08668839931488037,0.04830089956521988,-0.0509302094578743,-0.08008024096488953,0.20643483102321625,
-0.09331783652305603,-0.15461157262325287,-0.16744616627693176,-0.27105170488357544,0.030849887058138847,0.2899237871170044,
-0.034328922629356384,-0.14656278491020203,0.09820789843797684,-0.24319954216480255,0.02211832068860531],[-0.07967311143875122,
0.1637764275074005,0.004405868239700794,0.005606863647699356,0.12557969987392426,-0.24469977617263794,0.04491376131772995,
-0.2968599796295166,0.06945595145225525,0.27231651544570923,-0.09959037601947784,0.023254502564668655,0.044621773064136505,
-0.08799076080322266,0.18502287566661835,0.18481062352657318,-0.3333682715892792,-0.02140047401189804,0.03681066632270813,
-0.08708100765943527,-0.014332232065498829,0.14694318175315857,-0.08859714865684509,-0.21516026556491852,0.11320476233959198,
0.2533288300037384,-0.026251040399074554,0.1233457401394844,-0.4180789589881897,-0.2330838441848755,-0.2577085793018341,
0.09920429438352585,0.25247037410736084,0.1318623572587967,-0.2002248615026474,0.04074428603053093,-0.06859875470399857,
0.0511648990213871,0.2568592131137848,-0.05730699002742767,-0.16595415771007538,-0.0039707571268081665,0.13975919783115387,
-0.08266618847846985,0.0858151912689209,0.2606477737426758,-0.060571420937776566,0.17901760339736938,0.07019997388124466,
0.17944322526454926,0.2155226767063141,-0.008062186650931835,0.19336923956871033,-0.03128312528133392,0.06721828132867813,
0.15615561604499817,0.0437471978366375,0.5103179812431335,-0.27165859937667847,-0.044244542717933655,-0.09100278466939926,
0.33615612983703613,-0.014040770940482616,-0.18676047027111053],[-0.11939176172018051,0.10211170464754105,
0.012029164470732212,-0.146181121468544,-0.3160952627658844,-0.21160809695720673,-0.30428335070610046,0.02405284158885479,
0.12057753652334213,0.13870610296726227,0.3501141667366028,0.12397104501724243,-0.2113504856824875,0.06897226721048355,
-0.06026579439640045,-0.3166525959968567,0.2958754301071167,-0.18245558440685272,-0.13599726557731628,-0.0768980085849762,
0.4104876220226288,-0.09854386001825333,0.4284864664077759,-0.2033866047859192,0.22964394092559814,0.007791820447891951,
-0.016678549349308014,-0.05624980479478836,-0.10350663214921951,0.09699828177690506,-0.14072668552398682,0.2472887635231018,
0.0287578497081995,0.02639606222510338,0.04960579797625542,-0.10183549672365189,-0.08627896010875702,0.2827475070953369,
-0.10866250842809677,-0.014888014644384384,-0.12661291658878326,-0.4323161244392395,0.023017199710011482,0.11328260600566864,
-0.25566214323043823,-0.04434255138039589,0.16634151339530945,0.11248765885829926,0.15071320533752441,0.21350079774856567,
0.21677152812480927,-0.15867073833942413,-0.18452143669128418,0.009139599278569221,-0.19968920946121216,0.04091871902346611,
-0.01530540082603693,0.14583367109298706,-0.10188359767198563,0.09703811258077621,0.09970323741436005,-0.16757039725780487,
-0.05836140364408493,0.15124568343162537],[0.04566366970539093,0.17797304689884186,0.12472057342529297,0.25427037477493286,
-0.08645124733448029,-0.046632327139377594,-0.1381518840789795,-0.22546979784965515,0.010707193985581398,0.30842337012290955,
-0.1385987550020218,0.10960367321968079,0.06958973407745361,0.07838468998670578,-0.21407043933868408,0.06340166181325912,
-0.17698851227760315,0.2133455127477646,0.03961990773677826,-0.241251140832901,0.5023323893547058,-0.2598865032196045,
0.040813546627759933,0.06885584443807602,-0.04818156734108925,0.26056018471717834,0.09630994498729706,-0.05871171876788139,
-0.146459698677063,-0.0026459344662725925,0.1450534462928772,-0.03176285699009895,-0.20063017308712006,-0.21203845739364624,
0.13114194571971893,0.30924102663993835,0.3991745114326477,-0.19588753581047058,0.31220728158950806,0.10280933976173401,
-0.2146597057580948,0.0462777204811573,-0.43213918805122375,0.4045105576515198,0.00816455576568842,-0.05746667459607124,
-0.07511303573846817,-0.198512464761734,-0.04627325013279915,0.013097734190523624,-0.030209112912416458,-0.11504925787448883,
-0.16759061813354492,-0.007911541499197483,0.16107264161109924,0.049516163766384125,-0.23502498865127563,-0.13074316084384918,
0.1263667792081833,-0.06693845987319946,0.09622456133365631,0.15672151744365692,0.0664837434887886,-0.11813998967409134],
[0.14712870121002197,-0.14046026766300201,-0.1347704529762268,0.2705042362213135,0.07053636759519577,-0.2483334243297577,
0.22807012498378754,0.11462151259183884,-0.20985949039459229,0.16425935924053192,0.13020028173923492,0.005580094177275896,
-0.021798517554998398,-0.15725362300872803,0.014026626944541931,-0.3087410032749176,-0.15018796920776367,-0.16359436511993408,
0.11847954988479614,0.1783766746520996,-0.33636191487312317,0.017387043684720993,-0.069765605032444,-0.021765366196632385,
-0.31797146797180176,0.18286748230457306,-0.3075834810733795,-0.2093953639268875,0.0009036357514560223,-0.024029608815908432,
0.16857770085334778,0.008847804740071297,-0.2500152587890625,0.019035913050174713,-0.13638950884342194,0.04767733812332153,
0.03263426572084427,0.08400999009609222,-0.08048434555530548,-0.0683528259396553,-0.14646197855472565,-0.41018402576446533,
-0.050209611654281616,0.41850823163986206,0.147527813911438,-0.05765886977314949,0.2462156116962433,0.28064703941345215,
-0.09859003126621246,0.22784249484539032,-0.20155176520347595,0.1809237003326416,-0.13637089729309082,0.08582539111375809,
0.1593007892370224,0.19052450358867645,0.03966272249817848,-0.012693527154624462,0.17580626904964447,-0.10642129927873611,
0.12220251560211182,0.0694296658039093,-0.024733560159802437,-0.08716463297605515],[-0.05675376206636429,-0.09297511726617813,
0.04632408544421196,-0.25112900137901306,0.1693592220544815,-0.04319323971867561,0.141780823469162,-0.2868044972419739,
-0.15662702918052673,-0.06159423291683197,-0.24716933071613312,0.25832146406173706,0.19708101451396942,-0.18678507208824158,
0.10347770899534225,0.08862513303756714,0.152545765042305,0.01957552321255207,-0.19813011586666107,0.1251092106103897,
-0.18334297835826874,0.3003811240196228,-0.15684030950069427,-0.13684095442295074,0.3732425570487976,0.10769232362508774,
0.10531294345855713,-0.05998167395591736,0.021687032654881477,0.170335590839386,0.12330743670463562,-0.2618839740753174,
-0.13143178820610046,-0.027723999693989754,-0.2119021862745285,0.02083778940141201,0.36638548970222473,-0.010930993594229221,
-0.000674653856549412,0.11392573267221451,-0.21774408221244812,-0.30463194847106934,0.09481818228960037,-0.11682424694299698,
-0.04599824175238609,0.0864652618765831,-0.059584829956293106,-0.12193141877651215,0.1626238077878952,0.29914653301239014,
0.2356974184513092,-0.09964678436517715,-0.3171156644821167,0.015967316925525665,-0.19349148869514465,0.0182203259319067,
-0.04378633201122284,-0.17162936925888062,0.29418882727622986,0.1722242385149002,0.037922315299510956,-0.2812749743461609,
-0.05867824703454971,-0.13598297536373138],[0.14141187071800232,0.18665552139282227,-0.0656362995505333,0.024454738944768906,
0.15448999404907227,0.06232783943414688,-0.06717590987682343,-0.015865126624703407,-0.41462287306785583,-0.11236375570297241,
0.013116973452270031,0.15510722994804382,0.0005533308140002191,-0.012547028250992298,0.035455647855997086,
0.0055069513618946075,0.33938947319984436,-0.06352225691080093,-0.5492863059043884,-0.23496854305267334,-0.08316642791032791,
-0.029320502653717995,-0.03801972046494484,0.35642045736312866,0.02962038852274418,-0.14640362560749054,-0.14020965993404388,
0.16299845278263092,-0.19534647464752197,0.18656224012374878,0.013485792092978954,-0.01999981328845024,0.1065816581249237,
-0.06920943409204483,0.3866795003414154,-0.008998437784612179,0.09903670102357864,0.24638789892196655,0.08615230023860931,
-0.18048745393753052,-0.1943017989397049,0.0064171995036304,0.09235670417547226,-0.04452464357018471,0.205581933259964,
0.10160275548696518,0.0020051116589456797,-0.0874701514840126,0.22991973161697388,-0.20871751010417938,0.01731327921152115,
0.08043213188648224,-0.032664377242326736,0.2321828156709671,0.2406662106513977,0.10357055813074112,0.1376311480998993,
0.17877790331840515,-0.029338043183088303,-0.3652542531490326,0.26019713282585144,0.18560615181922913,-0.25884655117988586,
-0.11570373177528381],[0.05503842607140541,-0.1493878960609436,0.09193509072065353,-0.07116410881280899,-0.0045637511648237705,
0.0005078592803329229,-0.11122328788042068,0.25880932807922363,-0.036640990525484085,0.1010001078248024,-0.08350234478712082,
-0.012182985432446003,0.2099231481552124,-0.08457870036363602,-0.24608704447746277,-0.31207284331321716,0.11678996682167053,
0.10301127284765244,0.2181040346622467,-0.25430452823638916,-0.13296177983283997,0.11098972707986832,0.05531275272369385,
-0.35158365964889526,0.14371958374977112,-0.0812826156616211,0.1613897830247879,0.2010960429906845,0.05783820524811745,
-0.19677862524986267,-0.33810561895370483,-0.05682693421840668,-0.07025942206382751,0.09995030611753464,-0.021219318732619286,
-0.1639905571937561,0.09685935825109482,-0.0405910462141037,-0.22487066686153412,-0.06021411716938019,-0.21061402559280396,
0.15262264013290405,-0.30536162853240967,0.01477676909416914,0.12480258196592331,-0.08294345438480377,-0.19886918365955353,
-0.2055649757385254,-0.2045569270849228,-0.08258814364671707,-0.16125717759132385,0.0669378861784935,-0.08640521764755249,
-0.19815994799137115,0.018888436257839203,-0.11573418229818344,0.29751089215278625,0.39764589071273804,0.2589644193649292,
-0.07345741242170334,0.18549832701683044,-0.0870317742228508,-0.31426694989204407,-0.36888206005096436],[0.12307959049940109,
0.16083428263664246,-0.3270973265171051,0.14957913756370544,0.011428451165556908,-0.20578154921531677,0.09531109035015106,
-0.1906602829694748,-0.16499318182468414,0.042613156139850616,0.0722576305270195,0.13494150340557098,0.26242783665657043,
-0.14658762514591217,0.08576221019029617,-0.1827002316713333,0.12255755811929703,0.16996406018733978,0.23189495503902435,
-0.08188624680042267,0.26757317781448364,0.3399561941623688,0.051345303654670715,0.13834404945373535,0.007343721110373735,
-0.010992570780217648,0.31414076685905457,-0.09893110394477844,0.2600473165512085,0.11652315407991409,-0.22566701471805573,
0.02815377525985241,0.22593554854393005,0.04434037581086159,-0.03607182204723358,-0.2187930941581726,0.17960305511951447,
0.175746351480484,0.10609329491853714,-0.05248887836933136,-0.10736159980297089,0.11441516876220703,0.007410446647554636,
0.07243237644433975,0.23303455114364624,-0.032352421432733536,-0.11000464856624603,0.057353343814611435,-0.17903967201709747,
0.15947073698043823,-0.2399652749300003,0.06396866589784622,0.20269718766212463,0.3277270793914795,-0.1444183588027954,
0.06842546910047531,-0.027242286130785942,-0.20712904632091522,-0.3481038510799408,-0.14917577803134918,-0.284496933221817,
-0.34089145064353943,0.016280846670269966,0.163956418633461],[-0.16343633830547333,0.15431612730026245,0.2846197783946991,
0.12366130203008652,-0.021493632346391678,0.0027043544687330723,-0.3369700014591217,-0.1160488948225975,0.12579134106636047,
-0.13011109828948975,-0.0059960070066154,0.057549647986888885,-0.17784857749938965,-0.34806719422340393,0.319504052400589,
-0.05671334266662598,-0.19984838366508484,0.22178322076797485,0.23654358088970184,0.24524836242198944,-0.12338787317276001,
-0.03827574476599693,0.05145282298326492,0.2819271683692932,0.12984305620193481,0.2996455729007721,-0.0481715053319931,
-0.09133268892765045,0.3282625079154968,0.05033636465668678,-0.07629760354757309,0.27593907713890076,-0.16707843542099,
0.037027932703495026,0.1911749690771103,-0.13670192658901215,-0.08683620393276215,0.15659809112548828,-0.0288886446505785,
-0.10727880895137787,-0.1730422079563141,0.2013138383626938,0.0369093157351017,-0.16796977818012238,0.19888903200626373,
-0.18166139721870422,0.272871732711792,-0.20982219278812408,-0.05354003608226776,0.1352933645248413,0.20605622231960297,
0.032861582934856415,0.14022333920001984,-0.09302368015050888,-0.22555717825889587,0.012260297313332558,-0.15809503197669983,
-0.07891178131103516,0.027954645454883575,-0.05518230423331261,0.36142992973327637,0.04778793826699257,-0.33949440717697144,
-0.04821531102061272],[0.12196975201368332,-0.035887300968170166,0.19372832775115967,-0.13340111076831818,
0.03246121108531952,-0.16906507313251495,0.0576745830476284,-0.03650765120983124,-0.03633008897304535,0.048886436969041824,
-0.29411864280700684,0.33233991265296936,0.012336122803390026,0.015225355513393879,0.006734182592481375,0.1409924328327179,
0.2012346237897873,-0.06703673303127289,0.21650691330432892,0.0009543549967929721,0.1710769236087799,-0.12074077874422073,
0.11993233114480972,0.11773672699928284,0.10888750851154327,-0.24322113394737244,-0.215538889169693,0.11176079511642456,
0.41095465421676636,0.11989382654428482,-0.1393592357635498,0.3574281334877014,-0.21980682015419006,0.25007981061935425,
-0.18326818943023682,-0.14324851334095,0.04737600311636925,-0.12186078727245331,0.187961608171463,-0.10184483230113983,
0.27053332328796387,0.020269153639674187,0.21507450938224792,-0.030405336990952492,-0.2537459433078766,0.2502354681491852,
0.2118661105632782,-0.11850430071353912,-0.20523369312286377,-0.09536648541688919,-0.16900664567947388,0.18728262186050415,
-0.3003438413143158,-0.06943359971046448,0.07900349795818329,0.3739664554595947,-0.2005165070295334,0.24778035283088684,
0.03428784757852554,-0.2065771371126175,-0.17074668407440186,0.1058393195271492,0.0878479927778244,-0.06206655129790306],
[-0.1469486504793167,-0.21380615234375,-0.08684057742357254,-0.13678443431854248,0.16037248075008392,-0.22856055200099945,
0.1506439447402954,0.010126662440598011,-0.008763027377426624,-0.14623454213142395,0.2378333956003189,-0.10399185121059418,
-0.3417316675186157,-0.08967567980289459,0.3419460654258728,0.2751063108444214,0.2163880169391632,-0.04868348315358162,
-0.01115281879901886,-0.0869724452495575,0.24736388027668,-0.09428606927394867,0.16591669619083405,0.1458258181810379,
-0.31161248683929443,0.01652534492313862,0.16271021962165833,-0.28909894824028015,0.0511748380959034,-0.06381849944591522,
-0.4576281011104584,-0.10427776724100113,-0.16901221871376038,-0.07958657294511795,-0.25422579050064087,-0.009065182879567146,
0.060472410172224045,-0.26091694831848145,-0.11845475435256958,-0.03573748096823692,-0.07974299788475037,0.21237283945083618,
-0.20985519886016846,-0.197572261095047,0.14734719693660736,0.21684589982032776,0.06396257132291794,0.16349318623542786,
0.17216834425926208,0.08747556060552597,0.0029478282667696476,-0.28519758582115173,-0.2624150514602661,0.07138987630605698,
0.14837022125720978,-0.07374727725982666,0.17307114601135254,-0.06756448745727539,0.15593591332435608,-0.07237044721841812,
0.008681436069309711,0.19565586745738983,-0.09862740337848663,-0.06326927989721298],[0.2914811968803406,0.13912804424762726,
-0.016775446012616158,0.49780020117759705,0.1523798257112503,0.33028286695480347,-0.06436024606227875,-0.44953712821006775,
-0.023683149367570877,0.06507702171802521,0.19542139768600464,-0.2751493453979492,-0.26399749517440796,0.030283944681286812,
-0.20450617372989655,0.1326024830341339,0.16574040055274963,-0.1834220141172409,0.0803748220205307,0.036394935101270676,
0.058787327259778976,-0.12610292434692383,0.19690266251564026,0.029170706868171692,0.08431866019964218,-0.3556894361972809,
-0.18147511780261993,-0.009688077494502068,0.05815458297729492,-0.22396717965602875,0.02435002475976944,-0.11830511689186096,
-0.036297507584095,-0.044203631579875946,-0.09910497814416885,-0.10007113963365555,0.26705533266067505,-0.22236774861812592,
-0.04215670004487038,0.07181213051080704,-0.1852862387895584,-0.36753031611442566,-0.06839893013238907,-0.35263729095458984,
-0.00799351092427969,0.06819464266300201,-0.016644442453980446,-0.030591614544391632,-0.18615707755088806,
0.1786695122718811,-0.07697173207998276,-0.0491134449839592,0.3760444223880768,-0.04827575758099556,-0.17511169612407684,
0.11145508289337158,-0.05266539379954338,0.0670509859919548,0.16967175900936127,0.10279397666454315,0.04856985807418823,
0.028099268674850464,-0.16435755789279938,0.09167522937059402],[0.0722731202840805,-0.21319171786308289,0.020930437371134758,
0.350003719329834,0.1855766475200653,-0.1288202702999115,-0.07435687631368637,-0.10310249030590057,-0.051191218197345734,
-0.07148808985948563,-0.07333631068468094,-0.03365645930171013,0.08659346401691437,0.1686996966600418,-0.025575073435902596,
-0.040738679468631744,-0.2814865708351135,-0.03979349881410599,0.049668047577142715,0.28256189823150635,0.03734458237886429,
-0.09741672873497009,0.18042677640914917,-0.2318936139345169,-0.039168667048215866,0.11501599103212357,-0.18765515089035034,
-0.047515593469142914,0.04488581791520119,0.08935514092445374,0.008773463778197765,0.2775818705558777,0.16023091971874237,
-0.4629019796848297,0.006731274537742138,0.11665192991495132,-0.10905393958091736,0.07477231323719025,-0.45031338930130005,
0.32220301032066345,-0.018252529203891754,0.0394333153963089,0.17380404472351074,-0.03457861393690109,0.0909440740942955,
0.31418102979660034,-0.2732975482940674,-0.24017205834388733,0.20796650648117065,-0.28825950622558594,-0.18115773797035217,
-0.206411212682724,-0.19194544851779938,0.3592187464237213,0.004754861816763878,0.12416847795248032,-0.15026266872882843,
0.08508801460266113,-0.03245515376329422,-0.05175447836518288,-0.15764379501342773,-0.14800485968589783,-0.2267543077468872,
-0.20792576670646667],[-0.2709417939186096,0.023288818076252937,0.17519183456897736,-0.11321159452199936,0.24235109984874725,
-0.06832467764616013,-0.3052159249782562,-0.054661452770233154,-0.07413046061992645,-0.0026159463450312614,
-0.03759494051337242,-0.027713505551218987,-0.27521103620529175,0.10088925808668137,-0.28571319580078125,-0.2170102894306183,
-0.04418080672621727,-0.12427178025245667,-0.00829080119729042,-0.070118248462677,0.0536031648516655,0.0478547103703022,
-0.26696348190307617,0.43687108159065247,-0.3719334006309509,-0.02966495044529438,-0.015349914319813251,0.19194579124450684,
0.016323700547218323,-0.255740225315094,-0.014729620888829231,-0.2580181658267975,0.2066766321659088,-0.049546003341674805,
-0.04975876212120056,-0.24073542654514313,-0.3625616431236267,-0.039431311190128326,0.29230406880378723,0.22551992535591125,
0.017090987414121628,-0.03527696058154106,0.14276891946792603,0.2324034422636032,0.07229343056678772,0.22064366936683655,
-0.05540649592876434,0.019215449690818787,-0.29076290130615234,0.10299896448850632,0.03876342624425888,-0.20254157483577728,
-0.15700663626194,0.10296619683504105,-0.1263427585363388,-0.13254456222057343,-0.15945452451705933,0.06950760632753372,
0.2506483793258667,-0.13807478547096252,-0.11658313870429993,-0.34160277247428894,-0.0762639120221138,-0.19441118836402893],
[0.08810127526521683,-0.4207002818584442,0.11101293563842773,0.5380663275718689,-0.06119639053940773,0.14845618605613708,
0.22717149555683136,0.09043263643980026,-0.1526346653699875,0.0930158793926239,-0.00643793772906065,0.12404371798038483,
0.02962356060743332,-0.30562490224838257,0.09423995018005371,0.11909162253141403,-0.08345729112625122,-0.29307061433792114,
0.1116413027048111,0.03488811478018761,0.30054983496665955,0.05744539573788643,0.12785053253173828,-0.002342438558116555,
0.1158866137266159,-0.1576234996318817,0.3321413993835449,-0.04579157009720802,0.040074046701192856,-0.05056999623775482,
0.025433149188756943,-0.2684224843978882,0.10207050293684006,0.2742374837398529,0.20589159429073334,-0.1928737610578537,
-0.1862165629863739,0.06815066933631897,0.12679336965084076,0.14087224006652832,0.022630946710705757,0.013162190094590187,
0.3106462061405182,0.2672891914844513,0.029909741133451462,0.09929841756820679,0.1291920244693756,-0.08821870386600494,
0.24493353068828583,-0.26338449120521545,0.2772262394428253,0.0208903755992651,-0.020553074777126312,-0.1899627149105072,
-0.08256543427705765,-0.023074140772223473,0.0816880315542221,-0.08855262398719788,0.0281910952180624,0.12673988938331604,
0.15180152654647827,0.03388814255595207,0.1163688451051712,-0.1969601958990097],[0.20714041590690613,0.19085875153541565,
-0.2651991546154022,-0.19531801342964172,-0.05650504678487778,0.21694351732730865,0.01670820079743862,-0.11769313365221024,
-0.03798834979534149,0.39280250668525696,-0.20847611129283905,-0.05367216467857361,-0.10271168500185013,-0.019690578803420067,
0.10968690365552902,-0.2113877683877945,-0.1617210954427719,0.08255896717309952,0.019816793501377106,0.007816746830940247,
-0.14953865110874176,-0.19970810413360596,0.3785705864429474,-0.18973945081233978,-0.20119808614253998,-0.1144370511174202,
0.01694486476480961,0.1164841502904892,-0.05673489347100258,0.10857301205396652,0.06688480824232101,0.08965158462524414,
-0.0907801166176796,0.22221888601779938,-0.01507600862532854,-0.163983553647995,-0.12207875400781631,-0.5720140933990479,
0.17592991888523102,0.01730497181415558,-0.22538308799266815,0.2369508296251297,0.3144102394580841,-0.0021555686835199594,
0.12304127961397171,-0.22234801948070526,0.07285962998867035,0.07671165466308594,0.2967380881309509,-0.09526506066322327,
0.17007924616336823,-0.015261048451066017,-0.15835268795490265,0.2394990473985672,-0.007262957748025656,-0.07188601791858673,
0.056512750685214996,-0.09153773635625839,0.1084105372428894,-0.06065048649907112,-0.11278710514307022,-0.20533880591392517,
-0.18345916271209717,0.1764659583568573],[0.035359881818294525,-0.33959800004959106,-0.05254483222961426,0.01581498421728611,
0.12678058445453644,-0.11153842508792877,0.05861009284853935,-0.20736977458000183,0.09087109565734863,0.07688193023204803,
0.012835526838898659,0.051332633942365646,0.025602929294109344,-0.019894927740097046,-0.005082852207124233,
-0.32758912444114685,0.05052473396062851,-0.21577440202236176,-0.3418090045452118,-0.2744818329811096,0.016519390046596527,
0.11494287848472595,0.31086036562919617,0.01941567100584507,-0.15697841346263885,0.39055922627449036,-0.08525193482637405,
0.06927715986967087,0.199907585978508,-0.22038643062114716,0.15547114610671997,-0.13368816673755646,-0.018498411402106285,
0.12002904713153839,0.040818218141794205,0.2463402897119522,-0.2440345287322998,-0.12582208216190338,0.14932185411453247,
-0.1832764893770218,0.1019384115934372,0.14814510941505432,0.03859465941786766,-0.19199231266975403,-0.13085469603538513,
0.11990360915660858,-0.18794474005699158,-0.4726777672767639,-0.1613038331270218,0.18667085468769073,-0.27972787618637085,
0.16071544587612152,-0.05213046446442604,0.0707203820347786,-0.12327386438846588,0.11193806678056717,0.20684491097927094,
-0.11510874330997467,-0.2421308308839798,0.34549206495285034,0.19513438642024994,0.13529321551322937,-0.12323524802923203,
0.1382931023836136],[-0.0009397284011356533,0.11686933040618896,-0.31809207797050476,-0.015228488482534885,
0.009406011551618576,0.18988807499408722,-0.049638234078884125,0.13751250505447388,-0.07719321548938751,0.21532389521598816,
-0.06685017049312592,-0.19940830767154694,-0.08553148061037064,-0.14106681942939758,0.07873725891113281,-0.16053728759288788,
-0.2575880289077759,0.1054750382900238,-0.2034737765789032,-0.2705095410346985,0.10395850241184235,0.18885590136051178,
0.11996772140264511,-0.012399733066558838,-0.11913656443357468,-0.12466613203287125,0.23890714347362518,0.18581169843673706,
0.3485633432865143,0.12263981252908707,0.03559967130422592,0.12817928194999695,0.11005838960409164,-0.4145396053791046,
-0.21940386295318604,0.08208530396223068,0.009961090050637722,0.07565250992774963,-0.06270436197519302,-0.3887057602405548,
0.2497696727514267,-0.11237268894910812,0.1702546626329422,0.018698949366807938,-0.037330735474824905,0.3445914387702942,
-0.16053546965122223,0.17862707376480103,-0.09402728080749512,0.017907217144966125,0.1387365162372589,0.14252538979053497,
0.0019927474204450846,-0.19390271604061127,0.15741419792175293,-0.04646633192896843,-0.4004967212677002,-0.18009155988693237,
0.20187054574489594,0.10974166542291641,0.13575154542922974,0.19067032635211945,-0.22024980187416077,-0.2195652574300766],
[0.19615180790424347,-0.08125182241201401,-0.09997155517339706,-0.0585482195019722,0.002377967583015561,-0.030972719192504883,
0.279689222574234,-0.20138674974441528,-0.05505621060729027,-0.2393282949924469,-0.17479246854782104,0.3133969008922577,
0.0747888833284378,0.02214122749865055,-0.3209295868873596,0.15092460811138153,-0.18598532676696777,-0.04623262211680412,
0.0719386488199234,0.08725734055042267,0.15168453752994537,-0.09012077003717422,-0.05843514949083328,0.11276666074991226,
-0.2367631196975708,-0.04710595682263374,0.192075714468956,0.39159804582595825,-0.07209227979183197,0.014816781505942345,
-0.1558803766965866,0.07561255246400833,-0.2707534730434418,-0.17480213940143585,0.020688729360699654,0.10252678394317627,
-0.16816399991512299,0.2392892688512802,-0.13417311012744904,0.19871573150157928,-0.132453054189682,0.03758358955383301,
-0.13981126248836517,-0.05176088586449623,-0.3750512897968292,-0.14832237362861633,0.1658863127231598,0.35261860489845276,
-0.12475350499153137,0.06975102424621582,0.3747788369655609,0.1697724163532257,0.03105650469660759,0.015723178163170815,
0.02476545050740242,0.020948443561792374,0.3380029797554016,-0.10662916302680969,-0.11189722269773483,0.03188486024737358,
-0.005459093023091555,-0.005291887558996677,-0.49654000997543335,0.1441711038351059],[0.16432130336761475,
-0.005934141576290131,0.23679472506046295,0.10007194429636002,-0.20369471609592438,0.08038656413555145,0.3003651201725006,
0.1891939491033554,-0.03876131772994995,0.3752976059913635,-0.06190751865506172,-0.053218938410282135,0.03379223868250847,
0.22274620831012726,0.06119590252637863,-0.19515858590602875,0.00864668469876051,-0.15990234911441803,0.05763784050941467,
-0.37438303232192993,-0.1781166046857834,-0.049960870295763016,-0.16970829665660858,0.1278476119041443,0.053622402250766754,
0.1825137436389923,-0.06315357983112335,0.1293415129184723,-0.07583880424499512,0.2948455810546875,-0.24733860790729523,
-0.0682196319103241,-0.16110624372959137,0.06826452165842056,-0.29049742221832275,-0.3026939630508423,0.0021528038196265697,
0.20076578855514526,-0.07750095427036285,0.072965107858181,0.13921496272087097,0.09433718770742416,-0.1041155681014061,
-0.269544392824173,0.05203627049922943,0.06538067758083344,0.10142983496189117,-0.04183956980705261,-0.1256711333990097,
-0.1407814919948578,0.19087640941143036,-0.5469796061515808,0.07965786755084991,0.2162482738494873,-0.09632525593042374,
0.23267242312431335,-0.1761655956506729,-0.24424046277999878,-0.16978442668914795,0.012755976989865303,0.17248743772506714,
0.09589247405529022,0.013941718265414238,0.06250767409801483],[-0.33901357650756836,-0.20921865105628967,-0.03514735773205757,
0.11890939623117447,-0.05199101194739342,-0.005065068602561951,-0.09654925018548965,-0.06788226962089539,-0.03929714858531952,
-0.11638832837343216,-0.07052472978830338,-0.3641825020313263,0.2929327189922333,-0.17431621253490448,-0.24635273218154907,
0.15229137241840363,0.2879418134689331,0.1739691197872162,0.09238248318433762,-0.10327605158090591,-0.13050740957260132,
0.18701627850532532,0.15468353033065796,0.2018294483423233,0.16234718263149261,0.09583770483732224,-0.02916586957871914,
-0.06507396697998047,-0.1950896829366684,-0.23196306824684143,0.19220437109470367,0.244031623005867,-0.27920612692832947,
0.06616116315126419,-0.05909493565559387,-0.23016655445098877,-0.21254809200763702,-0.09812551736831665,-0.08465416729450226,
-0.21868620812892914,0.0271065142005682,0.05716865137219429,-0.21311840415000916,0.058104466646909714,-0.23962675034999847,
-0.04672243818640709,-0.19614729285240173,0.24306675791740417,0.2650797665119171,-0.008838211186230183,0.3379279375076294,
0.04658155143260956,0.1565721035003662,0.21765252947807312,-0.03570210933685303,0.5788164734840393,0.017548466101288795,
-0.06034065783023834,0.11108836531639099,-0.010145322419703007,0.0203699991106987,-0.1455666869878769,0.06905031204223633,
-0.10066203027963638],[-0.27064135670661926,0.11104286462068558,0.23408621549606323,0.00029520911630243063,
0.24223801493644714,0.41862615942955017,-0.11813443899154663,0.008281570859253407,-0.10792127251625061,-0.059007883071899414,
-0.3437005877494812,0.17032389342784882,-0.007410119287669659,0.07242646813392639,-0.1286928802728653,-0.0015722139505669475,
-0.11515024304389954,0.006270120851695538,0.1504133641719818,-0.13153709471225739,0.21597006916999817,-0.30449220538139343,
0.11390449851751328,-0.08931451290845871,-0.2546537220478058,-0.03542633727192879,-0.04348240792751312,-0.23889271914958954,
-0.016529850661754608,0.1346321702003479,0.15632319450378418,-0.38183924555778503,0.06013965979218483,0.13081640005111694,
-0.47179222106933594,0.02567283809185028,-0.017159828916192055,0.31027236580848694,-0.3118574023246765,-0.3548005521297455,
-0.031220633536577225,-0.02219211310148239,-0.052810002118349075,0.02960575930774212,0.2043726146221161,-0.014083393849432468,
-0.056619368493556976,-0.08666251599788666,0.22718819975852966,0.09169551730155945,0.08198526501655579,0.20448723435401917,
-0.053784310817718506,-0.03368563577532768,-0.10078147798776627,0.1352388709783554,0.07342706620693207,0.10829628258943558,
-0.16533347964286804,-0.05304975435137749,-0.1464524269104004,-0.10928021371364594,-0.01794086955487728,0.1023341715335846],
[0.32863080501556396,0.00042423311970196664,-0.07861127704381943,-0.08685103803873062,-0.4549488127231598,
0.20071132481098175,-0.25869637727737427,-0.0007474180893041193,-0.33254551887512207,-0.0378052182495594,-0.10297375917434692,
-0.039056044071912766,0.15220002830028534,-0.2499082386493683,0.09030464291572571,-0.0014563857112079859,0.08169019967317581,
-0.3667193651199341,-0.2230467051267624,0.054458603262901306,0.08113443106412888,-0.2865627706050873,-0.23439039289951324,
-0.2313753068447113,-0.257416307926178,0.12348354607820511,-0.07436827570199966,0.058388400822877884,0.19359831511974335,
-0.19066093862056732,-0.023781536146998405,-0.016408322378993034,0.378238320350647,-0.1043405830860138,-0.13529612123966217,
0.2262248694896698,-0.08313755691051483,0.005539884325116873,-0.013766045682132244,0.2362753450870514,-0.1010909453034401,
0.5332086682319641,-0.08182252198457718,-0.0998619869351387,0.1408347338438034,0.18256433308124542,0.11010471731424332,
0.09140215814113617,-0.061590906232595444,0.25063231587409973,-0.14054188132286072,0.09569469094276428,-0.055030498653650284,
-0.06127214804291725,-0.2725229859352112,0.22732184827327728,-0.2536483705043793,-0.010019718669354916,0.21966393291950226,
-0.14480361342430115,0.046114273369312286,0.10486283898353577,0.21070218086242676,0.05136736109852791],[0.09581834077835083,
-0.010052136145532131,0.25844377279281616,0.020293282344937325,-0.05705702677369118,-0.17409630119800568,-0.005749347619712353,
0.16212090849876404,0.12944760918617249,-0.24152712523937225,-0.0225293580442667,-0.44665810465812683,-0.03431999683380127,
0.4367360472679138,0.08984329551458359,0.12154941260814667,-0.05475810170173645,-0.10645177960395813,0.04495156928896904,
-0.12358153611421585,-0.13201145827770233,-0.2797299921512604,-0.12422414869070053,-0.12013880908489227,0.1850953847169876,
0.042387332767248154,0.37471210956573486,0.11579698324203491,0.14603880047798157,0.07239805907011032,0.19333702325820923,
0.15772123634815216,0.021505529060959816,0.1336926817893982,0.04818934574723244,-0.08266431838274002,0.0767793357372284,
0.04196469858288765,0.25768184661865234,-0.06156861037015915,-0.4042227268218994,-0.1098749041557312,-0.02962784469127655,
-0.017933370545506477,0.10628990828990936,0.4016916751861572,-0.06574561446905136,0.21636897325515747,0.04444650933146477,
0.0022144175600260496,-0.09067411720752716,0.3403349816799164,-0.24370822310447693,0.024807235226035118,-0.18141330778598785,
0.057995814830064774,0.19239336252212524,-0.3144060969352722,-0.17400586605072021,-0.0823553130030632,0.10091619938611984,
-0.11897218972444534,-0.09745699912309647,-0.005307417828589678],[-0.06642399728298187,0.30228909850120544,
0.1498161256313324,-0.3225705623626709,-0.2748543322086334,0.0765649676322937,0.28665605187416077,-0.15808680653572083,
-0.010027803480625153,0.013899891637265682,-0.19795221090316772,-0.16262297332286835,0.14036281406879425,0.004820821341127157,
0.3537348508834839,-0.22568310797214508,-0.0005958649562671781,-0.02861901931464672,-0.10208306461572647,0.0453803613781929,
-0.019236627966165543,-0.046288445591926575,-0.06467209756374359,0.2120768427848816,-0.07475823163986206,-0.37828460335731506,
0.23435048758983612,-0.36929914355278015,0.012780869379639626,-0.20063361525535583,-0.2185722142457962,-0.043721217662096024,
-0.2581310272216797,-0.2723914384841919,0.05910820513963699,0.2504713535308838,-0.37826046347618103,-0.1252777874469757,
-0.020263703539967537,0.12084680050611496,-0.08582756668329239,-0.30642420053482056,-0.11023886501789093,0.11373984813690186,
0.13523052632808685,0.03698654845356941,-0.0983004942536354,-0.23165109753608704,-0.04354628920555115,-0.10115687549114227,
-0.09791851043701172,0.12052298337221146,0.017503362149000168,-0.08435136824846268,-0.0876450315117836,0.22442209720611572,
-0.057467587292194366,0.27716514468193054,-0.31832098960876465,0.07401334494352341,0.18512657284736633,-0.08814030885696411,
-0.03283015266060829,-0.29327192902565],[-0.11068379878997803,-0.08566392958164215,-0.23314708471298218,-0.0009153534192591906,
0.25092729926109314,0.06817828118801117,-0.22638455033302307,0.1282700151205063,0.16079100966453552,-0.05376359447836876,
0.18203411996364594,0.16291455924510956,-0.08846308290958405,-0.10189651697874069,-0.08101632446050644,-0.3434183895587921,
-0.10032978653907776,-0.14975497126579285,-0.2707063555717468,0.02691764384508133,-0.1839311569929123,-0.35047590732574463,
-0.13861146569252014,-0.04934244602918625,-0.2022862732410431,-0.10953055322170258,-0.010975581593811512,-0.029596563428640366,
-0.005686027929186821,0.04507872089743614,-0.24162112176418304,0.18962733447551727,-0.4381661117076874,-0.11380766332149506,
-0.08834196627140045,-0.1989099681377411,0.478876531124115,0.08652769774198532,0.22300168871879578,0.3244629204273224,
0.017039380967617035,0.151875838637352,0.11929554492235184,0.16048964858055115,0.022243255749344826,0.1294567734003067,
-0.275581032037735,-0.07145228236913681,0.199822798371315,-0.030061224475502968,0.11556144058704376,0.20958805084228516,
0.2818433344364166,-0.22595329582691193,-0.2917114496231079,0.09852218627929688,-0.00886631105095148,-0.10208524763584137,
-0.0632634237408638,0.08868581056594849,-0.26102501153945923,0.12643302977085114,0.1691005975008011,-0.07442406564950943],
[-0.36230704188346863,0.12058860808610916,-0.10933849215507507,-0.06608758866786957,0.20830263197422028,-0.033014945685863495,
-0.0641588494181633,0.02659905143082142,-0.0005547211621887982,0.12147112190723419,-0.06458491086959839,0.43391239643096924,
0.11895889788866043,-0.03888716176152229,0.13682012259960175,-0.010462446138262749,0.0641276091337204,-0.18049991130828857,
-0.08123515546321869,0.09119973331689835,-0.1728990226984024,-0.10019898414611816,0.04651506990194321,-0.07168353348970413,
0.19889920949935913,-0.26786935329437256,0.31652143597602844,-0.14110524952411652,0.1386418491601944,0.07109343260526657,
0.287223756313324,0.10877368599176407,0.1345617026090622,0.1373879462480545,-0.040310896933078766,-0.09767217189073563,
-0.15523502230644226,-0.18451572954654694,-0.13691885769367218,0.09025362133979797,-0.08899896591901779,0.20893420279026031,
-0.3024437725543976,0.1811462938785553,-0.11038649082183838,0.2841186225414276,0.04205743595957756,0.2810322940349579,
-0.2190428078174591,-0.20993447303771973,-0.22059819102287292,-0.3398374319076538,0.21488980948925018,0.15132930874824524,
-0.16569048166275024,0.01395076047629118,-0.10901530086994171,0.046203743666410446,0.08105788379907608,0.13106708228588104,
0.1639128476381302,0.32097765803337097,-0.168422669172287,0.2840980291366577],[0.11169491708278656,-0.0024793364573270082,
-0.060670286417007446,-0.08695187419652939,-0.015514388680458069,-0.13923893868923187,0.10497549176216125,
0.07033932209014893,-0.07215625047683716,0.013132020831108093,-0.2677738070487976,0.0837770402431488,-0.14563003182411194,
-0.25464311242103577,-0.3653576672077179,0.00986544694751501,-0.10761193931102753,0.0712958499789238,-0.13456280529499054,
0.2681812345981598,-0.13254541158676147,-0.2227598875761032,0.21788804233074188,-0.1373496651649475,0.1947181522846222,
-0.07992929965257645,-0.09200721234083176,-0.381173312664032,-0.14476704597473145,-0.44189736247062683,-0.11566408723592758,
-0.015084447339177132,-0.1379072219133377,0.11897961795330048,0.0084656598046422,-0.16371627151966095,0.06460955739021301,
0.23438194394111633,0.07055357098579407,-0.1665988564491272,0.09774269908666611,-0.0037044272758066654,-0.1695537567138672,
-0.17367522418498993,-0.10076987743377686,0.24038656055927277,0.027515141293406487,0.049686457961797714,-0.19557686150074005,
-0.16840416193008423,0.31923896074295044,0.10415578633546829,-0.05921943113207817,0.36446624994277954,0.032386355102062225,
-0.5111424922943115,-0.17640390992164612,-0.2819773554801941,-0.25698813796043396,-0.23382247984409332,0.17843158543109894,
-0.12324363738298416,0.1685647964477539,0.019599901512265205],[0.014847870916128159,0.06198680400848389,0.23949265480041504,
0.24502615630626678,-0.010306157171726227,-0.19375298917293549,0.12238611280918121,0.15408910810947418,-0.3427383005619049,
-0.10261110216379166,-0.15836261212825775,-0.0938941165804863,-0.3019709289073944,-0.20455725491046906,0.1000342145562172,
-0.44482117891311646,0.1567685455083847,0.35064756870269775,-0.007489572279155254,0.37876030802726746,0.22927697002887726,
0.11951351910829544,-0.01408024039119482,0.17048725485801697,0.20735999941825867,-0.11143451184034348,-0.20820549130439758,
0.15936878323554993,-0.31002435088157654,0.20245863497257233,0.060836825519800186,-0.023593369871377945,0.006668493151664734,
-0.19172804057598114,-0.2686547636985779,-0.04555445536971092,-0.08562017232179642,-0.12306194007396698,0.08352231979370117,
-0.04335092753171921,-0.11714094877243042,0.1878710240125656,-0.18069571256637573,-0.05414450913667679,-0.043122369796037674,
-0.010057726874947548,-0.2937192916870117,0.21002739667892456,-0.012573339976370335,-0.07441365718841553,0.037299904972314835,
0.0748988464474678,-0.1679944097995758,-0.24374626576900482,-0.13648870587348938,-0.06169617921113968,0.24265965819358826,
0.05430237576365471,-0.13810361921787262,0.19571536779403687,0.041070930659770966,0.09113709628582001,0.09817958623170853,
0.24134975671768188],[0.10078795254230499,-0.09300775080919266,-0.09615458548069,-0.04447983205318451,0.016025103628635406,
0.3285122811794281,-0.07230300456285477,-0.05629797652363777,0.38418176770210266,0.3614508807659149,-0.20521116256713867,
-0.11238673329353333,-0.2438047081232071,-0.08398589491844177,0.0491873137652874,-0.24210764467716217,0.3091943562030792,
-0.10280910134315491,0.2593114376068115,0.20381183922290802,-0.1152270957827568,0.07066503912210464,-0.057657524943351746,
0.29326075315475464,-0.016679400578141212,0.2884696125984192,0.2714112401008606,-0.15165835618972778,-0.02885150909423828,
0.09691523015499115,0.006605960428714752,-0.09506429731845856,0.21849896013736725,-0.06407207250595093,0.12474201619625092,
0.039645589888095856,0.17997267842292786,0.21486659348011017,0.05848390981554985,0.09361301362514496,0.14155510067939758,
0.05927156284451485,-0.20165547728538513,-0.11964622139930725,-0.24997788667678833,0.05565889924764633,0.1398763358592987,
0.1471347212791443,0.21590374410152435,-0.09860736131668091,-0.1158638522028923,0.21350879967212677,-0.20741446316242218,
0.21629390120506287,-0.13608293235301971,-0.12138145416975021,-0.05799044668674469,0.19471138715744019,0.055572204291820526,
0.06281623244285583,-0.32225191593170166,0.2592105269432068,-0.2108907550573349,-0.1556933969259262],[-0.19606898725032806,
-0.014398600906133652,-0.07202677428722382,0.08937989175319672,-0.2959524393081665,-0.03042655810713768,0.18314136564731598,
-0.27089619636535645,-0.019567886367440224,-0.1341988742351532,-0.21808050572872162,0.05686384066939354,-0.17934921383857727,
0.3371032774448395,-0.1936202049255371,-0.1467781811952591,0.0053826733492314816,-0.34549054503440857,-0.023315614089369774,
0.12990844249725342,-0.14333127439022064,0.24743875861167908,0.3252786099910736,-0.07395919412374496,-0.21680276095867157,
0.14255724847316742,0.3985746502876282,-0.10379467159509659,0.018847554922103882,0.2907107472419739,0.09778103977441788,
-0.020592279732227325,-0.22441357374191284,-0.1657044142484665,0.2157028466463089,-0.18668274581432343,0.03260429948568344,
0.12520483136177063,0.02123270370066166,-0.04279034584760666,-0.009360913187265396,0.18513686954975128,0.08019614964723587,
-0.26085150241851807,0.12877830862998962,-0.005855630151927471,-0.14514793455600739,0.008999780751764774,-0.1042431890964508,
0.14380650222301483,-0.11212657392024994,-0.03803085535764694,0.08516382426023483,-0.26449817419052124,0.14024606347084045,
0.00507509708404541,-0.15631330013275146,0.33385613560676575,0.19162483513355255,-0.28120332956314087,0.1512824445962906,
0.0006384584121406078,0.3603859841823578,0.05664481967687607],[-0.03585728257894516,0.03187250718474388,0.17469431459903717,
0.02538805827498436,-0.2784693241119385,-0.05516859143972397,0.1259152889251709,-0.15512533485889435,0.2688189744949341,
-0.005250665824860334,0.0008299169130623341,0.1680879443883896,0.21741734445095062,-0.24907082319259644,-0.05562150850892067,
0.0428537093102932,0.06598985940217972,0.22324779629707336,-0.15894639492034912,-0.13473595678806305,-0.10358360409736633,
-0.15339910984039307,0.5429012179374695,0.22075651586055756,-0.13169100880622864,0.013693256303668022,-0.11745643615722656,
0.3067004680633545,0.026849959045648575,0.03171323239803314,0.24486775696277618,0.03558740392327309,-0.0008209344232454896,
0.18150542676448822,-0.11780375242233276,-0.022407488897442818,0.07463414967060089,0.09321410953998566,-0.0409846231341362,
0.31402304768562317,0.20474466681480408,-0.09376256167888641,-0.06780674308538437,-0.13265790045261383,0.40590164065361023,
0.2167801707983017,0.11999581754207611,0.4455791115760803,0.12184450775384903,-0.0087913628667593,-0.2575196921825409,
-0.09907007962465286,0.046094052493572235,-0.2146247923374176,-0.09383665025234222,-0.3004743158817291,-0.06696926802396774,
-0.10338085144758224,-0.04224275425076485,0.05516514927148819,-0.1438058316707611,-0.05945926532149315,-0.0038994515780359507,
-0.32432112097740173],[0.027530362829566002,-0.010773938149213791,0.05763322860002518,0.04492378234863281,
-0.26057592034339905,0.17125912010669708,-0.09235625714063644,0.02722311019897461,0.17696721851825714,0.14579355716705322,
-0.180154949426651,0.2886291742324829,-0.04032091423869133,0.059856634587049484,0.12317278236150742,0.17770367860794067,
0.2275899350643158,-0.026060421019792557,-0.015643754974007607,0.1252099871635437,0.12209160625934601,0.06951770931482315,
-0.2669132649898529,0.15118393301963806,-0.0564059242606163,0.07360341399908066,0.039433304220438004,-0.20581355690956116,
-0.43736958503723145,-0.2879239022731781,-0.22502188384532928,0.3052334487438202,-0.12549139559268951,0.010088528506457806,
-0.18145371973514557,-0.012515866197645664,0.05995651334524155,0.14070717990398407,-0.20599162578582764,-0.24980218708515167,
0.017202137038111687,0.044210754334926605,0.49625274538993835,0.1002875342965126,-0.04328012466430664,0.028692182153463364,
-0.28076955676078796,0.14821039140224457,-0.15215744078159332,-0.09022500365972519,-0.37396949529647827,0.0022388207726180553,
0.024597495794296265,-0.07071002572774887,-0.02169783040881157,-0.0678829476237297,0.21929441392421722,-0.28272557258605957,
0.21095947921276093,0.014818040654063225,0.3154141306877136,-0.2371179461479187,-0.15201282501220703,0.015754934400320053],
[-0.05299610644578934,-0.22210802137851715,-0.15526261925697327,-0.009663267992436886,-0.07913254201412201,
-0.08270127326250076,-0.20433446764945984,0.0568385124206543,0.021999541670084,-0.03405493497848511,-0.26304513216018677,
-0.23630699515342712,0.10501612722873688,-0.2003711760044098,0.3057366609573364,0.14561744034290314,-0.06368071585893631,
-0.1411101520061493,-0.07493329793214798,0.1219479963183403,0.21497365832328796,0.07166759669780731,-0.09563164412975311,
-0.050569988787174225,-0.4986961781978607,-0.22036148607730865,-0.13523909449577332,-0.06160006672143936,-0.23875285685062408,
0.34560608863830566,0.2983960509300232,0.2372257560491562,0.08865974843502045,0.3567908704280853,0.03373100981116295,
-0.210444375872612,0.1680329144001007,0.08134447783231735,0.12773065268993378,0.03773565962910652,-0.07500243186950684,
-0.15337349474430084,-0.30670613050460815,-0.1836942434310913,-0.24813885986804962,-0.12397348135709763,-0.17153921723365784,
-0.1608971804380417,-0.18124856054782867,0.06751703470945358,0.04566308110952377,-0.12779098749160767,0.045815303921699524,
0.02479155920445919,0.113888218998909,-0.02064305916428566,0.07289741933345795,0.06470729410648346,-0.2314021736383438,
0.08542228490114212,0.21165819466114044,-0.22261252999305725,-0.14108896255493164,-0.26412174105644226],[-0.1543063223361969,
-0.11859208345413208,-0.345630407333374,-0.15365637838840485,0.2027137130498886,0.031566470861434937,-0.10386406630277634,
0.1464531570672989,0.052704449743032455,0.05224575102329254,-0.11052409559488297,-0.27757492661476135,0.40562060475349426,
0.11700517684221268,0.12359665334224701,0.020340893417596817,0.06441136449575424,-0.11046041548252106,0.10589990019798279,
0.1811346709728241,0.379962295293808,-0.1185683086514473,0.017964288592338562,0.08900430053472519,0.14293770492076874,
0.23045679926872253,-0.1946195363998413,0.10377098619937897,0.08032059669494629,-0.16178302466869354,-0.046252042055130005,
-0.3751208186149597,-0.2519357204437256,-0.04237918555736542,-0.025360381230711937,-0.08226540684700012,0.06479958444833755,
0.11009664833545685,0.1877468228340149,0.2881159782409668,0.03940124064683914,-0.16163226962089539,0.10357210785150528,
-0.0471620112657547,0.28354430198669434,-0.11442042142152786,-0.12953585386276245,0.22672760486602783,0.0020750723779201508,
-0.18678930401802063,-0.05949346721172333,0.13345468044281006,-0.05143406614661217,-0.09083732217550278,0.14232444763183594,
-0.0005076684174127877,-0.2440175563097,0.19527366757392883,-0.07471830397844315,-0.036756109446287155,0.34040823578834534,
0.022870320826768875,-0.24173752963542938,0.3994103670120239],[0.06536746025085449,-0.2140502780675888,-0.017349304631352425,
-0.1429842710494995,-0.016071850433945656,0.2910815179347992,-0.11430466920137405,-0.16109208762645721,-0.18450212478637695,
0.05173438414931297,-0.12639310956001282,-0.044435590505599976,-0.23081281781196594,-0.1996835619211197,-0.12020227313041687,
0.010064832866191864,-0.06556043028831482,-0.09427863359451294,-0.037593480199575424,0.15823894739151,-0.05850151181221008,
-0.13004323840141296,-0.10720700025558472,0.13082365691661835,0.2475403994321823,0.2522379755973816,0.12126188725233078,
0.13815821707248688,0.09662314504384995,0.2813822627067566,-0.35382476449012756,0.3068341314792633,0.024463482201099396,
0.40255826711654663,-0.042498569935560226,0.1478867381811142,-0.3071899712085724,-0.03801107779145241,-0.025063209235668182,
0.10023017972707748,0.024323731660842896,-0.4239744544029236,-0.2864947021007538,0.1134374812245369,0.23922564089298248,
0.1231786385178566,-0.3472888469696045,-0.06304648518562317,0.03302494436502457,0.028556732460856438,-0.03937700018286705,
-0.022034335881471634,0.168212428689003,-0.035692375153303146,0.36727792024612427,-0.09286651015281677,0.11334475129842758,
-0.16231220960617065,0.05588742345571518,-0.03806672990322113,-0.15603205561637878,0.021570060402154922,0.11107414960861206,
0.24276694655418396],[0.023931102827191353,-0.1860419362783432,-0.07507217675447464,-0.08370061218738556,-0.35728031396865845,
0.040591489523649216,0.06074604392051697,0.1509598195552826,-0.2166040539741516,0.2409476488828659,0.18466494977474213,
0.27875351905822754,0.016349798068404198,0.170757457613945,0.18363042175769806,0.12329430878162384,-0.21611756086349487,
-0.012219061143696308,0.08860868215560913,-0.15036554634571075,-0.2017970085144043,0.007996592670679092,0.044690247625112534,
0.5093945264816284,0.10835286974906921,0.0954643115401268,-0.2772170305252075,-0.23933905363082886,0.14417026937007904,
-0.2189723253250122,0.12986525893211365,0.00830906443297863,0.08852522820234299,-0.056434839963912964,0.06193562224507332,
-0.19795602560043335,0.13341625034809113,-0.01778241991996765,-0.16783243417739868,-0.01840580813586712,-0.3545520305633545,
0.09058172255754471,-0.10780517011880875,-0.054049402475357056,-0.22156547009944916,0.19652651250362396,-0.2965036928653717,
-0.05031890422105789,0.09642263501882553,0.030025344341993332,0.13098382949829102,0.07654023170471191,-0.008814681321382523,
-0.32585036754608154,0.17166896164417267,-0.12306591123342514,-0.06284670531749725,0.2522612512111664,-0.07958606630563736,
0.1163163036108017,-0.2333156168460846,-0.2882181406021118,-0.16820912063121796,0.15284979343414307],[-0.0036017068196088076,
0.37676018476486206,0.14825664460659027,-0.011471696197986603,-0.06337882578372955,-0.22601309418678284,0.030161332339048386,
0.09980227798223495,-0.26654747128486633,0.0005493303760886192,0.0019652857445180416,-0.12884606420993805,
-0.026484280824661255,0.32267338037490845,0.0382872000336647,-0.07219790667295456,-0.06219208240509033,0.21949289739131927,
-0.2278926819562912,0.22415044903755188,0.16763457655906677,-0.05353378504514694,0.12907232344150543,0.031506188213825226,
-0.12796927988529205,0.2885217070579529,0.08865770697593689,-0.06274867057800293,0.1511315107345581,0.020628441125154495,
-0.045200008898973465,-0.2913397252559662,0.035577792674303055,0.3926621973514557,-0.10916959494352341,-0.16383793950080872,
0.13889957964420319,-0.045118339359760284,-0.2793084383010864,0.34253475069999695,0.13638842105865479,0.018220067024230957,
0.08040930330753326,0.12844380736351013,-0.3747016191482544,0.11306169629096985,-0.04350356012582779,-0.06645451486110687,
0.14203676581382751,0.07741118967533112,-0.07217995822429657,0.31418535113334656,0.43715304136276245,0.16880245506763458,
0.13326020538806915,-0.000457067129900679,0.04879263788461685,-0.01770181395113468,0.26930946111679077,0.07175721228122711,
0.086921326816082,0.14053216576576233,-0.07323217391967773,-0.21620391309261322],[-0.025477634742856026,0.25243309140205383,
-0.01777791790664196,-0.15189750492572784,0.09705886244773865,-0.17182759940624237,0.18449749052524567,-0.10501403361558914,
0.2788237929344177,0.2570628821849823,-0.03192049264907837,0.07533419132232666,-0.02461233362555504,0.11568255722522736,
-0.3652392029762268,0.04722294956445694,0.21793951094150543,-0.2959502041339874,0.1520884931087494,0.19641926884651184,
0.21322683990001678,0.2903658449649811,-0.23021440207958221,-0.01770039089024067,-0.10172379016876221,-0.06161758303642273,
-0.3063760995864868,0.025745846331119537,0.18308603763580322,-0.02039215713739395,0.10049688816070557,0.09344890713691711,
0.12032774090766907,-0.01921263337135315,0.15118534862995148,-0.20136047899723053,-0.06209297478199005,-0.23641300201416016,
-0.2625683546066284,-0.070710688829422,-0.07023349404335022,0.10591842234134674,-0.1862347573041916,0.12268044799566269,
0.2565922141075134,0.17051738500595093,-0.11588218808174133,-0.0937441885471344,0.42441248893737793,0.10307105630636215,
0.1673704981803894,0.12077511847019196,0.02752392739057541,-0.24190066754817963,0.0633796975016594,-0.008118422701954842,
0.045902058482170105,-0.3207020163536072,-0.2312287837266922,-0.04556186869740486,0.2801856994628906,0.08773038536310196,
-0.028946980834007263,-0.1375902146100998],[-0.2672658860683441,0.07295484095811844,-0.14209748804569244,0.07379854470491409,
-0.3867137134075165,-0.2615385055541992,-0.13479727506637573,-0.09168367832899094,0.035926416516304016,-0.0361986979842186,
-0.1463661640882492,-0.06600656360387802,0.12399136275053024,-0.22434759140014648,-0.024679778143763542,0.15229693055152893,
-0.13933509588241577,-0.09345931559801102,0.06501906365156174,0.024055497720837593,0.017887428402900696,-0.11729446053504944,
-0.06762917339801788,0.14631059765815735,-0.1791253685951233,0.046155985444784164,-0.002569119445979595,0.3533179759979248,
0.009972665458917618,0.025089869275689125,-0.07854125648736954,-0.1648673117160797,-0.026952853426337242,-0.12697733938694,
0.1567429155111313,-0.30258744955062866,0.2063513994216919,-0.16521507501602173,-0.35503897070884705,-0.27638405561447144,
-0.15648210048675537,-0.367878258228302,0.05503561720252037,-0.06314621865749359,0.07215602695941925,0.032338473945856094,
0.06238461285829544,-0.21514156460762024,-0.12882639467716217,-0.28863662481307983,0.09949681907892227,0.10636714845895767,
-0.11956783384084702,0.2630595862865448,-0.21681854128837585,-0.10263386368751526,0.14528204500675201,-0.02561839297413826,
0.08258798718452454,0.2203875631093979,-0.2394351214170456,0.35135379433631897,0.24256031215190887,0.22997795045375824],
[0.037651292979717255,0.06346984207630157,0.11478075385093689,0.3956146836280823,-0.061660610139369965,0.1332021951675415,
-0.024004798382520676,0.26774558424949646,0.19474345445632935,-0.16283303499221802,-0.11113938689231873,0.3137655258178711,
0.018727900460362434,0.08056788891553879,0.18942312896251678,0.0003959483583457768,0.3316568434238434,0.090509332716465,
-0.044362831860780716,-0.12407849729061127,0.029601512476801872,0.34348487854003906,-0.11463774740695953,-0.15860649943351746,
-0.27326488494873047,0.19348768889904022,-0.031557124108076096,0.06139087304472923,0.20980729162693024,-0.03364004194736481,
-0.021239152178168297,0.2154715359210968,-0.21408165991306305,0.07724538445472717,-0.1754135936498642,0.25256457924842834,
-0.0965111181139946,-0.2717997431755066,0.08007435500621796,0.08419955521821976,-0.1311470866203308,-0.21236847341060638,
-0.11498593538999557,-0.07623258978128433,-0.03245413675904274,0.15502171218395233,0.03542245924472809,0.09930471330881119,
0.067074254155159,-0.24848194420337677,0.42589065432548523,0.13300637900829315,0.1716233640909195,0.2741323411464691,
-0.045733917504549026,-0.3341691792011261,-0.2000490427017212,0.20238493382930756,0.004399739671498537,-0.07966664433479309,
0.011636432260274887,-0.20885725319385529,0.11235879361629486,0.20003366470336914],[-0.03686212748289108,0.050854943692684174,
-0.1315326988697052,0.22259044647216797,-0.24014458060264587,-0.11387067288160324,-0.0343761183321476,-0.5803570747375488,
0.02644701860845089,-0.023859646171331406,-0.1445540487766266,-0.19881954789161682,0.11552630364894867,0.062070537358522415,
0.15589095652103424,-0.3744899034500122,0.039842065423727036,-0.044447824358940125,-0.06626004725694656,-0.224191352725029,
0.17426125705242157,-0.2752610743045807,-0.4236765205860138,-0.14846839010715485,0.1743943840265274,-0.12154640257358551,
-0.17325520515441895,-0.15118154883384705,0.3133026957511902,0.01236969605088234,0.10479233413934708,-0.024128928780555725,
-0.16913846135139465,-0.12023244053125381,0.047261592000722885,-0.10893601924180984,-0.10494241118431091,0.09132262319326401,
0.09962905198335648,-0.05393233522772789,0.3613787889480591,0.3093574643135071,0.004229946061968803,-0.07712298631668091,
-0.011282181367278099,0.26328763365745544,0.22085943818092346,-0.06351014971733093,0.19656109809875488,0.07658717036247253,
-0.1155780479311943,-0.10626134276390076,0.06830978393554688,0.023615596815943718,0.3618474304676056,-0.23662503063678741,
0.1676928550004959,0.13961170613765717,0.2384626567363739,0.18163950741291046,-0.17484556138515472,-0.08653394132852554,
-0.08333632349967957,-0.054618995636701584],[-0.17285239696502686,0.2257513850927353,-0.11486010253429413,
0.11288619041442871,-0.0899825394153595,0.22094613313674927,0.16684219241142273,-0.1490035355091095,0.11516375839710236,
-0.37134867906570435,0.12021704763174057,0.15094564855098724,-0.06209756061434746,0.11083447933197021,0.174480140209198,
-0.23830311000347137,-0.09818178415298462,-0.1131695955991745,-0.007964174263179302,0.2546851933002472,-0.1435321569442749,
-0.004707467742264271,0.11695320159196854,-0.03911355882883072,-0.04934593290090561,0.16510987281799316,-0.0024079964496195316,
0.21981190145015717,-0.05129555985331535,-0.2652324438095093,-0.2008330374956131,-0.07284945994615555,0.36275729537010193,
0.23422536253929138,-0.002832543570548296,0.06825685501098633,0.39367401599884033,-0.14632292091846466,0.14301912486553192,
-0.20059457421302795,0.28452590107917786,-0.016892360523343086,-0.2352410852909088,0.12508870661258698,-0.04103865846991539,
0.13053807616233826,0.00173611578065902,0.07828440517187119,-0.10719763487577438,-0.3828577399253845,0.18456770479679108,
-0.06851097196340561,-0.26002246141433716,-0.1303652673959732,0.13386735320091248,0.36771658062934875,0.14255081117153168,
-0.0760313868522644,-0.060641709715127945,-0.10108701139688492,0.11093174666166306,-0.277652770280838,-0.07189542055130005,
0.01773151010274887],[-0.12806932628154755,0.01528859417885542,-0.11770236492156982,0.2707825303077698,-0.12572838366031647,
-0.12452544271945953,0.2478654384613037,0.09521398693323135,0.23554988205432892,0.13919410109519958,-0.13184261322021484,
-0.09608593583106995,-0.15079642832279205,0.04966387152671814,-0.24400226771831512,0.2774505019187927,-0.0467926450073719,
0.026628870517015457,-0.5106231570243835,0.02616816945374012,-0.009546328336000443,-0.05755086615681648,-0.1725267618894577,
0.029404858127236366,0.19179929792881012,-0.021313989534974098,-0.24778907001018524,-0.2509412467479706,0.13750921189785004,
0.30713197588920593,-0.20547480881214142,-0.19312947988510132,0.03611856698989868,0.16755355894565582,0.1496378779411316,
0.12303747981786728,-0.09478199481964111,-0.14805999398231506,-0.04077709838747978,-0.04496707767248154,0.09602144360542297,
0.06346134096384048,-0.04421176388859749,0.08140615373849869,0.10438349097967148,-0.32158562541007996,-0.2867668867111206,
0.2437952309846878,-0.2662246525287628,0.019056428223848343,0.09019213169813156,0.1727152168750763,-0.2155492603778839,
-0.026595307514071465,-0.35573965311050415,0.16192172467708588,-0.034489210695028305,0.20770536363124847,-0.0327710323035717,
-0.0593109093606472,-0.09887630492448807,-0.10545822232961655,-0.2683069407939911,-0.10434336960315704],[0.3506695032119751,
0.1116933822631836,0.41862237453460693,-0.2515050768852234,-0.005581532139331102,-0.04886924475431442,0.006918005645275116,
-0.10329868644475937,-0.04994034767150879,-0.27540263533592224,0.06695552915334702,0.10363922268152237,0.1327286958694458,
-0.2526898682117462,-0.10373163223266602,0.07547648996114731,0.054907578974962234,-0.10724557936191559,-0.053114574402570724,
-0.12961503863334656,0.0030789284501224756,0.07760456204414368,0.029244575649499893,-0.3055175542831421,-0.20909897983074188,
0.2992621660232544,-0.07934398949146271,-0.33034461736679077,-0.029682599008083344,0.11785588413476944,-0.18169957399368286,
-0.011824200861155987,0.12303676456212997,-0.137504443526268,0.1565820574760437,-0.46510007977485657,-0.14544931054115295,
-0.024512531235814095,0.2609385550022125,-0.17275626957416534,0.030466319993138313,-0.0777001827955246,-0.06607162952423096,
-0.0164010189473629,0.06053446978330612,-0.05317075550556183,-0.10521189868450165,0.25853607058525085,0.03470930829644203,
-0.4245544672012329,-0.11157773435115814,0.019259773194789886,0.055741846561431885,-0.05016157031059265,0.06914962083101273,
0.07694423198699951,-0.19373659789562225,-0.023477230221033096,0.1679537296295166,0.3563065826892853,-0.1533394306898117,
0.05789180472493172,-0.21098798513412476,0.12109380960464478],[-0.4994926452636719,0.04199931398034096,0.07824723422527313,
0.018423259258270264,-0.05427881330251694,0.07944824546575546,0.17217709124088287,0.09490786492824554,-0.224450945854187,
-0.09917587786912918,-0.2372814267873764,-0.1493522971868515,-0.12663981318473816,-0.31869351863861084,-0.13512803614139557,
-0.20021653175354004,-0.048146843910217285,-0.15516570210456848,0.19158002734184265,-0.4305174946784973,0.04440484195947647,
0.09351163357496262,-0.03620756417512894,-0.10507228225469589,0.06832148879766464,0.15595899522304535,-0.1414070576429367,
-0.23971432447433472,-0.09749939292669296,0.061605196446180344,0.04414646700024605,0.09786391258239746,0.07677100598812103,
-0.09670907258987427,0.11845880001783371,0.07264364510774612,0.1727706342935562,-0.31040117144584656,-0.03238366171717644,
0.25100842118263245,-0.034416552633047104,-0.16521793603897095,0.24421846866607666,-0.14142033457756042,-0.3388691544532776,
0.09502492845058441,0.2362358570098877,0.05143553391098976,0.0761232078075409,-0.04410784691572189,-0.25959092378616333,
-0.028100384399294853,0.16399411857128143,-0.22355462610721588,-0.05639476329088211,-0.10074592381715775,0.011928949505090714,
-0.20472405850887299,-0.17955204844474792,-0.3709900379180908,-0.10410019755363464,0.022655297070741653,-0.27922287583351135,
0.14041580259799957],[0.008600122295320034,0.34587621688842773,0.23428112268447876,0.09119105339050293,0.11401313543319702,
0.06060594692826271,0.01616683602333069,0.13647112250328064,-0.04364392161369324,0.06777169555425644,0.43077319860458374,
-0.0826876237988472,0.29633086919784546,-0.21126346290111542,-0.030703218653798103,0.20652733743190765,-0.1974087953567505,
-0.30441051721572876,-0.11679825931787491,0.023214109241962433,0.0536092147231102,0.013049461878836155,0.0240466371178627,
0.2077500969171524,0.12179596722126007,0.09173719584941864,0.19523119926452637,-0.10810224711894989,-0.17212353646755219,
0.10250265151262283,0.11632539331912994,0.2758529782295227,-0.1276479959487915,-0.1439155787229538,-0.13960888981819153,
-0.157933309674263,0.11103811115026474,-0.20717911422252655,-0.07372415065765381,0.022499166429042816,0.48223620653152466,
-0.11729512363672256,-0.23906514048576355,-0.016588294878602028,0.07463495433330536,-0.09215599298477173,-0.04551386460661888,
-0.09800796210765839,0.010466412641108036,0.18790942430496216,0.2234894186258316,0.25987836718559265,-0.29650723934173584,
0.08565709739923477,-0.06023436412215233,-0.2338608205318451,0.40557050704956055,0.2506035268306732,-0.05204055830836296,
-0.23699192702770233,0.10444667190313339,-0.1970212608575821,-0.09486959874629974,0.23607927560806274]],"b":[0.008163170889019966,
-0.057183198630809784,-0.07741054892539978,-0.0961383581161499,-0.013874880969524384,-0.043126676231622696,
-0.03537658229470253,0.04705507308244705,0.07960183173418045,0.059728048741817474,0.012294605374336243,-0.06306451559066772,
0.06198638305068016,-0.05488832667469978,-0.04506058245897293,0.05342240259051323,-0.006878902204334736,-0.014361107721924782,
0.013513518497347832,-0.02006566897034645,0.0411456897854805,-0.00010182643018197268,0.05673976242542267,0.004238282795995474,
-0.024888750165700912,0.0015864954330027103,-0.03975606709718704,-0.01158075500279665,0.010058068670332432,
-0.02143569476902485,-0.03980289027094841,-0.01889742910861969,-0.0065084113739430904,0.0055391681380569935,
-0.05893271788954735,0.032697644084692,-0.03910550847649574,-0.006120595615357161,0.010772344656288624,-0.01103143859654665,
0.014942307025194168,-0.01158381998538971,-0.004874010570347309,-0.05989711731672287,0.04253731667995453,0.038711804896593094,
-0.08872523158788681,-0.026650002226233482,-0.04707649350166321,0.015099624171853065,0.04934994876384735,0.010181696154177189,
0.03876759111881256,-0.024907242506742477,-0.041055746376514435,0.023626508191227913,0.03088575229048729,0.05289530009031296,
-0.049594707787036896,0.05688244104385376,0.036053311079740524,-0.019602682441473007,-0.028882887214422226,
-0.0036967736668884754]},{"W":[[0.016251780092716217,-0.024666396901011467,-0.037744827568531036,-0.0073554967530071735,
-0.007123131304979324,-0.015742797404527664,-0.009042083285748959,0.01108470931649208,0.005003842990845442,
0.031601324677467346,0.01686207205057144,-0.016242146492004395,0.0016967619303613901,-0.010613850317895412,
-0.013744821771979332,0.04373989254236221,-0.012693936936557293,-0.003941194154322147,0.015018831938505173,
-0.015041481703519821,0.0011529290350154042,0.007266980595886707,0.0074342843145132065,0.010328808799386024,
-0.009873516857624054,-0.019109923392534256,-0.01781853847205639,-0.006150309462100267,-0.0124264070764184,
-0.02507990226149559,-0.0222316961735487,0.006281609646975994,-0.008167353458702564,-0.011846890673041344,
-0.031854305416345596,0.03420035168528557,-0.011561543680727482,0.027838803827762604,0.0011843288084492087,
-0.05125291272997856,0.012712426483631134,-0.024394281208515167,-0.019941601902246475,-0.01527880597859621,
0.03341251239180565,0.02965191751718521,-0.01440189778804779,-0.01485475618392229,-0.01872587576508522,0.008539755828678608,
0.007418633904308081,0.007978273555636406,0.0008786739781498909,0.0023253867402672768,0.004666635766625404,
0.0035154286306351423,0.0003141818742733449,0.0039740148931741714,-0.04536810889840126,0.012356201186776161,
0.010554547421634197,-0.007394305430352688,-0.019340500235557556,0.0237534549087286]],"b":[0.05213463678956032]}],
"activation":"tanh","clip":[-1,1],"obs_mean":[0.1599999814311356,0.3383000221974716,0.32203882190251515,0.0005433253031960787,
0.06480904445846364,0.15511125316425156,0.3247886937919797,4.999771436163055e-06,1.10280674293529e-05,2.449296881628068,
0.4881463588329091,0.02575162667565131,0.003891250683459479,1.7142073495416082e-05,0.0008056774542845592,2.28560979938881e-05,
1.071379593463512e-06,0.604408449767339,0.6056938368378958,0.395253320531234,0.2723357187971613,0.3333333132746505,
0.7400000091139051,0.49659694099892754],"obs_var":[5.860305712209672e-10,0.03134665704164333,0.026816060408676182,
0.0005270621576991267,0.007451154762337666,0.0525355735433093,0.011372456853943539,1.4215542672247099e-06,
7.08869723923184e-06,6.503076406902365,0.44776729582637076,0.0009220328636629882,0.0038761094229804267,1.7142351047182367e-05,
0.0008050289095266662,2.2856146995122413e-05,8.417273102426795e-09,0.000716476324213031,0.013384910168751697,
0.037717206321555674,0.02301904033501191,6.348924915149749e-10,8.843024392697317e-10,0.08337527055313328],
"obs_eps":1e-08,"obs_clip":10.0,"obs_names":["force_limit_over_50nN","max_force_over_limit","p95_force_over_limit",
"share_over_limit","amp_error_rms_nm","trace_retrace_rms_nm","mean_phase_minus90_over90","share_repulsive",
"flips_over_100","steepest_step_nm_per_px","roughness_nm","ringing_nm","fired_force","fired_regime","fired_ringing",
"fired_detach","detached_share","setpoint","A0_over_30nm","rate_over_4","gain_per_pixel_over_50","kp_over_0.3",
"trigger_fraction","progress"],"action_names":["rate_mult"],"obs_history":1,"action_set":"rate","squash":"logistic"}'''


DATA_HASHES = {
    "policy": "daf9738bd20f89e00617fb8b19f9b29391096c07b30721d50636a2feb5d80291",
    "P2 rows": "48a04d13e3d0d2fcdcd463210ea701e56fd8500b0122a05e83169778b1508c7f",
    "P2 fit": "36ac0dfa767c0bca54e8d691b4a24ddd94dce1bfae0deffcb5abc0c79686ad3d",
    "P5 calibration": "7832eaafb6a70092de8be5b31691995bf055212c46a41e546f2a173997a2cf8e",
    "selection": "9ac01eeebc815d8107340412ad72acf2b3d4ec88a59585fbc846fbf2779bb477"
}


P1_ACTOR = json.loads(P1_JSON)
P2_FIT = json.loads(P2_JSON)
P5_CAL = json.loads(P5_JSON)
CANDIDATES = json.loads(SELECTION_JSON)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        message = str(exc).replace(os.getenv("AFM_TWIN_KEY") or "\x00", "[redacted]")
        print("S.A.R.K stopped:", type(exc).__name__, message, file=sys.stderr)
        raise SystemExit(1)
