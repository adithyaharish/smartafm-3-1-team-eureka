"""
run_p4.py -- Problem 4 entry point (self-tuning feedback) for the AFM digital twin.

Scans AC-mode images with hold=True and chooses the integral gain line by line with the lag-law tuner in
gain_tuner.py (v3). Needs only numpy, requests and the organisers' afm_client.py next to this file
(or in ../, ../p2/).

    python run_p4.py                                    # one image with whatever the twin has loaded
    python run_p4.py --images 3                         # three images in a row (knowledge carried over)
    python run_p4.py --cases twin5                      # the five 17 Dec twin cases, one image each
    python run_p4.py --cases my_cases.json              # [{"probe": "AC240", "profile": "TipCheck",
                                                        #   "scan_size": 1e-6, "init_gain": 2}, ...]
    options: --url --key --points --lines --scan-rate --scan-size --setpoint --init-gain
             --auto-tune {auto,on,off} --risk {low,normal,high} --lag-target-us --lag-floor-us
             --no-warm --output-json --quiet

Whatever the judge has loaded (probe, sample, scan size) is kept. The judged path (run_self_tuning_scan) reads
only the scan and tune groups and writes only the gain. --cases is a DEVELOPMENT mode: it changes probe and
sample, and restores them at the end. Line 0 is scanned at the loaded gain when that is inside the range the
lever class is known to track quietly, else at the class's verified-quiet start gain (--start judge keeps the
loaded gain whatever it is). Gain limits come from twin.schema()
(fallback: the twin's documented 0-100). Only Height, Amplitude and Phase (trace and retrace) are requested
and used for control; the twin's own per-line metrics are logged, never used.

Importable:  from run_p4 import run_self_tuning_scan
             run, metrics, trace_log = run_self_tuning_scan(twin, lines=64)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", "p2")):
    if p not in sys.path:
        sys.path.append(p)

from gain_tuner import RISK, GainTuner, LineDiag, TunerConfig, diagnose  # noqa: E402

RISK_MARGIN = RISK                                       # the name the v2 runner exported

CONTROL_CHANNELS = ["Height", "Amplitude", "Phase"]      # observable channels only
FALLBACK_GAIN_RANGE = (0.0, 100.0)                       # the twin's range when schema() has none
# the five twin cases of 17 Dec (scan sizes other than lamellar's 200 nm assumed 1 um; edit freely)
PRESETS = {"twin5": [
    {"probe": "AC240", "profile": "TipCheck", "scan_size": 1e-6},
    {"probe": "AC240", "profile": "blazed", "scan_size": 1e-6},
    {"probe": "AC160", "profile": "sinusoidal", "scan_size": 1e-6},
    {"probe": "AC160", "profile": "lamellar", "scan_size": 200e-9},
    {"probe": "AC55", "profile": "stiff/soft", "scan_size": 1e-6}]}


# Instrument prior, one entry per lever class, learned on the twin on 17 Dec 2026 (development runs with
# known settings; nothing here is read from the judged sample). Chosen by the drive frequency alone.
#   C_s      lag x gain of the height loop, in seconds x gain units (the lag law's constant)
#   k_start  a gain that was quiet on every sample tested, used for line 0 when the loaded gain is outside
#            [k_lo, k_max]
#   k_max    the highest gain verified quiet across the samples tested; the tuner never goes above it
#   Q        the class's quality factor, for the cantilever amplitude time Q / (pi f0) when the tune gives none
LEVER_PRIORS = (
    {"name": "AC240 class", "f": (30e3, 130e3), "C_s": 5.1e-3, "k_start": 20.0, "k_lo": 12.0, "k_max": 30.0, "Q": 120.0},
    {"name": "AC160 class", "f": (150e3, 600e3), "C_s": 4.1e-3, "k_start": 20.0, "k_lo": 12.0, "k_max": 26.0, "Q": 450.0},
    {"name": "AC55 class", "f": (0.8e6, 3.5e6), "C_s": 8.6e-3, "k_start": 40.0, "k_lo": 25.0, "k_max": 59.5, "Q": 600.0},
)


def lever_prior(drive_freq):
    """The instrument prior for the lever driven at this frequency, or None for an unknown lever."""
    f = _num(drive_freq)
    if not f:
        return None
    for p in LEVER_PRIORS:
        if p["f"][0] <= f <= p["f"][1]:
            return dict(p)
    return None


def choose_start(g_loaded, prior, g_lo, g_hi, mode="smart"):
    """Gain for line 0. 'judge': the loaded gain, whatever it is (pure line-by-line search from there).
    'smart' (default): the loaded gain when it is inside the range this lever class is known to track
    quietly, else the class's verified-quiet start gain. Line 0 counts in the image scores like any other
    line, so a gain known to ring or to crawl is not scanned at all. Returns (gain, why)."""
    g = g_loaded
    if mode == "judge" or not prior:
        return g, ("loaded gain" + ("" if prior or mode == "judge" else " (unknown lever: no prior)"))
    lo, hi = prior["k_lo"], min(prior["k_max"], g_hi)
    if g is not None and lo <= g <= hi:
        return g, f"loaded gain {g:.4g} is inside the verified range {lo:g}..{hi:g} of the {prior['name']}"
    k = min(max(prior["k_start"], g_lo), g_hi)
    return k, (f"loaded gain {g if g is None else format(g, '.4g')} is outside the verified range {lo:g}..{hi:g} of the "
               f"{prior['name']}: line 0 starts at {k:g}")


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
RUNNING = ("queued", "running")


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


def make_config(risk="normal", lag_target_us=None, lag_floor_us=None) -> TunerConfig:
    """Tuner settings: the target and floor lags in microseconds, scaled by the risk level
    (low: a slower, safer loop; high: closer to the ringing floor)."""
    c = TunerConfig()
    f = RISK.get(risk, 1.0)
    c.lag_target_s = (lag_target_us * 1e-6 if lag_target_us else c.lag_target_s) * f
    c.lag_floor_s = (lag_floor_us * 1e-6 if lag_floor_us else c.lag_floor_s) * f
    return c


def run_self_tuning_scan(twin, points=None, lines=None, scan_rate=None, scan_size=None, setpoint=None,
                         init_gain=None, auto_tune="auto", config: TunerConfig | None = None, risk="normal",
                         prior=None, log=print, quiet=False, start="smart", use_prior=True):
    """Scan one image, tuning the integral gain line by line. Returns (run, metrics, trace_log).
    setpoint: amplitude setpoint as a fraction of the free amplitude (None: keep the twin's).
    auto_tune: 'on' runs twin.tune(auto=True) first, 'off' never, 'auto' only if untuned.
    prior: tuner knowledge from an earlier image with the same probe (GainTuner.knowledge()).
    start: 'smart' picks the line-0 gain with the lever-class prior (choose_start); 'judge' keeps the loaded gain.
    use_prior: False runs the pure v3 search with no instrument prior at all.
    metrics['p4_summary']['knowledge'] holds this image's knowledge for the next one."""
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
    rate = _num(req.get("scan_rate") or scan.get("scan_rate"))
    pts = _num(req.get("points") or scan.get("points"))
    dt_px = 1.0 / (2.0 * rate * pts) if rate and pts else None
    # only the scan and tune groups are read: the lever is recognised by its drive frequency, never from
    # the parameter group (which also holds the tip and the sample)
    f0 = _num(tune_info.get("f0")) or _num(scan.get("drive_freq"))
    lever = lever_prior(f0) if use_prior else None
    q = _num(tune_info.get("q")) or (lever or lever_prior(f0) or {}).get("Q")
    tau_amp = q / (math.pi * f0) if f0 and q else None
    if config is None:
        config = make_config(risk)

    g_loaded = g0
    start_why = "loaded gain"
    if init_gain is None:                                    # an explicit --init-gain is always honoured
        g0, start_why = choose_start(g0, lever, g_lo, g_hi, mode=start)
    tprior = dict(prior or {})
    if lever:                                                # the class prior; an earlier image's knowledge wins
        tprior.setdefault("C_s", lever["C_s"])
        tprior["C_s"] = lever["C_s"]                         # the envelope is the class's, not one image's
        tprior["k_max"] = lever["k_max"]
    tuner = GainTuner(g0, g_lo, g_hi, config=config, dt_px=dt_px, tau_amp=tau_amp, prior=tprior or None)
    run = twin.image(hold=True, mode="AC Mode", gain=tuner.g, **req)
    if not quiet:
        log(f"gain limits {g_lo:g}..{g_hi:g} ({'schema' if lim else 'fallback'}); start gain {tuner.g:.4g}; "
            f"{n_lines} lines; setpoint ratio {f'{ratio:.3g}' if ratio else 'unknown'}; pixel time "
            f"{f'{dt_px * 1e3:.3g} ms' if dt_px else 'unknown (1.95 ms assumed)'}; lever {lever['name'] if lever else 'unknown'}; "
            f"lag target {max(config.lag_target_s, 1.12 * tuner.floor_s) * 1e6:.0f} us, floor {tuner.floor_s * 1e6:.0f} us"
            + (" (warm start)" if prior else ""))
        log(f"line 0: {start_why}" + (f"; prior {lever['name']}: lag x gain {lever['C_s'] * 1e3:.2g} ms, ceiling "
                                       f"{lever['k_max']:g}" if lever else "; no instrument prior"))
        log(f"{'line':>4s} {'gain':>9s} {'state':>8s} {'e_amp':>7s} {'lag_us':>7s} {'margin':>6s} {'lag*g':>6s} "
            f"{'Ki/unit':>8s} {'kappa':>6s} {'r_ring':>6s}  next  reason")
    trace_log, done, t0, tuner_faults = [], 0, time.time(), 0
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
            try:
                g_next = tuner.update(d)
                rec = dict(tuner.log[-1])
            except Exception as exc:                         # noqa: BLE001  the scan goes on at the present gain
                tuner_faults += 1
                g_next = float(g_used)
                rec = {"line": done, "gain": g_used, "next_gain": g_next, "state": "HOLD",
                       "reason": f"tuner error ({type(exc).__name__}: {exc}): gain held"}
            rec.update(row=getattr(line, "line", None), number=getattr(line, "number", None))
            m = getattr(line, "metrics", None) or {}
            rec["twin_line_metrics"] = {k: m[k] for k in ("error_rms", "trace_retrace_rms") if k in m}  # logged, never used
            trace_log.append(rec)
            done += 1
            if not quiet:
                def f(k, w=7, fmt=".3g"):
                    v = rec.get(k)
                    return f"{v:{w}{fmt}}" if isinstance(v, (float, int)) and math.isfinite(v) else f"{'-':>{w}s}"
                log(f"{done - 1:4d} {g_used:9.4g} {rec['state']:>8s} {f('e_amp')} {f('lag_us', 7, '.0f')} "
                    f"{f('margin', 6, '.2f')} {f('lagxgain_px', 6, '.2f')} {f('Ki_per_unit', 8, '.0f')} "
                    f"{f('kappa', 6, '.2f')} {f('r_ring', 6, '.2f')}  {g_next:.4g}  {rec.get('reason', '')}")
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
    lags = [r["lag_us"] for r in trace_log[-8:] if r.get("lag_us")]
    know = tuner.knowledge()
    cert = {"lock_gain": tuner.g, "lag_us_median_last8": float(np.median(lags)) if lags else None,
            "floor_us": tuner.floor_s * 1e6,
            "margin": (float(np.median(lags)) / (tuner.floor_s * 1e6)) if lags else None,
            "Ki_per_unit_per_s": know.get("G_per_unit"), "kappa_dA_dz": know.get("kappa")}
    summary = {"lines_scanned": done, "settling_line": settle, "tuner_settled_at": tuner.settled_at,
               "loaded_gain": g_loaded, "start_gain": gains[0] if gains else None, "start_reason": start_why,
               "lever_prior": lever["name"] if lever else None,
               "final_gain": tuner.g, "ringing_lines": tuner.ringing_lines, "guard_warnings": tuner.warnings,
               "tuner_faults": tuner_faults,
               "gain_limits": [g_lo, g_hi], "certificate": cert, "knowledge": know,
               "error_rms": (metrics or {}).get("error_rms"),
               "trace_retrace_rms": (metrics or {}).get("trace_retrace_rms"),
               "seconds": round(time.time() - t0, 1), **({"tune": tune_info} if tune_info else {})}
    if isinstance(metrics, dict):
        metrics = dict(metrics, p4_summary=summary)
    if not quiet:
        c = cert
        log(f"summary: error_rms {summary['error_rms']}, trace_retrace_rms {summary['trace_retrace_rms']}, "
            f"settled at line {settle}, final gain {tuner.g:.4g}, ringing lines {tuner.ringing_lines}")
        if c["lag_us_median_last8"]:
            log(f"certificate: locked lag {c['lag_us_median_last8']:.0f} us = {c['margin']:.2f} x the "
                f"{c['floor_us']:.0f} us floor; integral gain {c['Ki_per_unit_per_s'] or float('nan'):.4g} /s per "
                f"unit; interaction slope dA/dz {c['kappa_dA_dz'] or float('nan'):.3g}")
    return run, metrics, trace_log


def _restore(twin, saved, log=print):
    """Put back the settings that --cases changed (probe and sample first, then scan and tune)."""
    try:
        twin.set(params={k: saved["params"][k] for k in ("probe", "profile", "tip_radius", "tip_shape", "tilt",
                                                         "half_angle") if k in saved.get("params", {})})
        twin.set(scan={k: saved["scan"][k] for k in ("scan_size", "points", "lines", "scan_rate", "setpoint_ac",
                                                     "gain", "drive_amp", "drive_freq", "aspect")
                       if k in saved.get("scan", {})})
        if saved.get("tune"):
            twin.set(tune=saved["tune"])
        log("settings restored")
    except Exception as e:                                   # noqa: BLE001
        log(f"note: could not restore every setting ({e})")


def run_many(twin, cases=None, images=1, warm=True, log=print, **kw):
    """Several images in one launch. cases: list of dicts (probe, profile, scan_size, points, lines,
    scan_rate, init_gain, setpoint); None scans `images` images with the present settings. With warm=True
    the knowledge of each image (the learned floor and interaction slope) is passed to the next image with
    the same probe. Returns a list of {case, run_id, metrics, lines}."""
    saved = twin.settings() if cases else None
    out, know = [], {}
    todo = cases if cases else [{}] * max(1, int(images))
    try:
        for i, case in enumerate(todo):
            case = dict(case or {})
            params = {k: case.pop(k) for k in ("probe", "profile") if k in case}
            scan_set = {k: case.pop(k) for k in ("scan_size", "points", "lines", "scan_rate") if k in case}
            if params:
                twin.set(params=params)
            if scan_set:
                twin.set(scan=scan_set)
            probe = params.get("probe") or (_group(twin.settings() or {}, "params").get("probe"))
            args = dict(kw)
            if "init_gain" in case:
                args["init_gain"] = case.pop("init_gain")
            if "setpoint" in case:
                args["setpoint"] = case.pop("setpoint")
            if params.get("probe"):
                args["auto_tune"] = "on"                     # a new lever needs its drive retuned
            log(f"\n=== image {i + 1}/{len(todo)}: {params or 'present settings'} {scan_set or ''} ===")
            run, metrics, tl = run_self_tuning_scan(twin, prior=know.get(probe) if warm else None, log=log, **args)
            k = (metrics or {}).get("p4_summary", {}).get("knowledge") if isinstance(metrics, dict) else None
            if k:
                know[probe] = k
            out.append({"case": {**params, **scan_set}, "run_id": getattr(run, "id", None), "metrics": metrics,
                        "lines": tl})
    finally:
        if saved:
            _restore(twin, saved, log=log)
    return out


def connect(url=None, key=None):
    from afm_client import Twin
    url = url or os.environ.get("AFM_URL") or os.environ.get("AFM_TWIN_URL") or "https://smartafm.com"
    key = key or os.environ.get("AFM_KEY") or os.environ.get("AFM_TWIN_KEY") or ""
    if not key:
        sys.exit("set AFM_KEY (your twin API key) or pass --key")
    return Twin(url, key=key)


def _load_cases(spec):
    if not spec:
        return None
    if spec in PRESETS:
        return [dict(c) for c in PRESETS[spec]]
    with open(spec) as f:
        cases = json.load(f)
    if not isinstance(cases, list):
        raise SystemExit("--cases: a JSON list of objects, or a preset name: " + ", ".join(PRESETS))
    return cases


def main(argv=None):
    ap = argparse.ArgumentParser(description="Problem 4: self-tuning integral gain, line by line (lag-law tuner)")
    ap.add_argument("--url", default=None, help="twin URL (default: $AFM_URL or https://smartafm.com)")
    ap.add_argument("--key", default=None, help="API key (default: $AFM_KEY or $AFM_TWIN_KEY)")
    ap.add_argument("--points", type=int, default=None)
    ap.add_argument("--lines", type=int, default=None)
    ap.add_argument("--scan-rate", type=float, default=None, help="Hz")
    ap.add_argument("--scan-size", type=float, default=None, help="m")
    ap.add_argument("--setpoint", type=float, default=None, help="fraction of the free amplitude")
    ap.add_argument("--init-gain", type=float, default=None, help="default: the twin's present gain")
    ap.add_argument("--auto-tune", default="auto", choices=["auto", "on", "off"])
    ap.add_argument("--risk", default="normal", choices=list(RISK),
                    help="lag target and floor x1.15 (low), x1 (normal), x0.9 (high)")
    ap.add_argument("--lag-target-us", type=float, default=None, help="closed-loop lag to aim at (default 176)")
    ap.add_argument("--lag-floor-us", type=float, default=None, help="never below this predicted lag (default 156)")
    ap.add_argument("--images", type=int, default=1, help="images in a row with the present settings")
    ap.add_argument("--cases", default=None, help="a preset (twin5) or a JSON file: a list of cases")
    ap.add_argument("--no-warm", action="store_true", help="do not carry knowledge between images")
    ap.add_argument("--start", default="smart", choices=["smart", "judge"],
                    help="line-0 gain: smart (lever-class prior; default) or judge (the loaded gain as it is)")
    ap.add_argument("--no-prior", action="store_true", help="pure v3 search: no instrument prior, no ceiling")
    ap.add_argument("--output-json", default="p4_result.json")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    twin = connect(a.url, a.key)
    cfg = make_config(a.risk, a.lag_target_us, a.lag_floor_us)
    kw = dict(points=a.points, lines=a.lines, scan_rate=a.scan_rate, scan_size=a.scan_size, setpoint=a.setpoint,
              auto_tune=a.auto_tune, config=cfg, quiet=a.quiet, start=a.start, use_prior=not a.no_prior)
    if a.init_gain is not None:
        kw["init_gain"] = a.init_gain
    cases = _load_cases(a.cases)
    if cases is None and a.images <= 1:
        run, metrics, trace_log = run_self_tuning_scan(twin, **kw)
        out = {"run_id": getattr(run, "id", None), "metrics": metrics, "lines": trace_log}
    else:
        images = run_many(twin, cases=cases, images=a.images, warm=not a.no_warm, **kw)
        out = {"images": images}
        if not a.quiet:
            print("\n  image  error_rms   trace_retrace_rms  settled  final gain  ringing  lock lag (us)")
            for i, im in enumerate(images):
                s = (im["metrics"] or {}).get("p4_summary", {}) if isinstance(im["metrics"], dict) else {}
                c = s.get("certificate", {})
                print(f"  {i + 1:5d}  {s.get('error_rms')!s:>10.10}  {s.get('trace_retrace_rms')!s:>17.17}  "
                      f"{s.get('settling_line')!s:>7}  {s.get('final_gain', float('nan')):10.4g}  "
                      f"{s.get('ringing_lines')!s:>7}  {c.get('lag_us_median_last8') or float('nan'):10.0f}")
    with open(a.output_json, "w") as f:
        json.dump(out, f, indent=1, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x))
    return out


if __name__ == "__main__":
    main()
