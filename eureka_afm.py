"""Team Eureka -- one entry point for the five AFM digital-twin problems.

    python eureka_afm.py --check                     offline self-check (no network)
    python eureka_afm.py --problem N --status        read-only readiness check
    python eureka_afm.py --problem N --live          run problem N on the assigned twin

Problems
    1  best image under 10 nN          PPO R1 actor + reflexes (AC240); fixed rule + reflexes (AC160, AC55)
    2  stable repulsive, lowest force  Gaussian-process bandit + 8-line confirmation
    3  fastest attractive scan         fixed start + reflexes at 10 nN
    4  self-tuning integral gain       ln(gain) tuner from lag fit and coherence-separated ringing
    5  blind tip estimation            judge-ready image ladder + calibrated AC approach curve

Controller inputs at run time: Height, Amplitude and Phase (P5 also ZSensor of its force curve).
Never Truth, MaxForce, MinForce or NormMean. P5 never reads the params group (tip settings).

Key: set AFM_TWIN_KEY (or AFM_KEY) in the environment. URL: AFM_TWIN_URL, default https://smartafm.com.
"""
from pathlib import Path
import argparse, hashlib, json, math, os, sys, time
from urllib.parse import urlsplit
from types import SimpleNamespace
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
LIB = ROOT / 'controllers'
sys.path.insert(0, str(LIB))
import numpy as np
import p13 as ctrl
import p2_bandit as gp
from afm_client import Twin, TwinError
from p5_acquire import Acquisition, SUCCESS, BUSY
from p5_io import write_json, read_json
import p5_judge
import run_p4
import afm_client as _afm


def _patient_lines(self, after=0, channels=None, follow=True, _orig=_afm.Run.lines):
    """Run.lines that waits out the twin's '400: This run has no image lines' answer, which comes
    while a slow first line (AC55, low rates) is still being computed. The organisers' client file is
    unchanged; only this wrapper retries, and only while the run is still queued or running."""
    n = after
    deadline = time.monotonic() + 1800
    while True:
        try:
            for line in _orig(self, after=n, channels=channels, follow=follow):
                n = line.number + 1
                yield line
            return
        except TwinError as exc:
            if 'no image lines' not in str(exc) or time.monotonic() > deadline:
                raise
            if self.status not in ('queued', 'running'):
                raise
            time.sleep(3.0)


_afm.Run.lines = _patient_lines


def server_url():
    url = os.environ.get('AFM_TWIN_URL', 'https://smartafm.com').strip().rstrip('/')
    parsed = urlsplit(url)
    if (not parsed.hostname or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment or parsed.path.endswith('/mcp')
            or (parsed.scheme != 'https' and not (parsed.scheme == 'http' and parsed.hostname in {'localhost', '127.0.0.1', '::1'}))):
        raise ValueError('Expected an HTTPS twin base URL or a loopback server')
    return url


P1_TIP_SPEED = 2.0e-6     # m/s, problem 1 only (see run13)
P1_LIMIT_NN = 7.0         # problem 1 estimated-force setting (scored cap: 10 nN)


def api_key():
    return (os.environ.get('AFM_TWIN_KEY') or os.environ.get('AFM_KEY') or '').strip()


# ---------------------------------------------------------------- package checks
def verify():
    manifest = ROOT / 'manifest.json'
    if manifest.exists():
        for name, digest in read_json(manifest).items():
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
                raise ValueError('Package integrity check failed for ' + name)
    cfg = read_json(ROOT / 'candidates.json')
    if (cfg['p1']['controller'], cfg['p1']['limit_nN'], cfg['p3']['controller'], cfg['p3']['limit_nN']) != ('ppo:R1:s1', 8, 'fixed+reflex@10', 10):
        raise ValueError('Unexpected candidate selection')
    if not gp.load_hyper() or len(gp.load_data()) != 320 or gp.CFG['confirm_lines'] != 8:
        raise ValueError('Incomplete P2 configuration')
    if 'curve' not in read_json(LIB / 'calibration.json'):
        raise ValueError('Incomplete P5 calibration')
    return cfg


def route(cfg, task, k):
    row = cfg['p' + str(task)]
    ctrl.A0_NM = (5., 30.)
    ctrl.set_policy_interface(1, 'full')
    rule = ctrl.fixed_rule(task, k >= ctrl.STIFF_K, ctrl.SOFT_K <= k < ctrl.STIFF_K, k < ctrl.SOFT_K)
    if rule:
        return ctrl.HoldPolicy(), rule[0], 'fixed + reflex (probe override)', rule[1]
    if task == 1:
        actor = ctrl.NumpyActor(read_json(LIB / 'p1_actor.json'))
        return actor, dict(row['start']), row['controller'], None
    return ctrl.HoldPolicy(), dict(row['start']), row['controller'], None


def selfcheck(cfg):
    for task in (1, 3):
        for k in (3.43, 26., 85.):
            policy, start, name, _ = route(cfg, task, k)
            act = policy(np.zeros(len(ctrl.obs_names())))
            if not np.isfinite(act).all() or len(act) != len(ctrl.action_names()):
                raise ValueError('Policy interface mismatch')
            print('P%d  k=%g N/m  %s  %g nN  %s' % (task, k, name, cfg[f'p{task}']['limit_nN'], start))
    print('P2  GP + recovery, 8 confirmation lines.')
    print('P4  gain tuner, risk margin', run_p4.RISK_MARGIN['normal'])
    print('P5  judge-ready ladder + calibrated curve (AC240), prior radius', p5_judge.PRIOR_RADIUS_NM, 'nm')
    print('Offline package checks passed. No connection or scan.')


# ---------------------------------------------------------------- assignment check
def inspect(twin, task):
    """Read-only check of the assigned twin. P4 and P5 read only the scan and tune groups."""
    Acquisition(twin).idle()
    st = twin.settings()
    scan = st['scan']
    if scan.get('mode') != 'AC Mode':
        raise ValueError('An assigned AC Mode scan is required')
    for n in ['points', 'lines', 'scan_size']:
        if not math.isfinite(float(scan[n])) or float(scan[n]) <= 0:
            raise ValueError('Invalid scan geometry')
    if task in (4, 5):
        return {'scan': scan, 'tune': st.get('tune', {})}
    pa = st['params']
    if not pa.get('probe') or pa['probe'] not in gp.PROBES:
        raise ValueError('Unrecognized probe')
    if task in (1, 3):
        for field in ['k', 'f0', 'Q']:
            if not math.isfinite(float(pa[field])) or float(pa[field]) <= 0:
                raise ValueError('Missing calibrated probe information')
    return st


class Session:
    """Allow acquisitions only on the selected assignment. Track only runs we create."""

    def __init__(self, twin, st, folder):
        self.raw = twin
        self.folder = folder
        self.created = []
        self.original = self.identity(st)

    @staticmethod
    def identity(st):
        return tuple(st[g].get(k) for g, keys in [('params', ['profile', 'probe', 'k']),
                                                   ('scan', ['mode', 'points', 'scan_size', 'aspect', 'scan_angle'])] for k in keys)

    def settings(self):
        st = self.raw.settings()
        if self.identity(st) != self.original:
            raise RuntimeError('Assignment or geometry changed')
        return st

    def runs(self):
        return self.raw.runs()

    def schema(self):
        return self.raw.schema()

    def change(self, method, **kw):
        Acquisition(self.raw).idle()
        self.settings()
        if 'params' in kw:
            raise ValueError('Sample and probe changes disabled')
        return method(**kw)

    def set(self, **kw):
        return self.change(self.raw.set, **kw)

    def tune(self, **kw):
        return self.change(self.raw.tune, **kw)

    def acquire(self, method, **kw):
        run = self.change(method, **kw)
        self.created.append(run)
        write_json(self.folder / 'runs.json', [r.id for r in self.created])
        return run

    def image(self, **kw):
        return self.acquire(self.raw.image, **kw)

    def force_curve(self, **kw):
        return self.acquire(self.raw.force_curve, **kw)


# ---------------------------------------------------------------- P1 / P3
def run13(twin, task, cfg, st, lines, folder):
    sc, pa = st['scan'], st['params']
    if float(sc.get('phase_offset', 0) or 0) != 0:
        # The force estimate and the twin's attractive flag were calibrated at zero phase offset.
        print('Setting phase offset to 0 (was %.3g deg)' % float(sc['phase_offset']))
        twin.set(scan={'phase_offset': 0.0})
    points = int(sc['points'])
    pol, start, used, override = route(cfg, task, float(pa['k']))
    held = ctrl.hold_gain_for(task, float(pa['k']))      # twin gain held in time for this lever and problem, or None
    if held:
        print('Integral gain held at %.4g (twin units) at every scan rate' % held)
    limit = cfg[f'p{task}']['limit_nN']
    if task == 1:
        # Twin 17 Dec (AC160, TipCheck, 2 um, slow scan): one mid-line pixel reached 10.3 nN at the 8 nN
        # estimated-force setting (the estimate under-reads on AC160). AC240 P1 peaks were 2-4 nN, so 7 nN
        # costs nothing there and gives the cap more margin.
        limit = min(limit, P1_LIMIT_NN)
    meta = dict(problem=task, selected=cfg[f'p{task}']['controller'], used=used, override=override,
                start=start, operating_limit_nN=limit, force_source='estimated', lines_requested=lines,
                held_twin_gain=held)
    write_json(folder / 'controller.json', meta)
    print('Running', used, 'on', pa['probe'], 'at', limit, 'nN estimated-force setting')
    be = ctrl.TwinBackend(twin=twin, points=points, frame_lines=lines, model_channels=False)
    tune = be.tune()
    if not be.drive_per_V or not 0 < be.drive_per_V < math.inf:
        raise ValueError('Invalid drive calibration')
    f0 = tune['f0_Hz'] if np.isfinite(tune['f0_Hz']) else float(pa['f0'])
    q = tune['Q'] if np.isfinite(tune['Q']) else float(pa['Q'])
    if min(f0, q) <= 0:
        raise ValueError('Invalid tune')
    gain = ctrl.TWIN_CRITICAL_GAIN.get(pa['probe'], ctrl.DEFAULT_CRIT_GAIN)
    inst = ctrl.Instrument(ki_crit=gain * ctrl.KI_PER_TWIN_GAIN, rate_max=ctrl.rate_max(f0, q, points),
                           quiet_ringing_nm=ctrl.QUIET_RINGING_NM, scan_size_m=float(sc['scan_size']))
    if task == 1:
        # Twin 17 Dec (AC160, TipCheck, 2 um, same force): Height-vs-Truth error 14.0 / 9.1 / 6.7 nm at
        # 1 / 0.5 / 0.25 Hz (tip 4 / 2 / 1 um/s); at 200 nm (0.4 um/s) the rate made no difference.
        # P1 is not scored on time, so cap the tip at P1_TIP_SPEED. The twin integral gain is kept (gain
        # per pixel scaled up), and the image stays under ~50 min of scan time (the account allows 60).
        orig = ctrl.rate_for_tip_speed
        ctrl.rate_for_tip_speed = lambda s, v_max=P1_TIP_SPEED, _o=orig: _o(s, v_max)
        slow = max(ctrl.RATE[0], lines / 3000.0, min(start['rate'], inst.rate_hi))
        if slow < start['rate']:
            gpp = start.get('gain_per_pixel', ctrl.START['gain_per_pixel']) * start['rate'] / slow
            print('P1: rate %.2f Hz -> %.2f Hz (tip-speed cap %.1f um/s), twin gain kept' % (start['rate'], slow, P1_TIP_SPEED * 1e6))
            start = dict(start, rate=float(slow), gain_per_pixel=float(gpp))
            meta['start'] = start
    if task == 1 and ctrl.SOFT_K <= float(pa['k']) < ctrl.STIFF_K:
        # Twin 17 Dec (AC160, TipCheck 2 um, 3 nm): the regime reflex stepped the setpoint 0.85 -> 0.95 on every
        # line (13.9 nm error; 10.7 nm held at 0.85). P1 is not scored on regime, and at 3 nm the repulsive taps
        # peaked at 5.7 nN, so the regime reflex is off on this route; the force reflex still guards the cap.
        ctrl.REGIME_FLIPS = 10 ** 9
        print('P1: regime reflex off (AC160 class, 3 nm)')
    if task == 3 and float(pa['k']) < ctrl.STIFF_K and inst.rate_hi > start['rate']:
        # Twin 17 Dec (AC240, lamellar, 1 um): 4 Hz cost 3 % in Height-vs-Truth error against 2 Hz, so
        # P3 starts at the physical cap (cantilever time and the 6.2 um/s tip-speed rule), not at 2 Hz.
        print('P3: start rate %.2f Hz -> %.2f Hz (tip-speed / cantilever cap)' % (start['rate'], inst.rate_hi))
        start = dict(start, rate=float(inst.rate_hi))
        meta['start'] = start
    units = ctrl.OursUnits(be, ctrl.KI_PER_TWIN_GAIN)
    loop = ctrl.LineLoop(task, limit, inst, lines, start, score_limit_nN=10., crash_feedback=False)
    t0 = time.monotonic()
    obs = loop.begin(units)
    ring = ctrl.ringing_metric(loop.settle_out['amp_error_nm'])
    if np.isfinite(ring):
        inst.quiet_ringing_nm = max(ctrl.QUIET_RINGING_NM, float(ring))
    records = []
    heights = [loop.settle_out]
    for _ in range(lines - 1):
        action = pol(obs)
        if not np.isfinite(action).all():
            raise ValueError('Nonfinite controller action')
        obs, _, rec, out, _ = loop.step(units, action)
        records.append(rec)
        heights.append(out)
    run = be.run
    if run.status in BUSY:
        try:
            run.next(scan={})
        except TwinError:
            if run.status not in SUCCESS:
                raise
    end = run.wait()
    if end['status'] not in SUCCESS or be.lines_used != lines or int(end.get('lines_done', lines)) != lines:
        raise RuntimeError('Incomplete frame')
    heights.sort(key=lambda row: row['row'])
    if [row['row'] for row in heights] != list(range(lines)):
        raise RuntimeError('Missing or duplicate image rows')
    aspect = [float(x) for x in str(sc['aspect']).split(':')]
    width = float(sc['scan_size'])
    np.savez_compressed(folder / 'height.npz', height_m=np.array([h['height_trace_nm'] for h in heights]) * 1e-9,
                        retrace_m=np.array([h['height_retrace_nm'] for h in heights]) * 1e-9,
                        dx_m=width / points, dy_m=width * aspect[1] / aspect[0] / lines)
    summary = dict(meta, status='completed', run_id=run.id, lines_received=len(heights), invols_m_per_V=be.invols,
                   wall_image_s=time.monotonic() - t0, estimated_peak_nN=float(max(max(h['fmax_est_nN']) for h in heights)),
                   phase_below_90_fraction=float(np.mean([h['phase_deg'] < 90 for h in heights])), line_records=records)
    return summary, 0


# ---------------------------------------------------------------- P4
def run4(raw, lines, folder):
    run, metrics, trace_log = run_p4.run_self_tuning_scan(raw, lines=lines, auto_tune='auto', risk='normal')
    summary = dict((metrics or {}).get('p4_summary', {}))
    write_json(folder / 'p4_lines.json', clean(trace_log))
    return dict(problem=4, status='completed', run_id=run.id, metrics=clean(metrics), **clean(summary)), 0


# ---------------------------------------------------------------- P5
def run5(raw, folder, take_curve=True, max_images=3):
    res = p5_judge.judge(raw, folder / 'p5', take_curve=take_curve, max_images=max_images)
    print('Tip shape / radius (nm) / half-angle (deg):', res.get('shape'), res.get('radius_nm'), res.get('half_angle_deg'))
    return res, 0


# ---------------------------------------------------------------- dispatch
def execute(raw, task, cfg, folder, lines=None, take_curve=True, max_images=3):
    st = inspect(raw, task)
    count = int(st['scan']['lines']) if lines is None else lines
    if task != 5 and not 8 <= count <= 512:
        raise ValueError('Expected 8 to 512 lines')
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / 'initial.json', {'problem': task, 'scan': st['scan']})
    twin = Session(raw, st, folder) if task in (1, 2, 3) else None
    try:
        if task in (1, 3):
            result, rc = run13(twin, task, cfg, st, count, folder)
        elif task == 2:
            gp.CFG['blind'] = True
            gp.OUT = str(folder)
            result = gp.cmd_run(twin, SimpleNamespace(lines=count, check_force=False, clean=False, learn=False))
            rc = 2 if result['status'] == 'no_confirmed_setting' else 0
            if not rc and (result['image_lines'] != count or twin.created[-1].status not in SUCCESS):
                raise RuntimeError('P2 final image incomplete')
        elif task == 4:
            result, rc = run4(raw, count if lines is not None else None, folder)
        else:
            result, rc = run5(raw, folder, take_curve, max_images)
        write_json(folder / 'result.json', clean(result))
        print('Result:', result.get('status'), folder / 'result.json')
        return rc
    except BaseException as exc:
        if twin is not None and twin.created:
            last = twin.created[-1]
            try:
                if last.status in BUSY:
                    last.stop()
            except Exception:
                print('Check own unfinished run', last.id, file=sys.stderr)
        write_json(folder / 'failure.json', dict(error=type(exc).__name__, message=str(exc)[:500],
                                                 run_ids=[r.id for r in (twin.created if twin else [])]))
        raise


def clean(x):
    if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)): return [clean(v) for v in x]
    if isinstance(x, np.generic): return clean(x.item())
    if isinstance(x, float) and not math.isfinite(x): return None
    if isinstance(x, Path): return str(x)
    return x


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--problem', type=int, choices=[1, 2, 3, 4, 5])
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='offline check (default)')
    mode.add_argument('--status', action='store_true', help='read-only twin readiness')
    mode.add_argument('--live', action='store_true', help='run on the assigned twin')
    p.add_argument('--lines', type=int, help='P1-P4 frame line count (default: the assigned size)')
    p.add_argument('--out', type=Path, help='new output folder')
    p.add_argument('--no-curve', action='store_true', help='P5: images only, no AC approach curve')
    p.add_argument('--max-images', type=int, default=3, choices=(1, 2, 3), help='P5 image cap')
    a = p.parse_args()
    cfg = verify()
    if a.lines is not None and (not a.live or a.problem not in (1, 2, 3, 4) or not 8 <= a.lines <= 512):
        p.error('--lines requires a live P1-P4 scan with 8 to 512 lines')
    if not (a.live or a.status):
        selfcheck(cfg)
        return 0
    if not a.problem:
        p.error('Choose a problem')
    key = api_key()
    if not key:
        p.error('Set AFM_TWIN_KEY privately in your environment')
    twin = Twin(server_url(), key=key)
    if a.status:
        st = inspect(twin, a.problem)
        print('Idle.', 'scan:', st['scan'])
        if a.problem in (1, 3):
            print('Effective route:', route(cfg, a.problem, float(st['params']['k']))[2:])
        return 0
    folder = a.out or Path('runs') / datetime.now(timezone.utc).strftime(f'P{a.problem}_%Y%m%dT%H%M%S%fZ')
    return execute(twin, a.problem, cfg, folder, a.lines, not a.no_curve, a.max_images)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        if os.environ.get('EUREKA_DEBUG'):
            import traceback; traceback.print_exc()
        print('Eureka AFM stopped:', type(exc).__name__, str(exc).replace(api_key() or '\x00', '[redacted]'), file=sys.stderr)
        sys.exit(1)
