"""Offline checks for p2_bandit.py.  Run:  python test_p2_bandit.py   (needs no key and no internet)"""
import os, shutil, sys, tempfile, time
from unittest.mock import patch
import numpy as np
import p2_bandit as B
from p2_fake_twin import FakeTwin, load_surfaces, NMV
from afm_client import Line

B.log = lambda *a: None
TASKS = list(load_surfaces())
NAMES = []


def check(f):
    NAMES.append(f)
    return f


def make_line(phase, force, amp_nm=30.0, n=200, first=None):
    F = np.full(n, float(force)); F0 = F.copy()
    if first is not None:
        F0[0] = first
    d = dict(Phase=dict(Trace=[phase] * n, Retrace=[phase] * n), MaxForce=dict(Trace=list(F0 * 1e-9), Retrace=list(F * 1e-9)),
             MinForce=dict(Trace=[-3e-9] * n, Retrace=[-3e-9] * n), Amplitude=dict(Trace=[amp_nm * 1e-9] * n, Retrace=[amp_nm * 1e-9] * n),
             Height=dict(Trace=[1e-9] * n, Retrace=[1e-9] * n))
    return Line(dict(number=0, line=0, setpoint=5e-9, data=d), {})


@check
def hovering_is_not_repulsive():
    """Phase 84 deg but no force: the trap in the saved 18:01 image. It must not count, and must score badly."""
    hover = B.line_features(make_line(84.0, 0.0), 0.55, 54.5)
    real = B.line_features(make_line(60.0, 200.0), 0.55, 54.5)
    assert hover["rep"] == 0 and not B.is_good(hover) and B.is_good(real) and B.reward(real) > B.reward(hover)


@check
def less_force_is_better_once_repulsive():
    a, b = (B.line_features(make_line(60.0, f), 0.55, 54.5) for f in (60.0, 190.0))
    assert B.reward(a) > B.reward(b)


@check
def spike_from_changing_settings_is_ignored_in_the_search_but_counted_in_the_result():
    l = make_line(60.0, 58.0, first=240.0)
    assert B.line_features(l, 0.55, 54.5)["max_nN"] < 60 and B.line_features(l, 0.55, 54.5, skip=0.0)["max_nN"] > 239


@check
def feedback_error_uses_the_setpoint_in_use():
    """The line says 'setpoint 5 nm' (the old one). Our error must ignore that."""
    assert B.line_features(make_line(60.0, 58.0, amp_nm=30.0), 30.0 / 54.5, 54.5)["err_nm"] < 1e-6


@check
def every_probe_gets_tuned_on_resonance_and_stays_in_range():
    for probe, task in TASKS:
        tw = FakeTwin(task=(probe, task)); mic = B.Microscope(tw); mic.tune()
        assert tw.tuned_at == 0.0 and abs(mic.vpd - 10) < 1e-9
        for tap, r in B.Bandit(probe, [], None, mic.nm_per_V, mic.vpd).grid:
            v = mic.volts(tap, r)
            assert 0.01 <= v["setpoint_ac"] <= 5 and 0.001 <= v["drive_amp"] <= 2


@check
def works_whether_or_not_the_server_waits_after_the_last_line():
    for waits in (False, True):
        tw = FakeTwin(task=TASKS[0], waits_after_last=waits); mic = B.Microscope(tw); mic.tune()
        s, b, used, runs = B.find_setting(mic, B.load_data(), B.load_hyper())
        run, rows, res = B.final_image(mic, b, s, 12)
        assert len(rows) == 12 and res["repulsive_share"] > 99 and res["setting_changes"] == 0
        assert all(r["status"] != "running" for r in tw.store.values())


@check
def a_setting_that_fails_a_fresh_landing_is_not_used():
    held = []
    for i, (probe, task) in enumerate(TASKS):
        tw = FakeTwin(task=(probe, task), fresh_loss=8.0, seed=i); mic = B.Microscope(tw); mic.tune()
        s, *_ = B.find_setting(mic, B.load_data(), B.load_hyper())
        held.append(s is not None and s["confirm_passed"] and tw.surface()(s["tap_nm"], s["ratio"])[0] >= 7.0)
    assert np.mean(held) >= 0.8, held


@check
def the_final_image_recovers_if_repulsive_mode_is_lost():
    tw = FakeTwin(task=("AC240", "AC240|sinusoidal")); mic = B.Microscope(tw); mic.tune()
    b = B.Bandit("AC240", B.load_data(), None, mic.nm_per_V, mic.vpd)
    # Start from a real confirmation on a benign region, then encounter a harder region.
    with patch.object(tw, "surface", return_value=lambda tap, ratio: (12.0, 100.0, 40.0)):
        landing, report = B.confirm_landing(mic, 45.0, 0.4)
    assert report["passed"]
    b.confirmations.append(report)
    run, rows, res = B.final_image(mic, b, dict(tap_nm=45.0, ratio=0.4, confirm_run_id=landing.id), 20)
    assert rows[0]["rep"] < 50 and rows[-1]["rep"] > 99 and 1 <= res["setting_changes"] <= 5


@check
def collecting_survives_dropped_connections_and_puts_settings_back():
    tw = FakeTwin(seed=3, drop_every=97)
    before = {k: dict(v) for k, v in tw.cfg.items()}
    try:
        B.main_twin = tw
        B.cmd_collect(tw, B.argparse.Namespace(tasks=9, budget=8, probes="AC240,AC160,AC55", clean=False, seed=5, fake=True))
    except ConnectionError:
        tw.drop_every = 0                            # the drop hit the last clean-up call itself
        return
    for k in B.SAMPLE_KEYS + ["probe", "k", "Q"]:
        assert tw.cfg["params"][k] == before["params"][k], k
    assert tw.cfg["scan"]["setpoint_ac"] == before["scan"]["setpoint_ac"]


@check
def new_samples_are_added_to_the_data_and_used():
    n = len({r["task"] for r in B.load_data()})
    tw = FakeTwin(seed=1)
    B.cmd_collect(tw, B.argparse.Namespace(tasks=3, budget=8, probes="AC240,AC160,AC55", clean=True, seed=6, fake=True))
    rows = B.load_data()
    assert len({r["task"] for r in rows}) == n + 3 and not tw.store


@check
def negative_force_is_punished_more_than_a_lost_pixel():
    """Two lines lose the same pixels. On one of them the lost pixels pull (negative MaxForce): it must score worse."""
    def line(lost_force):
        l = make_line(60.0, 100.0)
        for d in ("Trace", "Retrace"):
            l.data["Phase"][d][:20] = 120.0
            l.data["MaxForce"][d][:20] = lost_force * 1e-9
        return B.line_features(l, 30.0 / 54.5, 54.5, skip=0.0)
    pushes, pulls, holds = line(40.0), line(-5.0), B.line_features(make_line(60.0, 300.0), 30.0 / 54.5, 54.5)
    assert pushes["rep"] == pulls["rep"] == 90 and pushes["neg"] == 0 and pulls["neg"] == 10
    assert B.reward(pulls) < B.reward(pushes) < B.reward(holds) and B.loss(pulls) == 4 * B.loss(pushes)


@check
def when_nothing_holds_it_returns_no_setting():
    hard = [k for k in TASKS if not any(g[0] >= 1.0 and g[1] >= 99.9 for g in
                                        (load_surfaces()[k](t, r) for t, r in B.Bandit(k[0], [], None).grid))]
    assert hard, "the data holds no sample on which nothing holds"
    B.CFG["blind"] = True
    try:
        tw = JudgedTwin(task=hard[0], seed=1); mic = B.Microscope(tw); mic.tune()
        s, b, used, runs = B.find_setting(mic, B.load_data(), B.load_hyper())
        assert s is None and used > 0 and len(runs) == len(tw.store)
        assert not any(r["passed"] for r in b.confirmations)
    finally:
        B.CFG["blind"] = False


class JudgedTwin(FakeTwin):
    """As when judged: MaxForce and MinForce cannot be read. Asking for them in a scan line is an error here; asking
    for a whole MaxForce image is refused as a server would refuse it, and noted in `asked`."""
    asked = []

    def _call(self, method, path, json=None, params=None, timeout=None, raw=False):
        if path.endswith("/image") and (params or {}).get("channel") in ("MaxForce", "MinForce"):
            JudgedTwin.asked.append(params["channel"])
            raise B.sys.modules["afm_client"].TwinError("403: this channel is not available")
        if path.endswith("/lines"):
            asked = [c for c in params["channels"].split(",") if c]
            assert asked and not {"MaxForce", "MinForce"} & set(asked), f"a judged controller asked for {asked}"
        r = super()._call(method, path, json, params, timeout, raw)
        if path.endswith("/lines"):
            r = dict(r, items=[dict(d, data={c: v for c, v in d["data"].items() if c in asked}) for d in r["items"]])
        return r


@check
def without_maxforce_a_hovering_tip_is_still_not_repulsive():
    """Only Phase, Amplitude and Height: a tip swinging at its free amplitude does not tap, whatever the phase."""
    def line(amp_nm):
        l = make_line(84.0, 0.0, amp_nm=amp_nm)
        del l.data["MaxForce"], l.data["MinForce"]
        return B.line_features(l, 30.0 / 54.5, 54.5, tap_nm=80.0, blind=True)
    hover, taps = line(80.0), line(30.0)
    assert hover["rep"] == 0 and taps["rep"] == 100 and "peak_nN" not in taps and not B.is_good(hover) and B.is_good(taps)


@check
def a_judged_run_never_reads_maxforce_and_still_finds_a_setting_that_holds():
    B.CFG["blind"] = True
    try:
        held, ratio = [], []
        for i, (probe, task) in enumerate(TASKS[::3]):
            tw = JudgedTwin(task=(probe, task), seed=i); mic = B.Microscope(tw); mic.tune()
            s, b, used, runs = B.find_setting(mic, B.load_data(), B.load_hyper())
            can = [g[2] for g in (tw.surface()(t, r) for t, r in b.grid) if g[0] >= 1.0 and g[1] >= 99.9]
            if s is None:
                if can:                         # a rejected feasible case still counts against success
                    held.append(False)
                    ratio.append(np.nan)
                continue
            run, rows, res = B.final_image(mic, b, s, 12)
            assert "max_force_nN" not in res and B.true_result(run) is None
            m, rep, peak = tw.surface()(s["tap_nm"], s["ratio"])
            held.append(rep >= 99.9 and res["repulsive_share"] >= 99.9)
            if not can:                                  # nothing holds on this sample at all (deep steps on AC55)
                held.pop()
                continue
            ratio.append(peak / min(can) if held[-1] else np.nan)
        assert np.mean(held) >= 0.8, held
        assert np.nanmedian(ratio) < 1.5, ratio          # the predicted-force choice is not far above the best there is
    finally:
        B.CFG["blind"] = False


@check
def the_run_command_asks_for_no_maxforce_unless_told_to():
    """The whole `run` command, as a judge would start it, on a twin that fails if MaxForce is asked for."""
    import p2_fake_twin
    # Keep every fake file in a new temporary directory, away from saved practice runs.
    with tempfile.TemporaryDirectory() as folder, patch.object(p2_fake_twin, "FakeTwin", JudgedTwin), \
            patch.multiple(B, HERE=folder, DATA=B.DATA, MODEL=B.MODEL, OUT=B.OUT), patch.dict(B.CFG):
        JudgedTwin.asked.clear()
        res = B.main(["run", "--fake", "--lines", "12"])
        assert res["status"] == "imaged" and res["setting"]["confirm_passed"]
        assert res["reads"] == "Height, Amplitude, Phase" and not any(k.startswith("true_") for k in res["result"])
        assert not JudgedTwin.asked, "run asked for MaxForce without --check-force"
        res = B.main(["run", "--fake", "--lines", "12", "--check-force"])     # told to: it asks, is refused, and goes on
        assert JudgedTwin.asked and res["result"]["true_result"] == "MaxForce could not be read"


if __name__ == "__main__":
    real, bad = B.DATA, 0
    before = open(real, "rb").read()
    for f in NAMES:                                  # every check works on a copy of the data, never on the real file
        with tempfile.TemporaryDirectory() as d:
            B.DATA = shutil.copy(real, os.path.join(d, "data.csv"))
            t = time.time()
            try:
                f(); ok = "ok  "
            except Exception as e:
                ok, bad = "FAIL", bad + 1
                print(f"     {type(e).__name__}: {e}")
            print(ok, f.__name__.replace("_", " "), f"({time.time() - t:.1f} s)")
    B.DATA = real
    if open(real, "rb").read() != before:
        bad += 1
        print("FAIL the real training data was changed by the checks")
    print("all passed" if not bad else f"{bad} failed")
    sys.exit(bool(bad))
