"""Short synthetic P2 tests. Only NumPy and the controller are required.

Run with python test_p2_confirmation.py. No web client or training files are loaded.
"""
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import p2_bandit as B


TESTS = []


def check(test):
    TESTS.append(test)
    return test


class LandingTwin:
    """In-memory line source for the controller's fresh landing and short final image."""
    def __init__(self, defect=None):
        self.defect, self.store = defect, {}

    def settings(self):
        return dict(params=dict(probe="AC240"), scan=dict(points=256, drive_amp=0.1))

    def set(self, **kw):
        pass

    def tune(self, **kw):
        pass

    def image(self, hold, lines, setpoint_ac, **kw):
        assert 8 <= lines <= 12
        run = {"lines": lines, "status": "done"}
        key = str(len(self.store) + 1)
        self.store[key] = run

        def stream(channels):
            assert channels == ["Height", "Amplitude", "Phase"]
            for i in range(lines):
                values = {"Phase": 70.0, "Height": 0.0, "Amplitude": setpoint_ac * 54.5e-9}
                data = {name: {d: np.full(256, value) for d in ("Trace", "Retrace")}
                        for name, value in values.items()}
                item = dict(number=i, line=lines-1-i, data=data)
                if not hold and self.defect:
                    self.defect(run, item)
                yield SimpleNamespace(**item)
                if run.get("early"):
                    break
        return SimpleNamespace(id=key, lines=stream, status="done", wait=lambda: run, next=lambda: None)


def landing(defect=None):
    twin = LandingTwin(defect)
    mic = B.Microscope(twin)
    mic.tune()
    with patch.dict(B.CFG, blind=True):
        _, report = B.confirm_landing(mic, 80.0, 0.3)
    return report


@check
def confirmation_catches_one_lost_pixel_in_either_direction_including_the_trace_start():
    good = landing()
    assert good["passed"] and good["lines"] == 8 and good["worst_line_repulsive"] == 100
    for direction, point in (("Trace", 0), ("Trace", 5), ("Retrace", 0), ("Retrace", -1)):
        def defect(run, item):
            if item["number"] == 1:
                item["data"]["Phase"][direction][point] = 110.0
        report = landing(defect)
        assert not report["passed"] and report["failed_lines"] == [1], report
        assert 99 < report["repulsive_share"] < 100   # the former near miss


@check
def confirmation_requires_the_phase_margin_on_the_landing_line():
    def defect(run, item):
        if item["number"] == 0:
            item["data"]["Phase"]["Trace"][:12] = [89.5] * 12
    report = landing(defect)
    assert report["landing_line_repulsive"] == 100 and report["worst_phase99"] == 89.5
    assert not report["passed"] and report["failed_lines"] == [0]


@check
def confirmation_rejects_missing_pixels_duplicate_lines_and_partial_runs():
    def invalid(run, item):
        item["data"]["Amplitude"]["Retrace"][0] = None
    def short(run, item):
        item["data"]["Phase"]["Trace"] = item["data"]["Phase"]["Trace"][:-1]
    def duplicate(run, item):
        item["line"] = 2
    def incomplete(run, item):
        if item["number"] == 6:
            run["early"] = True
    def stopped(run, item):
        if item["number"] == 7:
            run["status"] = "stopped"
    for defect in (invalid, short, duplicate, incomplete, stopped):
        report = landing(defect)
        assert not report["passed"] and report["reason"], report


@check
def final_image_does_not_accept_missing_or_changed_confirmation():
    tw = LandingTwin()
    mic = B.Microscope(tw)
    b = B.Bandit(mic.probe, [], blind=True)
    with patch.dict(B.CFG, blind=True):
        mic.tune()
        run, report = B.confirm_landing(mic, 80.0, 0.3)
        b.confirmations.append(report)
        for setting in [None, dict(tap_nm=80, ratio=0.3, unconfirmed=True),
                        dict(tap_nm=81, ratio=0.3, confirm_run_id=run.id),
                        dict(tap_nm=80, ratio=0.4, confirm_run_id=run.id)]:
            try:
                B.final_image(mic, b, setting, 12)
            except ValueError:
                continue
            raise AssertionError("unverified setting started a final scan")
    assert list(tw.store) == [run.id]


def command(tw, qualifies=True):
    """Supply controlled search observations. Exercise the real selection and imaging gates."""
    def search(mic, b, budget):
        b.observe(80.0, 0.3, dict(rep=100.0 if qualifies else 90.0, phase99=70.0))
        return 1, SimpleNamespace(id="search")
    args = B.argparse.Namespace(lines=12, clean=False, check_force=False, learn=False)
    with patch.object(B, "load_data", return_value=[]), patch.object(B, "load_hyper", return_value={}), \
            patch.object(B, "search", side_effect=search), patch.dict(B.CFG, blind=True), \
            patch.object(B, "save_json", return_value="in memory") as save, patch.object(B, "log"):
        result = B.cmd_run(tw, args)
        save.assert_called_once()
        assert json.loads(json.dumps(save.call_args.args[1], allow_nan=False))["status"] == result["status"]
        return result


@check
def repeated_near_misses_save_a_failure_and_skip_the_requested_image():
    def defect(run, item):
        if item["number"] == 1:
            item["data"]["Phase"]["Trace"][5] = 110.0
    tw = LandingTwin(defect)
    result = command(tw)
    assert result["status"] == "no_confirmed_setting" and result["setting"] is None
    assert result["image_lines"] == 0 and result["run_id"] is None
    assert result["confirmations"] and all(r["failed_lines"] == [1] for r in result["confirmations"])
    assert all(run["lines"] == 8 for run in tw.store.values())


@check
def no_candidate_skips_both_confirmation_and_imaging():
    tw = LandingTwin()
    result = command(tw, qualifies=False)
    assert result["status"] == "no_confirmed_setting" and not tw.store


@check
def passed_landing_starts_exactly_one_short_image():
    tw = LandingTwin()
    result = command(tw)
    assert [run["lines"] for run in tw.store.values()] == [8, 12]
    assert result["status"] == "imaged" and result["image_lines"] == 12
    assert result["setting"]["confirm_passed"] and result["result"]["repulsive_share"] == 100


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable assertions")
    for test in TESTS:
        test()
        print("PASS", test.__name__)
    print(len(TESTS), "short confirmation tests passed")


