"""Exercise all five challenges offline. No credentials or hardware required."""
import contextlib
import io
import json
import math
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
SHARED = ROOT / "challenges_1_to_3"
sys.path.insert(0, str(SHARED))
sys.path.insert(0, str(SHARED / "p2"))
import afm31_v61 as arc
from p2_fake_twin import FakeTwin


class OfflineTwin(FakeTwin):
    """Supply calibration and metrics missing from the P2 test double."""

    def force_curve(self, **kwargs):
        return {"Amplitude": [54.5e-9] * 64}

    def image(self, **kwargs):
        run = super().image(**kwargs)
        original = run.lines

        def lines(channels):
            assert set(channels) == {"Height", "Amplitude", "Phase"}
            return original(channels=channels)

        run.lines = lines
        run.metrics = lambda: {}
        return run


def scan(problem, tmp):
    out = tmp / f"p{problem}.json"
    args = ["--out", str(out)]
    if problem == 4:
        script = ROOT / "challenge_4" / "run_p4.py"
        execute = lambda: runpy.run_path(str(script), run_name="__main__")
    else:
        script = SHARED / "afm31_v61.py"
        args = ["run", "--problem", str(problem)] + args
        execute = arc._cli
    twin = OfflineTwin()
    with patch.object(arc, "connect", return_value=twin), patch.object(sys, "argv", [str(script), *args]):
        with contextlib.redirect_stdout(io.StringIO()):
            execute()
    result = json.loads(out.read_text())
    if problem == 4:
        assert len(result["lines"]) == 64 and math.isfinite(result["final_gain"])
    else:
        assert result["problem"] == problem and result["force_source"].startswith("ESTIMATE")
        assert result["score_limit_nN"] == 10
        assert result["operating_limit_nN"] == (8 if problem == 1 else 10)
        if problem == 1:
            assert "PPO R1 seed 1" in result["tuner"]
            assert result["start"] == {"setpoint": 0.6, "A0_nm": 20, "rate": 1}
        else:
            assert "fixed grid settings" in result["tuner"] and "reflexes" in result["tuner"]
            assert result["start"] == {"setpoint": 0.85, "A0_nm": 20, "rate": 2}
        print(result["tuner"])
        assert len(result["line_records"]) == result["lines"] - 1 == 23
    print(f"P{problem} passed (synthetic scan)")


def recovery(tmp):
    # The P2 fake writes its own data files. Keep them out of the checkout.
    folder = shutil.copytree(SHARED / "p2", tmp / "p2", ignore=shutil.ignore_patterns(
        "__pycache__", "p2_results", "p2_fake_data.csv", "p2_fake_model.json", "p2_fake_results"))

    subprocess.run([sys.executable, str(folder / "p2_bandit.py"), "run", "--fake", "--lines", "12"],
                   check=True, stdout=subprocess.DEVNULL)
    report, = (folder / "p2_fake_results").glob("*.json")
    result = json.loads(report.read_text(encoding="utf-8"))
    assert result["status"] == "imaged" and result["image_lines"] == 12
    print("P2 passed (offline recovery controller)")


def replay():
    sample = json.loads((ROOT / "challenge_4/results/p4_twin.json").read_text())
    start, critical = arc.p4_gains(sample["probe"], 30)
    tuner = arc.GainTuner(start, g_min=0.05, g_max=100, g_crit=critical)
    for row in sample["lines"]:
        assert math.isclose(tuner.g, row["gain"])
        tuner.update(row["error_rms"], row["trace_retrace_rms"], row["ringing"])
    assert tuner.settled_at == sample["settled_at_line"] == 7
    assert math.isclose(tuner.g, sample["final_gain"])
    print(f"P4 replay passed ({len(sample['lines'])} recorded lines, final gain {tuner.g})")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        scan(1, tmp)
        recovery(tmp)
        scan(3, tmp)
        scan(4, tmp)
        replay()
        subprocess.run([sys.executable, str(ROOT / "challenge_5/replay.py")], check=True)
