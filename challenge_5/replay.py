"""Recompute one recorded AC240 estimate without contacting SmartAFM."""
import math
from pathlib import Path

import numpy as np

from p5_curve import calibrated_estimate
from p5_io import read_json
from p5_judge import clean, decide
from p5_solver import ladder

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results"


def replay():
    with np.load(DATA / "height.npz", allow_pickle=False) as frame:
        image = ladder(frame["height_m"], frame["dx_m"].item(), frame["dy_m"].item(),
                       frame["retrace_m"])
    calibration = read_json(ROOT / "calibration.json")["curve"]
    with np.load(DATA / "measured.npz", allow_pickle=False) as data:
        curve = calibrated_estimate(data, calibration, {})
    result = decide(clean(image), clean(curve))

    # Open the reference only after both estimation routes have finished.
    recorded = read_json(DATA / "p5_twin.json")
    for field in ("status", "shape", "route", "confidence", "half_angle_source"):
        if result[field] != recorded[field]:
            raise ValueError(f"Replay differs from recording for {field}")
    for field in ("radius_nm", "half_angle_deg"):
        if not math.isclose(result[field], recorded[field], abs_tol=1e-5):
            raise ValueError(f"Replay differs from recording for {field}")
    truth = recorded["reference_after_run"]
    error = 100 * abs(result["radius_nm"] / truth["radius_nm"] - 1)
    print(f"P5 replay passed ({result['shape']}, {result['radius_nm']:.3f} nm, "
          f"{error:.2f}% radius error, {result['half_angle_deg']:g} deg "
          f"from {result['half_angle_source']}, confidence {result['confidence']})")


if __name__ == "__main__":
    replay()
