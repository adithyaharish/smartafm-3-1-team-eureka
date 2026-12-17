# Challenge 5 · Sample independent tip estimation

[Set up the environment](../README.md#set-up-once) and run commands from the repository root. Use `python challenge_5/replay.py` to try the recorded example offline.

## Live run

Select AC Mode, the assigned sample and probe, and set `AFM_TWIN_KEY` [in your environment](../README.md#run-on-smartafm). Use an idle account and a new output directory.

```sh
python challenge_5/p5_judge.py --live --out p5_output
```

Omit `--out` to create a unique folder on each run. The script saves `p5_result.json`, image data, tracking diagnostics and available curve data. Progress goes to stderr and a JSON summary goes to stdout.

- The script keeps the assigned geometry and uses drive frequency to infer the probe. It can adjust gain, rate, setpoint, phase offset and tuning. It attempts to restore changed controls on exit. Check settings after an interruption or warning.
- It takes up to three images and up to two approach curves. Use `--max-images 1` for a single image or `--no-curve` for an image-only estimate. If the assigned rate conflicts with the 300-second per-image target, the slower assigned rate takes priority. Images exceeding the remaining 600-second simulated budget are skipped.
- The estimator uses trace and retrace Height plus ZSensor, Amplitude and Phase from the curve. It does not use Truth, MaxForce, sample parameters or hidden tip settings.

## How to read the estimate

The [image solver](p5_solver.py) checks directional agreement and tries profile fitting and blind reconstruction. When the surface cannot constrain the tip, the image fallback is a 25 nm sphere. A final `e_prior` route means the radius is a prior.

The [curve solver](p5_curve.py) uses the ratio of dissipative to conservative response during approach. For AC240 at a 15 nm free amplitude, it uses [calibration coefficients](calibration.json) fitted on 11 earlier curves, ten on lamellar samples and one on a flat sample. Outside that protocol, a curve can provide a shape cue only. Accuracy on other probes and surfaces remains unverified. Read `half_angle_source` separately from radius confidence.

## One recorded AC240 example

The [64 × 16 image](results/height.npz) passed tracking but could not resolve the tip radius. The [approach curve](results/measured.npz) yielded a sphere at 23.992 nm with medium confidence. The reference checked after estimation was a 25 nm sphere. Absolute relative radius error was 4.03%. The 20° angle was a catalogue fallback.

[Recorded summary](results/p5_twin.json) includes the post-run reference for scoring. The original run retained the image fallback status after the curve succeeded. This summary uses the corrected `estimated` status. The replay recomputes the estimate from the recorded channels before loading the summary for comparison.
