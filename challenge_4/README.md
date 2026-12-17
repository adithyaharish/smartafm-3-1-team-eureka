# P4 · Self-tuning feedback gain

The controller adjusts the integral gain after each scan line. A slow loop misses steps. An overly aggressive loop can ring and distort both passes across the sample.

## Run from the repository root

Complete the [shared setup](../README.md#set-up-once) and select a probe, sample and scan size in SmartAFM. Set `AFM_TWIN_KEY` in the environment.

```sh
python challenge_4/run_p4.py --out p4.json
```

The [entry script](run_p4.py) calls `p4_main` in the [shared implementation](../challenges_1_to_3/afm31_v61.py). It auto-tunes the probe, then acquires one held AC image. Defaults are 256 points, 64 lines, 1 line/s and a setpoint of 80% of free amplitude. Use `--points`, `--lines`, `--scan-rate` and `--setpoint` to change them. The command leaves the session at its updated settings.

## How the gain changes

1. `p4_gains` starts known probes at 20% of their reference critical gain. For other probes it starts at the current gain. Use `--g0` to supply a starting value.
2. `GainTuner.update` divides feedback error and trace–retrace RMS by their first-line values and adds them. Lower is better. Changes in amplitude between adjacent pixels give a separate ringing signal.
3. Increase the gain while tracking improves. Take smaller steps near the stability limit. If the first increase makes tracking worse, try lower gains.
4. Confirm a weak improvement or warning on another line unless ringing is severe. Hold the best mean score or stop at a gain bound. If ringing and trace–retrace rise together during the hold, reduce gain by 30% up to three times.

## Recorded SmartAFM example

The team recorded [one AC240 scan on TipCheck](results/p4_twin.json) with a 1 µm scan size and 256 × 64 pixels. This example describes that scan only.

| Quantity | Recorded value |
| --- | ---: |
| Gain on lines 1–7 | 9 → 14.4 → 17.28 → 20.736 → 20.736 → 24.8832 → 24.8832 |
| Lines completed before holding | 7 |
| Gain applied from line 8 | 20.736 |
| Whole-frame `run_metrics.error_rms` | 304 pm |
| Whole-frame `run_metrics.trace_retrace_rms` | 0.676 nm |

The JSON stores distances in metres. The terminal prints arithmetic means of the individual line RMS values (299 pm and 0.650 nm here). Use `run_metrics` for the twin's whole-frame values. Each row stores the gain used for that line and the controller state after processing it. Row indices in `lines[].line` start at zero. `settled_at_line` counts completed lines and can change after a later correction.

Run `python check_offline.py` to replay the saved errors, trace–retrace values and ringing through the gain rule. This verifies the recorded decisions without acquiring another image.

## Simulator evidence

The [earlier evaluation summary](results/simulation/eval_p4_summary.txt) compares starting gains of 0.02, 0.2 and 1.0 times critical across 32 simulated cases each. The combined score is relative to a fixed gain of 0.3 times critical. A starting gain that already causes ringing can degrade the first few lines. The [raw simulation outputs](results/simulation/) are separate from the SmartAFM recording. The original simulator used for this study is outside this submission.
