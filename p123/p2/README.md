# Problem 2 | Stable repulsive imaging at low force

## Recovery update

Use this folder separately from the running training job. P1, P3 and the original GP fit remain unchanged. The P2 command in this folder uses the recovery rule automatically. The legacy all-in-one AFM script has a different controller.

On the fourth and last round, two types of evidence can change the next setting. If a setting fails throughout landing and a different ratio fails only on line one, try one grid step between them. If three landings fail on every line at one ratio, consider another ratio with stronger phase margin from the search. The new combination gets its own full confirmation. Missing data, previously rejected settings, out-of-grid proposals and nonfinite predicted forces cannot qualify a recovery proposal. The proposed force estimate must stay within the largest estimate already explored in that search. This relative bound does not enforce a physical force limit. Inspect the recovery field on the confirmation report and the final setting.

The model and data bundled here let you run offline immediately. To reuse a completed ARC fit, run the optional bind command inside a fresh copy. It verifies the fit and seed CSV against the original run manifests, and only updates this copy of p2_model.json. No training is required.

    PY="$HOME/envs/afm31/bin/python"
    "$PY" -I -B offline.py bind --fit "$HOME/AFM_ARC_P123/results/main/p2"
    "$PY" -I -B offline.py checks
    "$PY" -I -B offline.py broad
    "$PY" -I -B offline.py blind --out blind.csv
    "$PY" -I -B offline.py practice --out practice.csv

Use a new output file each time. The offline driver disables web requests and subprocesses. The paired tests use the original 43 interpolated tasks and an 8-degree fresh-landing loss. The original metric requires confirmation and nominal phase margin of at least 7 degrees. Blind mode uses observable channels only for control. Practice mode may use simulated MaxForce. Both score using the surrogate after selection. They share results until the controller changes its decision. Add --replay-all to repeat both branches even if identical, --offset 1000 for a different random draw or --exclude-task to omit each task from the prior data. The hyperparameters still come from all tasks. These are synthetic regression tests with reused samples. They do not establish performance on new samples, the digital twin or physical equipment.

## Confirmation requirements

1. Every fresh landing uses all eight lines. The first line and both scan directions must meet the same repulsion and phase criteria. The initial 5% trace crop used by the search and the existing in-image recovery logic does not apply to confirmation. Missing pixels, invalid values in required channels, duplicate or missing lines and an unsuccessful run cannot pass.
2. The controller starts a final image only with the amplitude and setpoint ratio from a passing confirmation in that search. It can retry other candidates within the original search loop. It skips the final image if no setting passes.

The default thresholds are 100% of pixels classified as repulsive and a 99th-percentile phase of at most 89 degrees on each line. The existing `--rep-goal` and `--margin` switches can change those thresholds. All pixels still count in confirmation. The model, training data, search scoring, tuning, and recovery during the final image are unchanged. A passing confirmation is a starting condition, not a guarantee about every later line.

## Reading results

- `status = imaged` means imaging was started with a confirmed setting and a result was returned. Compare `image_lines` with `requested_lines` and inspect the final metrics. The result includes the confirmation attempts.
- `status = no_confirmed_setting` means the final image was skipped. The command saves a `*_skipped.json` report, prints a reason, and exits with code 2. The result has no final run ID and zero final image lines. Search and landing scans may already have occurred. The script does not restore pre-run settings. The existing `--clean` flag still applies to practice scans only.
- For callers using Python, `find_setting()` can return `None` in the setting position. Check before calling `final_image()`. The latter checks for a matching passing report. `cmd_run()` returns the outcome dictionary in both cases.

## Offline checks

Keep the files in one folder and open a terminal there.

    pip install numpy requests
    python test_p2_confirmation.py           # seven focused synthetic checks, no client or key
    python test_p2_bandit.py                 # broader offline checks with the fake twin

The short tests use eight-line confirmation scans and at most twelve synthetic imaging lines. They use no training files, client or network. The broader tests exercise the simulated search, landing and recovery. The historical example results in the PDF predate these changes.

## Original command examples for the twin

These commands are separate examples. Only use the live commands on an available twin. The run and collection commands change settings and may acquire images. The fit command rewrites the local model.

    $env:AFM_TWIN_KEY = "afm_..."            # your key, never saved in a file
    python p2_bandit.py check                # connects, scans nothing
    python p2_bandit.py run --lines 16 --check-force   # short real test on the sample now set in the twin
    python p2_bandit.py collect --tasks 12 --clean   # grow the training data (about 10-15 min)
    python p2_bandit.py fit                  # learn from the new data (about 10 min)
    python p2_bandit.py run                  # full image, as a judge would run it: asks for no MaxForce

Results are saved in `p2_results/`. Use `python p2_bandit.py run --fake --lines 12` for a short demo with the stand-in.

## What each command may read (changed 16 December)

The organizers allow MaxForce for training, but a judged controller does not get it. So:

- `collect` and `fit` read MaxForce. This is the training: it teaches the model what force each setting gives.
- `run` reads only Height, Amplitude and Phase. A pixel counts as repulsive when the phase is below 90 degrees and
  the amplitude is held at the setpoint. Force is not measured: the trained model predicts it, and the search walks
  to the gentlest setting that still holds. It never asks the twin for MaxForce.
- `run --check-force` is for our own testing. After the image is finished it reads MaxForce once and prints the true
  result (the `true_...` lines). That check chooses nothing. Leave it out when the run is judged.
- `run --use-force` is the old behaviour (measures force while searching). For practice only.

