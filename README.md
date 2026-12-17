# Team Eureka · Virginia Tech | SmartAFM Challenge 3.1

Choose a task below to run one controller on the SmartAFM digital twin. All four run from this checkout without training or a cluster account.

| Task | What the controller does | Where to look after a run |
| --- | --- | --- |
| [P1 · Height fidelity](#p1) | Track surface height under the 10 nN force cap | `p1.json` · scan metrics and estimated force |
| [P2 · Repulsive imaging](#p2) | Search for low-force contact and confirm it before imaging | [P2 folder](challenges_1_to_3/p2/) → `p2_results/` · confirmation and outcome |
| [P3 · Scan speed](#p3) | Scan quickly while maintaining attractive operation | `p3.json` · scan time and repulsive fraction |
| [P4 · Feedback gain](#p4) | Tune integral gain between lines to improve tracking and limit ringing | `p4.json` · gain history, settling and scan metrics |

## Set up once

Use Python 3.13 (tested) in a fresh environment. Run these commands in a terminal.

```sh
git clone https://github.com/adithyaharish/smartafm-3-1-team-eureka.git
cd smartafm-3-1-team-eureka
python -m venv .venv
```

Activate with `source .venv/bin/activate` on macOS/Linux or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Keep the terminal in the repository root.

```sh
python -m pip install -r requirements.txt
python check_offline.py
```

The optional [offline check](check_offline.py) needs no key. Expect four synthetic scan checks and a replay of all 64 recorded P4 gain decisions. The synthetic scans exercise the code paths only. They do not predict SmartAFM scores.

## Run on SmartAFM

Set `AFM_TWIN_KEY` in your terminal environment using your own SmartAFM credential. Keep it out of source files. For a hidden prompt in Bash, use `read -rs -p "SmartAFM key: " AFM_TWIN_KEY && export AFM_TWIN_KEY`. In PowerShell 7, use `$env:AFM_TWIN_KEY = Read-Host "SmartAFM key" -MaskInput`.

Select your probe and sample in SmartAFM before each run. **Run one command at a time.** These commands acquire scans and change settings. Check the settings before starting another task. Rename previous output files if you want to keep them.

The judging commands request only Height, Amplitude and Phase as image channels. Keep `--model-channels`, `--use-force` and `--check-force` off. MaxForce is reserved for evaluation. P1 and P3 report **estimated** forces. Use the twin's scoring data to verify any force limit.

### P1

```sh
python challenges_1_to_3/afm31_v61.py run --problem 1 --out p1.json
```

Inspect `run_metrics`, `max_force_nN`, `force_source` and the per-line records. The force summary covers the lines after the initial settling line.

### P2

```sh
python challenges_1_to_3/p2/p2_bandit.py run
```

Use this [recovery controller](challenges_1_to_3/p2/README.md) with its bundled model and seed data. It can perform several search and confirmation scans. For `imaged`, compare `image_lines` with `requested_lines`. Exit code 2 with `no_confirmed_setting` means no candidate passed all eight confirmation lines. See the saved `*_skipped.json` report.

### P3

```sh
python challenges_1_to_3/afm31_v61.py run --problem 3 --out p3.json
```

Read `simulated_scan_time_s` alongside `repulsive_share` and `run_metrics`. The simulated time sums the post-settling lines. `wall_s` tracks elapsed execution time.

P1 and P3 share the [scan runner](challenges_1_to_3/afm31_v61.py). This checkout defaults to fixed settings with reflexes. The `tuner` field records the selected policy. [ARC training](challenges_1_to_3/README.md) is optional.

### P4

```sh
python challenge_4/run_p4.py --out p4.json
```

The default frame is 256 points × 64 lines. Read `settled_at_line`, `final_gain` and `run_metrics`. See the [P4 method and recorded example](challenge_4/README.md) for the gain sequence and units.

## Which files should I use?

Use the checked-out files or GitHub's **Code → Download ZIP** for all four tasks. The embedded `smartafm-3-1-team-eureka.zip` is a historical P1–P3 backup. The offline check above works with this checkout. The shared runner's older `--fake` option requires a separate simulator.
