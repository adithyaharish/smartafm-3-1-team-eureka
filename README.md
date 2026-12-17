# Team Eureka · Virginia Tech | SmartAFM Challenge 3.1

This submission covers all five tasks in the [official Challenge 3.1 brief on Miro](https://miro.com/app/board/uXjVH5mMH78=/?moveToWidget=3458764686924162189&cot=14). No training or cluster account is required.

**For judges** — [Set up once](#set-up-once), [connect to SmartAFM](#run-on-smartafm), then select a challenge below to jump to its command.

| Challenge | Goal |
| --- | --- |
| [Challenge 1: Best image under a maximum force](#challenge-1-best-image-under-a-maximum-force) | Capture surface detail under the 10 nN force limit. |
| [Challenge 2: Stable repulsive mode at the lowest force](#challenge-2-stable-repulsive-mode-at-the-lowest-force) | Keep the tip in firm contact with as little force as possible. |
| [Challenge 3: Fastest attractive-mode scan](#challenge-3-fastest-attractive-mode-scan) | Scan quickly while keeping a light touch. |
| [Challenge 4: Self-tuning feedback](#challenge-4-self-tuning-feedback) | Adjust feedback gain to track surface steps without ringing. |
| [Challenge 5: Sample independent tip estimation](#challenge-5-sample-independent-tip-estimation) | Estimate tip shape, radius and half-angle from the assigned scan and an AC approach curve. |

[ARC evaluation results](arc_results/README.md) explain which controllers we selected and how they performed on held-out simulations.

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

The optional [offline check](check_offline.py) needs no key. Expect four synthetic scan checks and a replay of all 64 recorded feedback gain decisions, followed by a replay of the recorded Challenge 5 image and curve. The synthetic scans exercise the code paths only. They do not predict SmartAFM scores.

## Run on SmartAFM

Set `AFM_TWIN_KEY` in your terminal environment using your own SmartAFM credential. Keep it out of source files. For a hidden prompt in Bash, use `read -rs -p "SmartAFM key: " AFM_TWIN_KEY && export AFM_TWIN_KEY`. In PowerShell 7, use `$env:AFM_TWIN_KEY = Read-Host "SmartAFM key" -MaskInput`.

Select your probe and sample in SmartAFM before each run. **Run one command at a time.** These commands acquire scans and change settings. Check the settings before starting another task. Rename previous output files if you want to keep them.

The judging commands request only Height, Amplitude and Phase as image channels. Keep `--model-channels`, `--use-force` and `--check-force` off. MaxForce is reserved for evaluation. The image-quality and scan-speed controllers report **estimated** forces. Use the twin's scoring data to verify any force limit.

### Challenge 1: Best image under a maximum force

```sh
python challenges_1_to_3/afm31_v61.py run --problem 1 --out p1.json
```

The default for AC240 uses a [trained PPO policy](challenges_1_to_3/challenge_1_actor.json) to adjust scan speed, with four protective reflexes. It operates at 8 nN and reports against 10 nN. Keep the checkpoint next to the Python file. Add `--force-fixed` to run the fixed baseline.

**Output** — `p1.json`. Inspect `run_metrics`, `max_force_nN`, `force_source` and the per-line records. The force summary covers the lines after the initial settling line.

### Challenge 2: Stable repulsive mode at the lowest force

```sh
python challenges_1_to_3/p2/p2_bandit.py run
```

**Output** — A JSON report in `challenges_1_to_3/p2/p2_results/`.

Use this [recovery controller](challenges_1_to_3/p2/README.md) with its bundled model and seed data. It can perform several search and confirmation scans. For `imaged`, compare `image_lines` with `requested_lines`. Exit code 2 with `no_confirmed_setting` means no candidate passed all eight confirmation lines. See the saved `*_skipped.json` report.

### Challenge 3: Fastest attractive-mode scan

```sh
python challenges_1_to_3/afm31_v61.py run --problem 3 --out p3.json
```

For AC240 the controller starts at 2 lines/s, a 20 nm tap and a 0.85 setpoint ratio. Fixed settings with reflexes beat the learned policies on acceptable images per unit time in our simulation.

**Output** — `p3.json`. Read `simulated_scan_time_s` alongside `repulsive_share` and `run_metrics`. The simulated time sums the post-settling lines. `wall_s` tracks elapsed execution time.

The image-quality and scan-speed controllers share the [scan runner](challenges_1_to_3/afm31_v61.py). For both tasks, the AC160 and AC55 probe classes use dedicated fixed starts with reflexes. Probe rules take priority. Check `tuner`, `start`, `operating_limit_nN` and `score_limit_nN` in the output. Use a clean checkout without an external `AFM31_WEIGHTS` override or a separate `afm31_weights.json` to reproduce these defaults. [ARC training](challenges_1_to_3/README.md) is optional.

### Challenge 4: Self-tuning feedback

```sh
python challenge_4/run_p4.py --out p4.json
```

**Output** — `p4.json`. The default frame is 256 points × 64 lines. Read `settled_at_line`, `final_gain` and `run_metrics`. See the [feedback tuning method and recorded example](challenge_4/README.md) for the gain sequence and units.

### Challenge 5: Sample independent tip estimation

Select **AC Mode** in SmartAFM. Leave the assigned sample and scan geometry in place. Run from the repository root.

```sh
python challenge_5/p5_judge.py --live
```

**Output** — Open `p5_result.json` inside the new `p5_run_<id>/` directory. Check `shape`, `radius_nm`, `half_angle_deg`, `half_angle_source`, `route` and `confidence`. A prior is a fallback. A catalogue angle is assumed.

**Replay without a key** — Run the estimator on the included [SmartAFM recording](challenge_5/results/p5_twin.json).

```sh
python challenge_5/replay.py
```

One AC240 scan produced a spherical tip estimate of **23.992 nm** against a 25 nm reference (4.03% absolute relative error). The 20° half-angle came from the catalogue. See the [method and calibration limits](challenge_5/README.md).

## Which files should I use?

Use the checked-out files or GitHub's **Code → Download ZIP** for all five tasks. The embedded `smartafm-3-1-team-eureka.zip` is a backup of the first three challenges. The offline check above works with this checkout. The shared runner's older `--fake` option requires a separate simulator.
