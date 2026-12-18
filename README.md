# Virginia Tech · Machine Learning for Microscopy Hackathon 2026

**Team Eureka | S.A.R.K - Autonomous AFM Control**

**Challenge 3.1 — Optimizing AC mode imaging
with a Digital Twin**

### Controllers and Methods

- **Challenge 1 – Image Quality:** Uses PPO-based reinforcement learning for AC240 and rule-based control for other probes, with protective reflexes to limit imaging force.
- **Challenge 2 – Stable Repulsive Imaging:** Uses a Gaussian Process bandit to find stable repulsive imaging conditions while minimizing interaction force.
- **Challenge 3 – Scan Speed:** Uses a probe-specific initial scan speed and protective reflexes to maximize speed while maintaining attractive-mode imaging.
- **Challenge 4 – Feedback Tuning:** Automatically adjusts integral gain to minimize tracking errors and suppress oscillations.
- **Challenge 5 – Tip Estimation:** Combines image edge analysis and calibrated approach curves to estimate tip shape and radius.

Explore how our AFM solution works in the [live interactive exhibit](https://reflex-arc-afm.netlify.app/).

Watch a 2-minute video of our solution in action [YouTube Link](https://www.youtube.com/watch?v=hROWWgdBOt8).

Documentation/Write-up [Link](https://github.com/adithyaharish/smartafm-3-1-team-eureka/blob/main/Team_Eureka_Challenge_3.1_documentation.pdf)

All five challenges can be executed through a single Python entry point. All required models and calibration files are included in this repository.

## 1. Installation

Requires **Python 3.10 or newer**.

```bash
git clone https://github.com/adithyaharish/smartafm-3-1-team-eureka.git
cd smartafm-3-1-team-eureka

python -m pip install -r requirements.txt
```

Verify the installation without connecting to SmartAFM.

```bash
python eureka_afm.py --check
```

The check should end with the following message.

```text
Offline package checks passed. No connection or scan.
```

## 2. Configure SmartAFM credentials

Set your assigned SmartAFM server address and API key.

**Windows (PowerShell)**

```powershell
$env:AFM_TWIN_URL = "https://your-assigned-server"
$env:AFM_TWIN_KEY = "your-api-key"
```

**Linux / macOS**

```bash
export AFM_TWIN_URL="https://your-assigned-server"
export AFM_TWIN_KEY="your-api-key"
```

Use the server's base URL without `/api` or `/mcp`. If omitted, the default server is `https://smartafm.com`.

## 3. Verify the connection

Load the assigned AC Mode case on SmartAFM and check its readiness.

```bash
python eureka_afm.py --problem 1 --status
```

Replace `1` with the assigned challenge number (1–5). This command does not modify scan settings.

## 4. Execute the assigned challenge

Once the twin is idle, run the corresponding command.

| Challenge | Objective | Execution command |
|---|---|---|
| **Challenge 1** | Best image under a maximum force | `python eureka_afm.py --problem 1 --live` |
| **Challenge 2** | Stable repulsive mode at the lowest force | `python eureka_afm.py --problem 2 --live` |
| **Challenge 3** | Fastest attractive-mode scan | `python eureka_afm.py --problem 3 --live` |
| **Challenge 4** | Self-tuning feedback control | `python eureka_afm.py --problem 4 --live` |
| **Challenge 5** | Blind tip estimation | `python eureka_afm.py --problem 5 --live` |

Run one command per assigned case. Each controller executes autonomously.

## 5. Understanding the results

The terminal prints the output directory after execution. Results are saved in a timestamped folder.

```text
runs/
└── P<number>_<UTC>/
    └── result.json
```

| Challenge | Key outputs |
|---|---|
| **Challenge 1** | Selected policy, estimated force and feedback actions |
| **Challenge 2** | Search trials, stability confirmation and recovery |
| **Challenge 3** | Scan rate, integral gain and reflex actions |
| **Challenge 4** | Settling line, tracking error and trace–retrace difference |
| **Challenge 5** | Tip shape, radius, half-angle and confidence |

Recorded SmartAFM evaluation results are available in the [results](results/) directory.

- [Challenge 1 — Image fidelity](results/Challenge_1/RESULTS.md)
- [Challenge 2 — Stable repulsive imaging](results/Challenge_2/RESULTS.md)
- [Challenge 3 — Fast attractive imaging](results/Challenge_3/RESULTS.md)
- [Challenge 4 — Feedback tuning](results/Challenge_4/RESULTS.md)
- [Challenge 5 — Blind tip estimation](results/Challenge_5/RESULTS.md)
- [Recorded runs used in the video demonstration](results/video_runs/)

## Team Eureka

| Name | Email |
|---|---|
| Kirubaharan Natarajan | [kirubaharan@vt.edu](mailto:kirubaharan@vt.edu) |
| Ragul Seetharaman | [ragul@vt.edu](mailto:ragul@vt.edu) |
| Swathiga Devi | [swathigadevic@vt.edu](mailto:swathigadevic@vt.edu) |
| Adithya Harish | [adithyaharish@vt.edu](mailto:adithyaharish@vt.edu) |
