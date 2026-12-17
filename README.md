# Challenge 3.1 | Team Eureka

SmartAFM controllers for **P1** (height fidelity), **P2** (stable repulsive imaging), and **P3** (fast attractive-mode imaging). This repository snapshot covers P1–P3.

| Subtask | Source | Output |
| --- | --- | --- |
| P1: Height fidelity under the force cap | [Shared P1/P3 runner](p123/afm31_v61.py) with `--problem 1` | `p1.json` |
| P2: Stable repulsive imaging at low force | [P2 recovery controller](p123/p2/p2_bandit.py) | `p123/p2/p2_results/` |
| P3: Fast attractive-mode imaging | [Shared P1/P3 runner](p123/afm31_v61.py) with `--problem 3` | `p3.json` |

## Run on SmartAFM

Clone or download this repository. From its root, install the runtime dependencies with `python -m pip install numpy gymnasium requests numba` (Python 3.10+). Set `AFM_TWIN_KEY` in your environment to your own SmartAFM key and select the desired probe and sample in your SmartAFM session. Never commit the key.

From the repository root, use the command for the subtask you want:

```bash
python p123/afm31_v61.py run --problem 1 --out p1.json
python p123/p2/p2_bandit.py run
python p123/afm31_v61.py run --problem 3 --out p3.json
```

P1/P3 use the bundled fixed settings with reflexes by default; their default force outputs are estimates. P2 uses the bundled recovery model and seed data. Leave force-testing flags off for judging runs.

The [ARC training guide](p123/README.md) is optional and separate from the SmartAFM commands above. See the [P2 guide](p123/p2/README.md) for confirmation criteria and offline checks. The [source ZIP](smartafm-3-1-team-eureka.zip) is a backup download.
