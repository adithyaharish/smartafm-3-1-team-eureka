# Challenge 3.1 | Team Eureka

SmartAFM controllers for **Challenge 1** (height fidelity), **Challenge 2** (stable repulsive imaging), and **Challenge 3** (fast attractive-mode imaging). This repository snapshot covers the first three challenges under 3.1.

| Subtask | Source | Output |
| --- | --- | --- |
| Challenge 1: Height fidelity under the force cap | [Shared scan runner](challenges_1_to_3/afm31_v61.py) with `--problem 1` | `p1.json` |
| Challenge 2: Stable repulsive imaging at low force | [Recovery controller](challenges_1_to_3/p2/p2_bandit.py) | `challenges_1_to_3/p2/p2_results/` |
| Challenge 3: Fast attractive-mode imaging | [Shared scan runner](challenges_1_to_3/afm31_v61.py) with `--problem 3` | `p3.json` |

## Run on SmartAFM

Clone or download this repository. From its root, install the runtime dependencies with `python -m pip install numpy gymnasium requests numba` (Python 3.10+). Set `AFM_TWIN_KEY` in your environment to your own SmartAFM key and select the desired probe and sample in your SmartAFM session. Never commit the key.

From the repository root, use the command for the subtask you want:

```bash
python challenges_1_to_3/afm31_v61.py run --problem 1 --out p1.json
python challenges_1_to_3/p2/p2_bandit.py run
python challenges_1_to_3/afm31_v61.py run --problem 3 --out p3.json
```

Challenges 1 and 3 use the bundled fixed settings with reflexes by default; their default force outputs are estimates. Challenge 2 uses the bundled recovery model and seed data. Leave force-testing flags off for judging runs.

The [ARC training guide](challenges_1_to_3/README.md) is optional and separate from the SmartAFM commands above. See the [Challenge 2 guide](challenges_1_to_3/p2/README.md) for confirmation criteria and offline checks. The [source ZIP](smartafm-3-1-team-eureka.zip) is the original backup; its internal folder name is `p123/`.
