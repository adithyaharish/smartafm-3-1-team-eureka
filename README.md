# Challenge 3.1 | Team Eureka

SmartAFM controllers for P1 (height fidelity), P2 (stable repulsive imaging), and P3 (fast attractive-mode imaging). This snapshot contains P1–P3 only.

## Run on SmartAFM

Download [the source ZIP](smartafm-3-1-team-eureka.zip), extract it, and open a terminal in the extracted folder.

Use Python 3.10+ in a virtual environment. From that folder, run `python -m pip install -r requirements.txt`, then set `AFM_TWIN_KEY` in your environment to your own SmartAFM API key. Never commit the key. Configure the desired probe and sample in SmartAFM first.

```bash
cd p123
python afm31_v61.py run --problem 1 --out p1.json
python p2/p2_bandit.py run
python afm31_v61.py run --problem 3 --out p3.json
```

P1 and P3 default to bundled fixed settings with reflexes; their default force outputs are estimates. P2 uses the bundled recovery model and seed data and writes reports under `p2/p2_results/`. Leave force-testing flags off for judging runs.

Inside the ZIP, `p123/README.md` covers offline ARC training and evaluation. See `p123/p2/README.md` for confirmation criteria and offline checks.
