# Team Eureka · Virginia Tech | SmartAFM Challenge 3.1

**Optimizing AC mode imaging with a Digital Twin** · [Official brief](https://miro.com/app/board/uXjVH5mMH78=/?moveToWidget=3458764686924162189&cot=14)

**[Explore the live demo and results →](https://reflex-arc-afm.netlify.app/)** · Take the two-minute tour or inspect all five challenges.

## Set up once

Choose either option. Both cover all five challenges without training. Use Python 3.13 in a fresh environment.

**A · Single file (recommended).** [Download SARK.py](https://raw.githubusercontent.com/adithyaharish/smartafm-3-1-team-eureka/main/SARK.py) and open a terminal in its folder.

```sh
python -m pip install "numpy>=1.23" "scipy>=1.9" "requests>=2.28"
python SARK.py --check
```

**B · By challenge.** Clone the repository and run from its root.

```sh
git clone https://github.com/adithyaharish/smartafm-3-1-team-eureka.git
cd smartafm-3-1-team-eureka
python -m pip install -r requirements.txt
python check_offline.py
```

## Run on SmartAFM

Set `AFM_TWIN_KEY` in your terminal environment. Keep it out of source files.

<details>
<summary>Enter the key privately in Bash or PowerShell 7</summary>

Bash
```bash
read -rs -p "SmartAFM key: " AFM_TWIN_KEY && export AFM_TWIN_KEY
```

PowerShell 7
```powershell
$env:AFM_TWIN_KEY = Read-Host "SmartAFM key" -MaskInput
```
</details>

**One file, five live runs.** Run each command in column A once, one at a time. `-p` selects the challenge. Running `python SARK.py` alone or with `--check` only performs offline checks. Column B offers the same tasks as separate scripts.

Before each run, verify the assigned probe, sample and AC Mode settings. Live runs can change them. Challenges 1 and 3 require zero phase offset.

| Challenge | A · Single file | B · By challenge |
| --- | --- | --- |
| 1. Best image under a maximum force | `python SARK.py -p 1 --live` | `python challenges_1_to_3/afm31_v61.py run --problem 1 --out p1.json` |
| 2. Stable repulsive mode at the lowest force | `python SARK.py -p 2 --live` | `python challenges_1_to_3/p2/p2_bandit.py run` |
| 3. Fastest attractive-mode scan | `python SARK.py -p 3 --live` | `python challenges_1_to_3/afm31_v61.py run --problem 3 --out p3.json` |
| 4. Self-tuning feedback | `python SARK.py -p 4 --live` | `python challenge_4/run_p4.py --out p4.json` |
| 5. Sample independent tip estimation | `python SARK.py -p 5 --live` | `python challenge_5/p5_judge.py --live` |

Each **A** run saves its own `runs/P<number>_<UTC>/result.json`. Replace `--live` with `--status` to check readiness without scanning.

**B** uses the named outputs, `challenges_1_to_3/p2/p2_results/` for challenge 2 and `p5_run_*/p5_result.json` for challenge 5.

MaxForce is for scoring only. Challenge 2 can skip imaging if no setting passes confirmation. For challenge 5, check the confidence and half-angle source.

[Virginia Tech ARC results](arc_results/README.md) · [Contact recovery](challenges_1_to_3/p2/README.md) · [Feedback recording](challenge_4/README.md) · [Tip estimation replay](challenge_5/README.md)
