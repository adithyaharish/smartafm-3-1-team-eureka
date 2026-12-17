# Virginia Tech ARC evaluation

These are simulator v6.1 experiments on Virginia Tech’s ARC cluster. The [SmartAFM recording for self-tuning feedback](../challenge_4/results/p4_twin.json) is separate.

The team chose controllers on 12 validation cases before comparing them on 24 locked test cases. Each image has 256 lines. Times are simulated scan times. The 10 nN force check excludes the first pixel of each line, so passing does not establish compliance at every pixel.

## Challenge 1 — Best image under a maximum force

| Controller | Acceptable | Median image error | Mean time |
| --- | ---: | ---: | ---: |
| Selected PPO with reflexes | 24/24 | 0.727 nm | 150 s |
| Fixed settings with reflexes at 10 nN | 24/24 | 0.720 nm | 256 s |

The speed-only policy improved validation median error by 2.2%, clearing the 2% selection threshold. On locked cases it saved about 41% of scan time with slightly higher median error. The policy uses an 8 nN operating limit. The [selected checkpoint](checkpoint.json) comes from R1, seed 1, step 175,000 of 300,000.

[ARC summary and stress tests](challenge_1.md) · [Per-case metrics](challenge_1.json)

## Challenge 2 — Stable repulsive mode at the lowest force

The [training fit](challenge_2_fit.json) used 320 settings across 43 tasks. The refitted model has the same numerical parameters as the bundled model. The training script hash differs from the submitted recovery controller. This archive supplies no new scan or full-size validation for that controller. See the [recovery checks](../challenges_1_to_3/p2/README.md).

## Challenge 3 — Fastest attractive-mode scan

| Controller | Acceptable | Mean time | Time per acceptable image |
| --- | ---: | ---: | ---: |
| Selected fixed settings with reflexes at 10 nN | 24/24 | 130 s | 130 s |
| Best PPO candidate on validation | 18/24 | 108 s | 144 s |

Time per acceptable image divides total scan time by the count of acceptable images. The team required eligible scans to stay within 5% of the fixed-plus-reflex image error on the same case. This is a team evaluation criterion. The faster learned candidate lost six images on quality.

[ARC summary and stress tests](challenge_3.md) · [Per-case metrics](challenge_3.json)

## Reading the evidence

The summaries are original ARC reports. Their paired comparisons use the best PPO candidate even when the baseline won. The JSON files contain selected columns from the validation and test episodes. The reports predate the submission packaging. Probe-specific overrides on SmartAFM can select different starting settings. The [offline checks](../check_offline.py) verify the shipped AC240 policy choices and exercise the scan loop with synthetic inputs.
