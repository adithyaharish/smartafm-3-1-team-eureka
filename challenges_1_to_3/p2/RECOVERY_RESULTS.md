# P2 final retry | ARC offline comparison

**Use the recovery controller for the next offline evaluation.** Its gain with force hidden was one task out of 43. The 80% goal was met only in practice mode. The successful recovery in all three blind comparisons was the same AC55 task, case 24. There is too little evidence to infer a general improvement on unseen samples.

The controller uses the last of four attempts to adjust the setpoint ratio after repeated failures. It can also reduce the tapping amplitude by one grid step if the predicted force exceeds the previous search range. All eight confirmation lines must still pass in both directions. If the last candidate fails, the controller skips imaging. No additional retry is allocated.

| Simulated fresh landing | Original | Recovery | New successes | Lost successes |
| --- | ---: | ---: | --- | ---: |
| Blind, force hidden | 31/43 (72.1%) | 32/43 (74.4%) | 24 | 0 |
| Blind, noise seed offset by 1000 | 31/43 (72.1%) | 32/43 (74.4%) | 24 | 0 |
| Blind, evaluated task removed from prior rows | 29/43 (67.4%) | 30/43 (69.8%) | 24 | 0 |
| Practice, simulated force available | 32/43 (74.4%) | 35/43 (81.4%) | 8, 24, 42 | 0 |

The original blind comparison after recovery gave 15/15 on AC240, 11/14 on AC160 and 6/14 on AC55. All 11 unsuccessful blind cases skipped imaging. For five AC55 tasks, even the highest nominal margin on the tested grid was below the 7-degree scoring threshold. The denominator includes all 43 tasks.

## Force tradeoff

Case 24 went from a skipped landing to a confirmed setting with a simulated peak of 330.2 nN in blind mode. The three recovered practice settings scored 147.0, 437.6 and 336.3 nN, respectively. These are estimates from the synthetic surface. The controller compares predicted force to previous predictions in the same search. It has no absolute sample-specific force limit. A confirmed landing alone does not establish that a fragile sample will be safe or that image quality will hold over a full scan.

## Evidence and reproduction

On December 16, 2026 the ARC checks passed all seven short confirmation tests, the recovery checks and all 15 broader tests. The broader suite includes the practice stress test. Its separate blind imaging test uses a subset and different conditions. See offline_results/broad.log and the four CSV and log pairs. The deliberate refusal of MaxForce in the last test verifies the optional check handles a missing force channel.

The fitted GP used 497 supplied rows aggregated into 320 settings across 43 tasks. ARC's fitted hyperparameters equaled the supplied ones. The controller changes the decision on a retry without retraining. The package includes the verified ARC model. Its SHA-256 is 36ac0dfa767c0bca54e8d691b4a24ddd94dce1bfae0deffcb5abc0c79686ad3d.

The paired replay uses the same seed and synthetic surface for both versions, with 8 degrees of margin lost during fresh landing. Success requires a passed confirmation and a nominal margin of at least 7 degrees. The original branch disables the new proposal. It is replayed when the proposal changes, and identical paths otherwise share the result. Use --replay-all for independent execution of both branches. The extra noise and omission checks reuse surfaces, and all modes share fitted hyperparameters. These are related regression tests. No live or full-size scans were performed.

Run these commands from this file's directory in an environment with Python and NumPy. Choose fresh output filenames for each repeat.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    python -I -B offline.py checks
    python -I -B offline.py broad
    python -I -B offline.py blind --out blind.csv
    python -I -B offline.py practice --out practice.csv
    python -I -B offline.py blind --offset 1000 --out noise.csv
    python -I -B offline.py blind --exclude-task --out omit.csv
