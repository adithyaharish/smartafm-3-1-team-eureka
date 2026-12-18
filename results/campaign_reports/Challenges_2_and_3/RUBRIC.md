# Live twin campaign, 2026-12-17 18:43:31

Measurements come from live runs on smartafm.com. Scores are unofficial team estimates. See [summary.json](summary.json) for run folders and IDs.

## Problem 1

Not run in this campaign.

## Problem 2: 5.00 of 5 (stand-in)

| probe | sample | size_nm | repeat | exit | seconds | fid_nm | truth_rms_nm | maxF_judged_nN | medF_nN | p99F_nN | lines_over_cap | repulsive_frac | scan_time_s | lines | points |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AC240 | lamellar | 1000.00 | 1 | 0 | 300 | 2.88 | 5.01 | 105.68 | 54.39 | 66.95 | 32 | 1.00 | 64.00 | 32 | 5.00 |
| AC160 | TipCheck | 1000.00 | 1 | 0 | 422 | 5.23 | 17.76 | 1427.43 | 102.68 | 286.18 | 32 | 1.00 | 64.00 | 32 | 5.00 |

## Problem 3: 2.66 of 5 (stand-in)

| probe | sample | size_nm | repeat | exit | seconds | fid_nm | truth_rms_nm | maxF_judged_nN | medF_nN | p99F_nN | lines_over_cap | repulsive_frac | scan_time_s | lines | attractive_frac | lines_per_s | points |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AC240 | lamellar | 1000.00 | 1 | 0 | 42 | 3.14 | 5.01 | 2.56 | -0.00 | 1.65 | 0 | 0.00 | 10.35 | 32 | 1.00 | 3.09 | 1.64 |
| AC160 | sinusoidal | 1000.00 | 1 | 0 | 40 | 0.58 | 3.57 | 6.93 | 0.80 | 4.56 | 0 | 0.00 | 10.32 | 32 | 1.00 | 3.10 | 3.68 |

## Problem 4

Not run in this campaign.

## Problem 5

Not run in this campaign.

## Total: 7.66 of 10 over the 2 problem(s) run

Stand-in formulas (the organisers have not published theirs); each case scores 0 to 5, a problem is the mean of its cases:
- P1: 0 if the largest MaxForce (pixel 0 of each line left out) is over 10 nN, else 5 x (1 - Height-vs-Truth error / RMS relief of Truth).
- P2: 5 x (repulsive share of the image)^4. The median and 99th-percentile forces are listed but not scored (no published scale).
- P3: 0 unless at least 99 % of the image is attractive and MaxForce stays under 10 nN; else 5 x (1 - error / relief) x sqrt(lines per second / 4).
- P4: 5 x mean of [feedback error no worse than a fixed gain of 20 (ratio capped at 1), the same for trace-retrace, lines to settle (2 or fewer = 1, 10 or more = 0)] minus 0.25 per ringing line.
- P5: 5 x mean of [shape right, 1 - |log2(radius / true radius)|, 1 - |half-angle error| / 15 deg], each from 0 to 1.
