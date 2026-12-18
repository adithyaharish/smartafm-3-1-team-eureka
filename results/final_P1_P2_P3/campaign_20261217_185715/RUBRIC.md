# Live twin campaign, 2026-12-17 18:57:15

Measurements come from live runs on smartafm.com. Scores are unofficial team estimates. See [summary.json](summary.json) for run folders and IDs.

## Problem 1: 1.82 of 5 (stand-in)

| probe | sample | size_nm | repeat | exit | seconds | fid_nm | truth_rms_nm | maxF_judged_nN | medF_nN | p99F_nN | lines_over_cap | repulsive_frac | scan_time_s | lines | points |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AC240 | lamellar | 1000.00 | 1 | 0 | 116 | 3.06 | 5.01 | 2.04 | -0.00 | 1.30 | 0 | 0.00 | 32.00 | 32 | 1.95 |
| AC160 | TipCheck | 2000.00 | 1 | 0 | 210 | 6.76 | 17.65 | 6.00 | 3.42 | 4.95 | 0 | 0.33 | 64.00 | 32 | 3.08 |
| AC160 | lamellar | 200.00 | 1 | 0 | 168 | 4.58 | 5.00 | 5.83 | -0.00 | 4.91 | 0 | 0.04 | 32.00 | 32 | 0.42 |

## Problem 2

Not run in this campaign.

## Problem 3

Not run in this campaign.

## Problem 4

Not run in this campaign.

## Problem 5

Not run in this campaign.

## Total: 1.82 of 5 over the 1 problem(s) run

Stand-in formulas (the organisers have not published theirs); each case scores 0 to 5, a problem is the mean of its cases:
- P1: 0 if the largest MaxForce (pixel 0 of each line left out) is over 10 nN, else 5 x (1 - Height-vs-Truth error / RMS relief of Truth).
- P2: 5 x (repulsive share of the image)^4. The median and 99th-percentile forces are listed but not scored (no published scale).
- P3: 0 unless at least 99 % of the image is attractive and MaxForce stays under 10 nN; else 5 x (1 - error / relief) x sqrt(lines per second / 4).
- P4: 5 x mean of [feedback error no worse than a fixed gain of 20 (ratio capped at 1), the same for trace-retrace, lines to settle (2 or fewer = 1, 10 or more = 0)] minus 0.25 per ringing line.
- P5: 5 x mean of [shape right, 1 - |log2(radius / true radius)|, 1 - |half-angle error| / 15 deg], each from 0 to 1.
