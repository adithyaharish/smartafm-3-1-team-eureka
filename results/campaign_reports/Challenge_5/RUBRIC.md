# Live twin campaign, 2026-12-17 17:57:11

Measurements come from live runs on smartafm.com. Scores are unofficial team estimates. See [summary.json](summary.json) for run folders and IDs.

## Problem 1

Not run in this campaign.

## Problem 2

Not run in this campaign.

## Problem 3

Not run in this campaign.

## Problem 4

Not run in this campaign.

## Problem 5: 3.76 of 5 (stand-in)

| probe | sample | size_nm | true_shape | true_radius_nm | true_half_angle_deg | repeat | exit | seconds | shape | radius_nm | half_angle_deg | half_angle_source | route | confidence | restored | radius_error_pct | points |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AC240 | lamellar | 1000.00 | sphere | 15.00 | 35.00 | 1 | 0 | 186 | sphere | 14.00 | 20.00 | catalogue | g_edges | high | True | -7 | 3.17 |
| AC160 | TipCheck | 1000.00 | punch | 30.00 | 20.00 | 1 | 0 | 242 | punch | 27.34 | 28.95 | measured | g_edges | medium | True | -9 | 3.78 |
| AC240 | stiff/soft | 500.00 | punch | 15.00 | 25.00 | 1 | 0 | 191 | punch | 16.50 | 20.00 | catalogue | g_edges | medium | True | 10 | 4.22 |
| AC240 | TipCheck | 2000.00 | sphere | 40.00 | 15.00 | 1 | 0 | 437 | sphere | 54.00 | 32.43 | measured | g_edges | low | True | 35 | 2.61 |
| AC160 | sinusoidal | 1000.00 | sphere | 7.00 | 20.00 | 1 | 0 | 179 | sphere | 7.00 | 20.00 | catalogue | e_prior | prior | True | 0 | 5.00 |

## Total: 3.76 of 5 over the 1 problem(s) run

Stand-in formulas (the organisers have not published theirs); each case scores 0 to 5, a problem is the mean of its cases:
- P1: 0 if the largest MaxForce (pixel 0 of each line left out) is over 10 nN, else 5 x (1 - Height-vs-Truth error / RMS relief of Truth).
- P2: 5 x (repulsive share of the image)^4. The median and 99th-percentile forces are listed but not scored (no published scale).
- P3: 0 unless at least 99 % of the image is attractive and MaxForce stays under 10 nN; else 5 x (1 - error / relief) x sqrt(lines per second / 4).
- P4: 5 x mean of [feedback error no worse than a fixed gain of 20 (ratio capped at 1), the same for trace-retrace, lines to settle (2 or fewer = 1, 10 or more = 0)] minus 0.25 per ringing line.
- P5: 5 x mean of [shape right, 1 - |log2(radius / true radius)|, 1 - |half-angle error| / 15 deg], each from 0 to 1.
