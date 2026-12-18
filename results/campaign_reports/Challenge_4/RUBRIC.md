# Live twin campaign, 2026-12-17 18:18:10

Measurements come from live runs on smartafm.com. Scores are unofficial team estimates. See [summary.json](summary.json) for run folders and IDs.

## Problem 1

Not run in this campaign.

## Problem 2

Not run in this campaign.

## Problem 3

Not run in this campaign.

## Problem 4: 4.37 of 5 (stand-in)

| probe | sample | size_nm | loaded_gain | repeat | exit | seconds | error_rms_pm | trace_retrace_pm | settle_line | ringing_lines | start_gain | final_gain | fixed20_error_pm | fixed20_trace_retrace_pm | points |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AC240 | lamellar | 1000.00 | 80.00 | 1 | 0 | 180 | 80.10 | 230.08 | 1 | 0 | 20.00 | 27.17 | 105.88 | 275.59 | 5.00 |
| AC240 | TipCheck | 1000.00 | 5.00 | 1 | 0 | 222 | 385.62 | 1409.27 | 18 | 1 | 20.00 | 16.06 | 341.34 | 1589.37 | 2.73 |
| AC160 | lamellar | 200.00 | 60.00 | 1 | 0 | 174 | 87.90 | 373.56 | 2 | 0 | 20.00 | 20.00 | 87.26 | 370.36 | 4.97 |
| AC160 | sinusoidal | 500.00 | 30.00 | 1 | 0 | 174 | 35.45 | 76.05 | 3 | 0 | 20.00 | 20.81 | 36.78 | 77.67 | 4.79 |

## Problem 5

Not run in this campaign.

## Total: 4.37 of 5 over the 1 problem(s) run

Stand-in formulas (the organisers have not published theirs); each case scores 0 to 5, a problem is the mean of its cases:
- P1: 0 if the largest MaxForce (pixel 0 of each line left out) is over 10 nN, else 5 x (1 - Height-vs-Truth error / RMS relief of Truth).
- P2: 5 x (repulsive share of the image)^4. The median and 99th-percentile forces are listed but not scored (no published scale).
- P3: 0 unless at least 99 % of the image is attractive and MaxForce stays under 10 nN; else 5 x (1 - error / relief) x sqrt(lines per second / 4).
- P4: 5 x mean of [feedback error no worse than a fixed gain of 20 (ratio capped at 1), the same for trace-retrace, lines to settle (2 or fewer = 1, 10 or more = 0)] minus 0.25 per ringing line.
- P5: 5 x mean of [shape right, 1 - |log2(radius / true radius)|, 1 - |half-angle error| / 15 deg], each from 0 to 1.
