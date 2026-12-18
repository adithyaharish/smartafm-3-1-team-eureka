# SmartAFM results · December 17, 2026

These 17 cases were recorded on the SmartAFM digital twin. The scores in the campaign reports are **unofficial team estimates**. Each report explains its scoring formulas.

| Challenge | Recorded runs | Campaign reports |
|---|---:|---|
| [Challenge 1 — Image fidelity](Challenge_1/RESULTS.md) | 3 | [Challenge 1](campaign_reports/Challenge_1/RUBRIC.md) |
| [Challenge 2 — Stable repulsive imaging](Challenge_2/RESULTS.md) | 2 | [Challenges 2 and 3](campaign_reports/Challenges_2_and_3/RUBRIC.md) |
| [Challenge 3 — Fast attractive imaging](Challenge_3/RESULTS.md) | 3 | [Challenge 3 AC55](campaign_reports/Challenge_3_AC55/RUBRIC.md) · [Challenges 2 and 3](campaign_reports/Challenges_2_and_3/RUBRIC.md) |
| [Challenge 4 — Feedback tuning](Challenge_4/RESULTS.md) | 4 | [Challenge 4](campaign_reports/Challenge_4/RUBRIC.md) |
| [Challenge 5 — Blind tip estimation](Challenge_5/RESULTS.md) | 5 | [Challenge 5](campaign_reports/Challenge_5/RUBRIC.md) |

Each campaign includes a `summary.json` with run IDs and measurements. Follow each `folder` path from the directory containing the JSON file to inspect the controller's `result.json`.

The evaluation used Truth and MaxForce after the scans. The controllers did not use these channels for live decisions. Peak-force evaluation excludes the first pixel of each line. Raw run files use SI units. Tables report nm, nN and seconds.

[Video demonstration notes](video_runs/notes.json) identify one example per challenge. The [recordings](video_runs/) include SmartAFM exports for Challenges 1–4 and the images and estimate for Challenge 5.
