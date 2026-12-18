# SmartAFM results · December 17, 2026

These 17 cases were recorded on the SmartAFM digital twin. The scores in the campaign reports are **unofficial team estimates**. Each report explains its scoring formulas.

| Challenge | Recorded runs | Campaign reports |
|---|---:|---|
| [Challenge 1 — Image fidelity](Challenge_1/RESULTS.md) | 3 | [Challenge 1](campaign_reports/Challenge_1/RUBRIC.md) |
| [Challenge 2 — Stable repulsive imaging](Challenge_2/RESULTS.md) | 2 | [Challenges 2 and 3](campaign_reports/Challenges_2_and_3/RUBRIC.md) |
| [Challenge 3 — Fast attractive imaging](Challenge_3/RESULTS.md) | 3 | [Challenge 3 AC55](campaign_reports/Challenge_3_AC55/RUBRIC.md) · [Challenges 2 and 3](campaign_reports/Challenges_2_and_3/RUBRIC.md) |
| [Challenge 4 — Feedback tuning](Challenge_4/RESULTS.md) | 4 | [Challenge 4](campaign_reports/Challenge_4/RUBRIC.md) |
| [Challenge 5 — Blind tip estimation](Challenge_5/RESULTS.md) | 5 | [Challenge 5](campaign_reports/Challenge_5/RUBRIC.md) |

Each campaign includes a `summary.json` containing evaluation measurements and references to the corresponding experiment folders. Individual run IDs are available in the campaign summaries or recorded acquisition files. Follow each `folder` path from the directory containing the JSON file to inspect the controller's `result.json`.

Evaluation was performed after execution using challenge-specific metrics, including ground-truth surface data, measured forces, feedback performance and known tip geometry. The controllers do not access ground-truth channels for live control decisions.

Judged peak-force evaluation excludes the first pixel of each scan line. Raw run files use SI units. Evaluation tables indicate the units for each measurement.

[Video demonstration notes](video_runs/notes.json) identify one example per challenge. The [recordings](video_runs/) include SmartAFM exports for Challenges 1–4 and the images and estimate for Challenge 5.
