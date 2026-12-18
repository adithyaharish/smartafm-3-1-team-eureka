# SmartAFM results · December 17, 2026

These 17 cases were recorded on the SmartAFM digital twin. The scores in the campaign reports are **unofficial team estimates**. Each report explains its scoring formulas.

| Challenge | Campaign reports |
|---|---|
| Challenge 1 | [Image fidelity and peak force](final_P1_P2_P3/campaign_20261217_185715/RUBRIC.md) |
| Challenge 2 | [Repulsive scans](final_P1_P2_P3/campaign_20261217_184331/RUBRIC.md) |
| Challenge 3 | [AC240 and AC160](final_P1_P2_P3/campaign_20261217_184331/RUBRIC.md) · [AC55](final_P1_P2_P3/campaign_20261217_190549/RUBRIC.md) |
| Challenge 4 | [Feedback tuning](final_P4_P5/campaign_20261217_181810/RUBRIC.md) |
| Challenge 5 | [Tip estimates](final_P4_P5/campaign_20261217_175711/RUBRIC.md) |

Each campaign includes a `summary.json` with run IDs and measurements. Follow each `folder` path from the directory containing the JSON file to inspect the controller's `result.json`.

The evaluation used Truth and MaxForce after the scans. The controllers did not use these channels for live decisions. Peak-force evaluation excludes the first pixel of each line. Raw run files use SI units. Tables report nm, nN and seconds.

[Video demonstration notes](video_runs/notes.json) identify one example per challenge. The [recordings](video_runs/) include SmartAFM exports for Challenges 1–4 and the images and estimate for Challenge 5.
