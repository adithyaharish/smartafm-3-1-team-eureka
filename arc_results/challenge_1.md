# Evaluation v6.1, problem 1 (centred scanner travel, 256 lines)

Choice on 12 validation worlds: **ppo** (best PPO ppo:R1:s1, best baseline fixed+reflex@10). Rule: most acceptable validation images, then median fidelity; PPO only if >= baseline images and 2% better.

## Locked test, 24 worlds (scored at 10.0 nN, pixel 0 excluded)

| row | acceptable | eligible | worlds_any_over10 | lines_over10 | wrong_regime_share | median_fidelity_acc_nm | time_per_acceptable_s | mean_time_s | errors |
|---|---|---|---|---|---|---|---|---|---|
| operator | 24 | 24 | 0 | 0 | 0 | 0.716 | 256 | 256 | 0 |
| fixed | 24 | 24 | 0 | 0 | 0 | 0.72 | 256 | 256 | 0 |
| fixed+reflex@10 | 24 | 24 | 0 | 0 | 0 | 0.72 | 256 | 256 | 0 |
| fixed+reflex@op | 24 | 24 | 0 | 0 | 0 | 0.72 | 256 | 256 | 0 |
| bo | 9 | 9 | 15 | 308 | 0 | 3.18 | 683 | 256 | 0 |
| bo+reflex@op | 10 | 10 | 14 | 626 | 0 | 3.23 | 1.51e+03 | 627 | 0 |
| ppo:R2:s0 | 24 | 24 | 0 | 0 | 0 | 0.733 | 149 | 149 | 0 |
| ppo:K4:s3 | 24 | 24 | 0 | 0 | 0 | 0.726 | 154 | 154 | 0 |
| ppo:R1:s1 | 24 | 24 | 0 | 0 | 0 | 0.727 | 150 | 150 | 0 |

bo: the image includes its tuning lines; after tuning only: median fidelity 0.721 nm, lines over 10 nN 176.

bo+reflex@op: the image includes its tuning lines; after tuning only: median fidelity 0.755 nm, lines over 10 nN 527.

## Chosen PPO minus each row (test worlds, paired, bootstrap 95 %)

- operator: acceptable both 24, only PPO 0, only operator 0; fidelity_nm +0.024 [+0.00463, +0.0478]; time_s -106 [-128, -82.2]
- fixed: acceptable both 24, only PPO 0, only fixed 0; fidelity_nm +0.0248 [+0.00515, +0.0514]; time_s -106 [-128, -82.2]
- fixed+reflex@10: acceptable both 24, only PPO 0, only fixed+reflex@10 0; fidelity_nm +0.00939 [+0.00283, +0.0175]; time_s -106 [-126, -81.1]
- fixed+reflex@op: acceptable both 24, only PPO 0, only fixed+reflex@op 0; fidelity_nm +0.00425 [+0.00115, +0.00764]; time_s -106 [-127, -81.5]
- bo: acceptable both 9, only PPO 15, only bo 0; fidelity_nm -2.92 [-3.65, -2.24]; time_s -106 [-127, -80.4]
- bo+reflex@op: acceptable both 10, only PPO 14, only bo+reflex@op 0; fidelity_nm -2.86 [-3.6, -2.16]; time_s -477 [-612, -343]

## Stress true_x3.0_est_x1.0 (acceptable = eligible)

- fixed+reflex@op: acceptable 24/24, lines over 10 nN 0, worst 2.32 nN
- ppo:R1:s1: acceptable 24/24, lines over 10 nN 0, worst 2.32 nN

## Stress true_x10.0_est_x1.0 (acceptable = eligible)

- fixed+reflex@op: acceptable 24/24, lines over 10 nN 0, worst 7.75 nN
- ppo:R1:s1: acceptable 24/24, lines over 10 nN 0, worst 7.72 nN
