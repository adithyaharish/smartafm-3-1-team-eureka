# Evaluation v6.1, problem 3 (centred scanner travel, 256 lines)

Choice on 12 validation worlds: **baseline** (best PPO ppo:R1:s0, best baseline fixed+reflex@10). Rule: most acceptable validation images, then time per acceptable image; PPO only if >= baseline images and 2% better.

## Locked test, 24 worlds (scored at 10.0 nN, pixel 0 excluded)

| row | acceptable | eligible | worlds_any_over10 | lines_over10 | wrong_regime_share | median_fidelity_acc_nm | time_per_acceptable_s | mean_time_s | errors |
|---|---|---|---|---|---|---|---|---|---|
| operator | 24 | 24 | 0 | 0 | 0 | 0.716 | 256 | 256 | 0 |
| fixed | 23 | 24 | 0 | 0 | 0 | 0.712 | 136 | 130 | 0 |
| fixed+reflex@10 | 24 | 24 | 0 | 0 | 0 | 0.72 | 130 | 130 | 0 |
| fixed+reflex@op | 24 | 24 | 0 | 0 | 0 | 0.72 | 130 | 130 | 0 |
| bo | 0 | 3 | 21 | 525 | 0.0466 | nan | inf | 130 | 0 |
| bo+reflex@op | 0 | 10 | 14 | 492 | 0.0805 | nan | inf | 438 | 0 |
| ppo:R1:s0 | 18 | 24 | 0 | 0 | 0 | 1 | 144 | 108 | 0 |
| ppo:R2:s3 | 18 | 24 | 0 | 0 | 0 | 1.02 | 152 | 114 | 0 |
| ppo:K4:s0 | 9 | 24 | 0 | 0 | 0 | 2.69 | 275 | 103 | 0 |

bo: the image includes its tuning lines; after tuning only: median fidelity 0.983 nm, lines over 10 nN 354.

bo+reflex@op: the image includes its tuning lines; after tuning only: median fidelity 0.775 nm, lines over 10 nN 350.

## Chosen PPO minus each row (test worlds, paired, bootstrap 95 %)

- operator: acceptable both 18, only PPO 0, only operator 6; fidelity_nm +0.0528 [+0.0177, +0.0936]; time_s -148 [-159, -134]
- fixed: acceptable both 17, only PPO 1, only fixed 6; fidelity_nm +0.026 [-0.013, +0.0691]; time_s -22.2 [-32.3, -8.85]
- fixed+reflex@10: acceptable both 18, only PPO 0, only fixed+reflex@10 6; fidelity_nm +0.0208 [+0.00577, +0.04]; time_s -22.2 [-31.9, -8.29]
- fixed+reflex@op: acceptable both 18, only PPO 0, only fixed+reflex@op 6; fidelity_nm +0.0208 [+0.00543, +0.0405]; time_s -22.2 [-31.8, -9.14]
- bo: acceptable both 0, only PPO 18, only bo 0; fidelity_nm -3.6 [-4.83, -2.71]; time_s -22.2 [-31.9, -8.17]
- bo+reflex@op: acceptable both 0, only PPO 18, only bo+reflex@op 0; fidelity_nm -2.73 [-3.45, -2.09]; time_s -330 [-472, -197]

## Stress true_x3.0_est_x1.0 (acceptable = eligible)

- fixed+reflex@op: acceptable 24/24, lines over 10 nN 0, worst 1.49 nN
- ppo:R1:s0: acceptable 24/24, lines over 10 nN 0, worst 1.58 nN

## Stress true_x10.0_est_x1.0 (acceptable = eligible)

- fixed+reflex@op: acceptable 24/24, lines over 10 nN 0, worst 4.97 nN
- ppo:R1:s0: acceptable 24/24, lines over 10 nN 0, worst 5.26 nN
