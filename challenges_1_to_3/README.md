# ARC | Fresh P1 and P3 training and an offline P2 refit

Use a CPU compute session. This launcher does not contact SmartAFM, install packages, submit another allocation or stop another job. It uses the v6.1 simulator and the two v5 grid starting settings. It never reads old v6 policies. P5 is separate.

## Recovery edition for future runs

If training is underway, leave it running. No restart or new training is needed to use the recovery controller. The new entry point is p2/p2_bandit.py. The fourth attempt can propose a different setting after repeated failed landings. Each accepted setting must still pass the complete eight-line confirmation. See p2/README.md for independent offline checks and how to reuse an existing fit in a separate copy. Never replace files in a running training directory.

## Run once from home

    unzip -n AFM_ARC_P123_recovery.zip
    cd ~/AFM_ARC_P123_recovery
    bash run_arc.sh all --plan

In a free allocation launch once with

    nohup bash run_arc.sh all >> main.log 2>&1 < /dev/null &
    tail -f main.log

For the existing 100-CPU session with 10 old v6 trainers, check the original launcher PID with the first command below. Use the next command **instead of** the free-allocation command. Replace PID with the number of the original bash launcher. If already started, just inspect main.log.

    pgrep -au "$USER" -f '^bash (\./)?run_v6_direct[.]sh'
    nohup nice -n 10 bash run_arc.sh all --share-pid PID >> main.log 2>&1 < /dev/null &

This option limits the new run to two PPO trainers while the original launcher is active, then scales to up to ten. It waits for the old launcher before full evaluation. The limit is a scheduling heuristic for this specific allocation. CPU competition can slow both runs. The launcher cannot reserve CPUs. nohup does not extend the SLURM time limit. Inspect the running job with squeue -j "$SLURM_JOB_ID".

## Run each problem independently

Use just one of the following commands in the package directory if you want an individual stage. Avoid launching duplicate copies.

    bash run_arc.sh p1
    bash run_arc.sh p2
    bash run_arc.sh p3
    bash run_arc.sh p13

Set AFM_PYTHON to an absolute Python path to override the search in ~/envs/afm31 and ~/envs/afm31_tinker. P1 and P3 use Python 3.10+, NumPy, Numba, Gymnasium, PyTorch and Stable-Baselines3. P2 fit uses NumPy. Set CORES to cap the CPU budget. An alternative size or fresh rerun can use e.g. bash run_arc.sh p1 --tag trial --seeds 1 --steps 25000. Evaluation still runs the full validation, test and stress comparisons.

## What runs

- P1 aims for tracking fidelity. P3 targets time per acceptable image. Each gets 5 seeds for each of R1 (rate), R2 (rate and setpoint) and K4 (rate, setpoint, free amplitude and integral gain). Each is a fresh PPO policy with a target of 300,000 steps. SB3 rounds up to the end of a rollout. On 100 CPUs there are 8 environments per trainer. Checkpoints are scored every 25,000 steps and at the end.
- The v6 profile flag selects the original reward and exploration settings within the v6.1 code. The corrected scanner is centred and recovers from deep contact. The operating limit is 8 nN. The old L10 directory names support the existing evaluator, which scores at 10 nN. Final evaluation uses 12 selection worlds and 24 locked test worlds plus stress tests. It compares operator, fixed, fixed plus reflexes, BO, BO with reflexes and the best validation seed of each PPO variant. A baseline or no qualifying policy can win. P3 thresholds of 5% repulsive pixels and 5% fidelity tolerance are project assumptions.
- P2 runs the seven confirmation checks, then fits GP hyperparameters on a copy of the 497 supplied rows aggregated to 320 settings and 43 task labels. It uses the fixed P2 controller and 300 fit trials with seed 0. Reusing the same labels reproduces the supplied fit. There are no new scans. See p2/RECOVERY_RESULTS.md for the synthetic test results and limits. The P2 stage fits the model only. The recovery logic runs when the controller selects a setting.
- Use the launcher for offline work. The upstream source files include additional live commands that are never called by it. No full-size P2 validation or live instrument execution occurs.

## Inspect and resume

    tail -n 25 main.log
    bash run_arc.sh status

Output is in results/main or results/TAG. P1 and P3 have separate runs and evaluation/t1 or evaluation/t3 folders. Read SUMMARY.md and eval61.json. P2's p2_model.json and fit_summary.json sit in p2 under the result folder. For downstream P2 inference use the fitted model alongside the same p2_seed_data.csv and controller. Original inputs remain untouched.

If interrupted, rerun the same command after confirming the process has stopped. Verified finished seeds are skipped. Incomplete seeds restart from scratch in new partial directories. Change the tag when changing a configuration. Logs and exported JSON actors, including checkpoints, go into results/main/P123_results.zip after all requested stages succeed. Binary checkpoints and per-worker monitor logs stay on ARC. Keep the run directory until you have copied the results. No final instrument weights are installed automatically.
