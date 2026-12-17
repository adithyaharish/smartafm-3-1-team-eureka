"""Offline ARC training for P1, P2 and P3. See README.md for operating details."""
import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
ENGINE = Path("afm31_v61.py")
ACTIONS = dict(R1="rate", R2="ratesp", K4="knobs")
ORDER = {1: ["R2", "K4", "R1"], 3: ["R1", "R2", "K4"]}
STAGES = {"all": [1,2,3], "p1": [1], "p2": [2], "p3": [3], "p13": [1,3]}
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMBA_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
for key in ("AFM_TWIN_KEY","SMARTAFM_API_KEY"):
    os.environ.pop(key, None)
os.environ.update(PYTHONUNBUFFERED="1", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")

def log(s):
    print(time.strftime("%F %T"), s, flush=True)

def cpu_budget():
    n = len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else os.cpu_count() or 1
    limits = [n,100]
    for k in ("SLURM_CPUS_ON_NODE","SLURM_CPUS_PER_TASK","CORES"):
        if os.environ.get(k):
            limits.append(int(os.environ[k]))
    return min(limits)

def load(path):
    return json.loads(path.read_text(encoding="utf8"))

def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n",encoding="utf8")
    tmp.replace(path)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def run(logfile,*args):
    cmd = [sys.executable,"-u",*map(str,args)]
    with logfile.open("w",encoding="utf8") as fh:
        print(subprocess.list2cmdline(cmd),file=fh,flush=True)
        status = subprocess.run(cmd,stdout=fh,stderr=subprocess.STDOUT).returncode
    if status:
        tail = logfile.read_text(encoding="utf8",errors="replace")[-1400:]
        raise RuntimeError(f"Exit {status} in {logfile}\n{tail}")

def grid(t):
    return Path("eval_v5")/f"grid_t{t}_L10_v5.json"

def seed_dir(t,v,s):
    return base/f"p{t}"/"runs"/v/f"v6_t{t}_L10_s{s}"

def valid_actor(d,t,v,s):
    for loc in (d,d/"best_ckpt"):
        info = load(loc/"train.json")
        actor = load(loc/"actor.json")
        expect = dict(task=t, actions=ACTIONS[v], seed=s, steps=a.steps, envs=envs,
                      v6=True, limit_nN=8, worlds="v5", fidelity="dilated", obs_force="estimate")
        if any(info.get(k)!=val for k,val in expect.items()):
            raise ValueError(f"Inconsistent task or profile at {loc}")
        if not actor.get("layers") or actor.get("action_set")!=ACTIONS[v]:
            raise ValueError(f"Invalid actor at {loc}")
        json.dumps(actor, allow_nan=False)
    if load(d/"ckpt_evals.json")["evals"][-1]["steps"] < a.steps:
        raise ValueError(f"Last checkpoint is incomplete at {d}")

def trainer(t,v,s):
    d = seed_dir(t,v,s)
    label = f"P{t} {v} seed {s}"
    if d.exists():
        valid_actor(d,t,v,s)
        log(f"Verified {label}, skipping")
        return
    tmp = d.with_name(d.name+f".partial-{time.time_ns()}")
    tmp.mkdir(parents=True)
    log(f"Starting {label}")
    run(tmp/"train.log",ENGINE,"train","--task",t,"--worlds","v5","--v6","--limit",8,
        "--start-json",grid(t),"--steps",a.steps,"--envs",envs,"--ckpt-procs",min(2,cores),
        "--seed",s,"--device","cpu","--actions",ACTIONS[v],"--out",tmp)
    valid_actor(tmp,t,v,s)
    tmp.rename(d)
    log(f"Completed {label}")

def p2():
    folder = base/"p2"
    if (folder/"fit_summary.json").exists():
        info=load(folder/"fit_summary.json")
        if sha(folder/"p2_model.json")==info["model_sha256"]:
            log("Verified P2 fit, skipping")
            return
        raise ValueError("P2 output changed. Choose a fresh --tag.")
    log("Starting P2 confirmation checks and offline GP fit")
    # A private working copy keeps the supplied model and data immutable.
    tmp = folder/f"work-{time.time_ns()}"
    tmp.mkdir()
    for name in ("p2_bandit.py","p2_seed_data.csv","test_p2_confirmation.py"):
        shutil.copyfile(Path("p2")/name,tmp/name)
    run(folder/"confirmation.log",tmp/"test_p2_confirmation.py")
    run(folder/"fit.log",tmp/"p2_bandit.py","fit","--seed",0)
    model = load(tmp/"p2_model.json")
    ref = load(Path("p2/p2_model.json"))
    json.dumps(model,allow_nan=False)
    if model["rows"]<1 or model["tasks"]<1 or set(model["hyper"])!=set(ref["hyper"]):
        raise ValueError("Empty or malformed P2 fit")
    model_path = folder/"p2_model.json"
    (tmp/"p2_model.json").replace(model_path)
    write(folder/"fit_summary.json",dict(rows=model["rows"],tasks=model["tasks"],seed=0,
        trials=300,loglik=model["loglik"],model_sha256=sha(model_path),
        max_abs_hyper_change_vs_supplied=max(abs(x-ref["hyper"][k]) for k,x in model["hyper"].items()),
        evaluation="Training fit only. No new scans or full-size validation."))
    log(f"P2 done with {model['rows']} settings and {model['tasks']} task labels. See {model_path}")

def evaluate(t):
    folder=base/f"p{t}"
    for v in ORDER[t]:
        for s in range(a.seeds):
            valid_actor(seed_dir(t,v,s),t,v,s)
    out=folder/"evaluation"
    report=out/f"t{t}"/"eval61.json"
    if not (out/"complete.json").exists():
        log(f"P{t} validation, locked test and stress comparison")
        run(folder/"eval.log",ENGINE,"eval61","--problem",t,"--grid",grid(t),
            "--runs",folder/"runs","--variants",*ORDER[t],"--expect-seeds",a.seeds,
            "--travel","centred","--procs",cores,"--out",out)
        rep=load(report)
        if rep["problems"] or rep["travel"]!="centred" or len(rep["test_worlds"])!=24:
            raise ValueError(f"Incomplete P{t} evaluation")
        write(out/"complete.json",dict(sha256=sha(report)))
    if sha(report)!=load(out/"complete.json")["sha256"]:
        raise ValueError("Evaluation report changed")
    log(f"P{t} evaluation finished. Read {report.with_name('SUMMARY.md')}")

def legacy_running():
    if not a.share_pid:
        return False
    try:
        raw=Path(f"/proc/{a.share_pid}/cmdline").read_bytes().split(b"\0")
        return any(Path(os.fsdecode(x)).name=="run_v6_direct.sh" for x in raw)
    except FileNotFoundError:
        return False

def package():
    dest=base/("P"+"".join(map(str,tasks))+"_results.zip")
    with zipfile.ZipFile(dest.with_suffix(".tmp"),"w",zipfile.ZIP_DEFLATED) as out:
        for t in tasks:
            for f in sorted((base/f"p{t}").rglob("*")):
                if any(".partial-" in x or x.startswith("work-") for x in f.parts):
                    continue
                if f.is_file() and f.suffix in (".json",".md",".log"):
                    out.write(f,f.relative_to(base).as_posix())
    dest.with_suffix(".tmp").replace(dest)
    log(f"ALL DONE. Results saved in {dest}")

def main():
    log(f"Python {sys.executable}, {cores} CPUs, {envs} environments per PPO trainer")
    jobs = [(t,ORDER[t][i],s) for s in range(a.seeds) for i in range(3) for t in rl]
    log(f"{len(jobs)} PPO jobs at {a.steps} steps, P2 fit {2 in tasks}, max {slots} trainers")
    if a.plan:
        for t,v,s in jobs:
            print(t, v, ACTIONS[v], s, seed_dir(t,v,s))
        return
    if a.share_pid and not Path("/proc/self/cmdline").exists():
        raise SystemExit("--share-pid requires Linux")
    if a.share_pid and Path(f"/proc/{a.share_pid}").exists() and not legacy_running():
        raise SystemExit("The supplied PID does not name run_v6_direct.sh. Check the old launcher PID.")
    with contextlib.ExitStack() as stack:
        for t in tasks:
            path=base/f"p{t}"
            path.mkdir(parents=True,exist_ok=True)
            if os.name=="posix":
                import fcntl
                lock=stack.enter_context((path/".lock").open("a"))
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    raise SystemExit(f"P{t} already active under {base}")
            files = [ENGINE,grid(t)] if t!=2 else [Path("p2")/x for x in
                ["p2_bandit.py","p2_seed_data.csv","test_p2_confirmation.py","p2_model.json"]]
            config = dict(task=t,files={str(p):sha(p) for p in files})
            if t!=2:
                config.update(steps=a.steps,seeds=a.seeds,envs=envs,travel="centred",
                              operating_limit_nN=8,score_limit_nN=10,variants=ORDER[t])
            cfg=path/"config.json"
            if cfg.exists() and load(cfg)!=config:
                raise SystemExit(f"Different configuration in {path}. Use a fresh --tag.")
            write(cfg,config)
        if rl:
            log("Checking dependencies and v6.1 controller")
            path=base/f"p{rl[0]}"
            run(path/"env.log","-c","import numba,torch,stable_baselines3,gymnasium,numpy; print(numba.__version__,torch.__version__,stable_baselines3.__version__,gymnasium.__version__,numpy.__version__)")
            run(path/"controller.log",ENGINE,"test")
            log("Controller checks passed")
        failures=[]
        with ThreadPoolExecutor(max_workers=slots+1) as pool:
            active={}
            if 2 in tasks:
                active[pool.submit(p2)]=2
            previous=None
            while jobs or active:
                old=legacy_running()
                allowance=min(slots,2) if old else slots
                if 2 in active.values() and not old:
                    allowance=min(allowance, max(0,(cores-1)//10))
                if old and cores<90:
                    allowance=0
                if jobs and previous!=allowance:
                    log(f"Trainer limit {allowance}. Original v6 launcher active = {old}")
                    previous=allowance
                while jobs and not failures and sum(t!=2 for t in active.values())<allowance:
                    j=jobs.pop(0)
                    active[pool.submit(trainer,*j)]=j[0]
                if failures:
                    jobs.clear()
                if not active:
                    if jobs:
                        time.sleep(15)
                    continue
                for f in wait(active,timeout=30,return_when=FIRST_COMPLETED).done:
                    t=active.pop(f)
                    try:
                        f.result()
                    except Exception as e:
                        failures.append(f"P{t}: {e}")
                        log(failures[-1])
        if failures:
            raise SystemExit("Run incomplete. Inspect the failed logs and relaunch with the same tag.")
        if rl and legacy_running():
            log("Waiting for original v6 to finish before the full CPU evaluation")
            while legacy_running():
                time.sleep(30)
        for t in rl:
            evaluate(t)
        package()

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",nargs="?",choices=STAGES,default="all")
    ap.add_argument("--seeds",type=int,default=5)
    ap.add_argument("--steps",type=int,default=300000)
    ap.add_argument("--tag",default="main")
    ap.add_argument("--share-pid",type=int,help="PID of the active bash run_v6_direct.sh in the same 100-CPU allocation")
    ap.add_argument("--plan",action="store_true")
    a=ap.parse_args()
    if not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]*",a.tag):
        ap.error("Use a simple run name for --tag.")
    cores=cpu_budget()
    if min(cores,a.seeds,a.steps)<1 or (a.share_pid is not None and a.share_pid<=0):
        ap.error("Use positive counts.")
    base=Path("results")/a.tag
    tasks=STAGES[a.stage]
    rl=[t for t in tasks if t!=2]
    envs=min(8,max(1,cores-2))
    slots=max(1,cores//10)
    main()
