"""Offline test driver. Use python -I -B offline.py --help."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys
import types

ROOT = Path(__file__).resolve().parent

def deny_network(event, args):
    if event.startswith(("socket.", "subprocess.", "os.system", "os.spawn", "os.exec", "os.startfile")):
        raise PermissionError("Disabled in offline tests: "+event)

class LocalOnly:
    def __init__(self):
        self.headers = {}
    def request(self,*args,**kwargs):
        raise RuntimeError("No web client in offline tests")

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def bind(results):
    """Bind a verified ARC fit to this isolated release only."""
    src=results/"p2_model.json"
    summary=json.loads((results/"fit_summary.json").read_text())
    config=json.loads((results/"config.json").read_text())
    expected=next(v for k,v in config["files"].items() if Path(k).name=="p2_seed_data.csv")
    if digest(ROOT/"p2_seed_data.csv")!=expected or digest(src)!=summary["model_sha256"]:
        raise ValueError("Model or seed CSV does not match the original fit manifest")
    dest=ROOT/"p2_model.json"
    reference=json.loads(dest.read_text())
    fit=json.loads(src.read_text())
    if (fit["rows"],fit["tasks"])!=(320,43) or fit["hyper"].keys()!=reference["hyper"].keys():
        raise ValueError("Wrong GP schema or sample count")
    json.dumps(fit,allow_nan=False)
    delta=max(abs(fit["hyper"][k]-v) for k,v in reference["hyper"].items())
    if digest(dest)!=digest(src):
        backup=ROOT/"supplied_model.json"
        if not backup.exists():
            with backup.open("xb") as fh:
                fh.write(dest.read_bytes())
        tmp=ROOT/"verified_fit.tmp"
        with tmp.open("xb") as fh:
            fh.write(src.read_bytes())
        if digest(tmp)!=summary["model_sha256"]:
            raise ValueError("Copy error")
        tmp.replace(dest)
    print("Verified model",digest(dest))
    print("rows",fit["rows"],"tasks",fit["tasks"],"largest absolute hyperparameter difference",delta)

if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    sys.addaudithook(deny_network)
    sys.modules["requests"]=types.SimpleNamespace(Session=LocalOnly)
    sys.path.insert(0,str(ROOT))
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["bind","checks","broad","blind","practice"])
    p.add_argument("--fit",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--offset",type=int,default=0)
    p.add_argument("--exclude-task",action="store_true")
    p.add_argument("--replay-all",action="store_true")
    a=p.parse_args()
    if a.mode=="bind":
        if not a.fit:
            p.error("Supply --fit PATH_TO_RESULTS_P2")
        bind(a.fit)
    elif a.mode=="checks":
        runpy.run_path(str(ROOT/"test_p2_confirmation.py"),run_name="__main__")
        runpy.run_path(str(ROOT/"test_recovery.py"),run_name="__main__")
    elif a.mode=="broad":
        runpy.run_path(str(ROOT/"test_p2_bandit.py"),run_name="__main__")
    else:
        import compare_landings as replay
        replay.B.log=lambda *args:None
        a.modes=[a.mode]
        a.loss=8.
        if not a.out:
            p.error("Use --out NEW_FILE.csv")
        with a.out.open("x",encoding="utf8",newline="") as out:
            replay.assess(a,out)
