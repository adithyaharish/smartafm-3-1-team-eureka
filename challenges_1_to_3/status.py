"""Read local artifacts only. Partial directories may belong to interrupted runs."""
from pathlib import Path
from collections import Counter
import json, sys, time, re
tag=sys.argv[1] if len(sys.argv)>1 else "main"
if not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]*",tag):
    raise SystemExit("Invalid tag")
root=Path(__file__).resolve().parent/"results"/tag
print(time.strftime("%Y-%m-%d %H:%M:%S"),tag)
for t in (1,2,3):
    p=root/f"p{t}"
    cfg=p/"config.json"
    if not cfg.exists():
        print(f"P{t} no configuration yet")
        continue
    if t==2:
        model=p/"fit_summary.json"
        print("P2", "fit complete" if model.exists() else "fit not complete",
              " | ".join(f"{f.name} {f.stat().st_size} bytes" for f in p.glob("*.log")))
        continue
    c=json.loads(cfg.read_text())
    counts=Counter()
    partial=[]
    goal=c["steps"]
    progress=0
    for v in c["variants"]:
        for s in range(c["seeds"]):
            d=p/"runs"/v/f"v6_t{t}_L10_s{s}"
            if (d/"train.json").exists() and (d/"actor.json").exists():
                counts["done"]+=1
                progress+=goal
                continue
            attempts=sorted(d.parent.glob(d.name+".partial-*"))
            if not attempts:
                counts["pending"]+=1
                continue
            w=attempts[-1]
            logs=list(w.glob("monitor_*.csv"))
            n=0
            for f in logs:
                with f.open() as h:
                    for row in h:
                        a=row.split(",")
                        if len(a)>2 and a[1].isdigit():
                            n+=int(a[1])
            last=max([f.stat().st_mtime for f in logs] or [w.stat().st_mtime])
            progress+=min(goal,n)
            partial.append(f"  {v} s{s} {n:,}/{goal:,} logged steps, updated {int(time.time()-last)}s ago")
    total=c["seeds"]*len(c["variants"])
    print(f"P{t} {counts['done']}/{total} done, {len(partial)} partial, {counts['pending']} pending, {progress/(goal*total):.2%} of target, evaluation complete = {(p/'evaluation/complete.json').exists()}")
    for line in partial:
        print(line)
