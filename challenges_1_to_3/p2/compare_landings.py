"""Paired practice landing replay. No scans, HTTP calls or instrument keys.
Run python compare_landings.py --out new.csv . Each row is one fake task.
The simulator's hidden surface is used only for scoring after the attempts.
"""
import argparse
import csv
import statistics
from collections import Counter
from unittest.mock import patch

import p2_bandit as B
from p2_fake_twin import FakeTwin, load_surfaces
from test_p2_bandit import JudgedTwin


def run_one(task, surfaces, rows, hyper, blind, seed, loss, recovery):
    twin_type = JudgedTwin if blind else FakeTwin
    twin = twin_type(task=task, surfaces=surfaces, seed=seed, fresh_loss=loss)
    mic = B.Microscope(twin)
    mic.tune()
    with patch.dict(B.CFG, blind=blind), patch.object(B, "recovery_candidate", recovery):
        setting, b, used, _ = B.find_setting(mic, rows, hyper)
    if setting is not None:
        assert b.confirmations[-1]["passed"] and setting["confirm_run_id"] == b.confirmations[-1]["run_id"]
        assert setting["confirm_lines"] == B.CFG["confirm_lines"]
    if blind:
        assert all("peak_nN" not in obs for obs in b.obs)
    assert used <= B.CFG["search_lines"]+4*B.CFG["confirm_lines"]
    return setting, b, used


def score(result, surface, loss):
    w, b, used = result
    flags = '|'.join(str(len(r.get('failed_lines', []))) for r in b.confirmations)
    if w is None:
        return dict(held=0, status="skipped", lines=used, failed_line_counts=flags,
                    tap_nm=None, ratio=None, margin_deg=None, synthetic_peak_nN=None)
    margin, _, force = surface(w["tap_nm"], w["ratio"])
    # At loss=8 this is the original regression's margin >= 7 rule.
    return dict(held=int(margin >= loss-1), status="confirmed", lines=used, failed_line_counts=flags,
                tap_nm=w["tap_nm"], ratio=w["ratio"], margin_deg=margin, synthetic_peak_nN=force)


def assess(args, out):
    surfaces = load_surfaces()
    data, hyper = B.load_data(), B.load_hyper()
    writer = None
    for mode in args.modes:
        counts = Counter()
        for i,(task,surface) in enumerate(surfaces.items()):
            rows = data if not args.exclude_task else [r for r in data if r["task"] != task[1]]
            trial = (task,surfaces,rows,hyper,mode=="blind",i+args.offset,args.loss)
            new = run_one(*trial, B.recovery_candidate)
            branch = next((r["recovery"] for r in new[1].confirmations if r.get("recovery")), "")
            # The candidate changes only the last proposal. When that code path
            # was unused, both algorithms are identical. --replay-all runs both.
            old = run_one(*trial, lambda b,w:w) if args.replay_all or branch else new
            before, after = score(old,surface,args.loss), score(new,surface,args.loss)
            # Diagnostic only. This maximum ignores first-line transients and noise.
            maximum = max(surface(t,r)[0] for t,r in new[1].grid)
            row = dict(mode=mode,case=i,probe=task[0],task=task[1],seed=i+args.offset,
                       fresh_loss=args.loss,exclude_task=args.exclude_task,
                       max_nominal_margin_deg=maximum,recovery=branch)
            for label, result in (("before",before), ("after",after)):
                row.update({label+"_"+k:v for k,v in result.items()})
                counts[label]+=result["held"]
                counts[label+"_stops"]+=result["status"]=="skipped"
            if writer is None:
                writer = csv.DictWriter(out,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            out.flush()
            if branch:
                print(mode,i,branch,before["held"],"->",after["held"],flush=True)
        print(mode,len(surfaces),dict(counts),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True)
    p.add_argument("--modes",nargs="+",choices=["blind","practice"],default=["blind","practice"])
    p.add_argument("--offset",type=int,default=0)
    p.add_argument("--loss",type=float,default=8.)
    p.add_argument("--exclude-task",action="store_true",help="omit the evaluated task from GP prior rows, retain the shared hyperparameters")
    p.add_argument("--replay-all",action="store_true")
    args = p.parse_args()
    with open(args.out,"x",encoding="utf8",newline="") as out, patch.object(B,"log",lambda *a:None):
        assess(args, out)
