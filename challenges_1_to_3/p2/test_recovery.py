"""Deterministic tests of the final retry. Uses no instrument or API."""
from types import SimpleNamespace
import numpy as np
from unittest.mock import patch
import p2_bandit as B
from test_p2_confirmation import LandingTwin

def attempt(ratio=.1, tap=80., failed=None):
    return dict(tap_nm=tap, ratio=ratio, passed=False,
                failed_lines=list(range(8)) if failed is None else failed)

def tracker():
    return SimpleNamespace(probe="AC240",
        confirmations=[attempt(tap=t) for t in (60.,70.,80.)],
        banned=[attempt(tap=t) for t in (60.,70.,80.)],
        obs=[dict(tap_nm=t,ratio=r,phase99=m,rep=100.) for t,r,m in
             [(60.,.1,87.),(90.,.1,87.),(110.,.25,78.)]],
        grid=np.array([[t,r] for t in [60.,70.,80.,90.,110.] for r in [.1,.15,.2,.25]]),
        force_of=lambda o:o["tap_nm"],predict_force=lambda t,r:t/20)

def main():
    b=tracker()
    regular=b.obs[1]
    x=B.recovery_candidate(b,regular)
    assert x["ratio"]==.25 and x["tap_nm"]==80.
    assert "predicted_peak_nN" in x
    b.confirmations=[attempt(),attempt(.25,failed=[0])]
    assert B.recovery_candidate(b,regular)["ratio"]==.15
    b.confirmations[-1].pop("failed_lines")
    assert B.recovery_candidate(b,regular) is regular
    b=tracker()
    b.banned.append(attempt(.25))
    assert B.recovery_candidate(b,regular) is regular
    b=tracker()
    b.predict_force=lambda t,r: 20. if t<100 and r==.25 else 5.
    assert B.recovery_candidate(b,regular) is regular
    b=tracker()
    b.predict_force=lambda t,r: float("nan")
    assert B.recovery_candidate(b,regular) is regular
    b=tracker()
    b.grid=np.array([[90.,.1]])
    assert B.recovery_candidate(b,regular) is regular
    # Even a deliberately forced last proposal cannot bypass confirmation.
    def search(mic,bandit,budget):
        for t in [60.,70.,80.,90.]:
            bandit.observe(t,.1,dict(rep=100.,phase99=80.))
        return 4,SimpleNamespace(id="search")
    for pass_last in [False,True]:
        def defect(run,item):
            if not pass_last or len(tw.store)<4:
                item["data"]["Phase"]["Retrace"][0]=111.
        tw=LandingTwin(defect)
        mic=B.Microscope(tw)
        mic.tune()
        with patch.object(B,"log"),patch.dict(B.CFG,blind=True),patch.object(B,"search",side_effect=search), \
             patch.object(B.Bandit,"best",lambda self:self.obs[len(self.confirmations)]), \
             patch.object(B,"recovery_candidate",return_value=x) as retry:
            s,bandit,lines,runs=B.find_setting(mic,[],None)
            retry.assert_called_once()
            assert len(bandit.confirmations)==4 and lines==36
            assert bool(s)==pass_last
            assert bandit.confirmations[-1]["recovery"]==x["recovery"]
            if s:
                assert s["confirm_run_id"]==runs[-1].id and s["confirm_passed"]
                assert s["tap_nm"]==80. and s["ratio"]==.25
    print("Recovery checks passed")

if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    main()
