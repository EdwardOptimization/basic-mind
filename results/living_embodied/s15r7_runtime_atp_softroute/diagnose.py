"""Post hoc descriptive checks on existing data. No reranking for deployment or tests."""
import runtime
from pathlib import Path
from pipeline import dump,check,digest
import numpy as np,json

def compute(rec):
    assert digest(rec)==json.loads(Path('raw/blind.json').read_text())['sha'][1]
    sel=np.load("raw/selection.npz")["scores"]
    base=2*sel[...,:2].sum(-1).mean((2,3))
    tax=base-.25*sel[...,4].mean((2,3))
    result=dict(soft_panel={},lower_D_seed_counts={},remodel_windows={})
    for i in [2,3]:
        result['soft_panel']['ABCD'[i]]=dict(best_with_tax=int(tax[i].argmax()),
           best_without_tax=int(base[i].argmax()),highest_taxed_score=float(tax[i].max()),
           min_taxed_score=float(tax[i].min()))
        result['remodel_windows']['ABCD'[i]]=[float(rec[i,...,l:h,22].mean()) for l,h in [(70,100),(270,300)]]
    for k,j in [('ATP_total',19),('sum_p2',8),('atp_remodel',22),('sigma2',7)]:
        x=rec[...,j].mean(-1).mean(-1)
        result['lower_D_seed_counts'][k]=int((x[3]<x[2]).sum())
    return result

if __name__=="__main__":
    check('frozen','champion','stage2','measured')
    if Path("tmp/records.npy").exists():
        rec=np.load("tmp/records.npy")
    else:
        from pipeline import run,compile_native,blindgenes
        rec=run(compile_native("descriptive"),True,blindgenes())[1]
    dump("results/descriptive.json",compute(rec))
