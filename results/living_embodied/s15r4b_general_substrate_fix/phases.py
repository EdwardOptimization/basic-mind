"""Descriptive windows only. The locked 100 comparisons are in analysis.py."""
import runtime
import csv,json
from pathlib import Path
import numpy as np
from pipeline import arms,digest

if __name__=="__main__":
    x=np.load("tmp/records.npy")
    assert digest(x)==json.loads(Path("raw/blind.json").read_text())["sha"][1]
    with open("results/phase_diagnostics.csv","w") as f:
        w=csv.writer(f)
        w.writerow(["arm","from_s","until_s","up","rho","V","sigma2"])
        for i,a in enumerate(arms):
            for m,n in [(50,60),(60,70),(260,270),(290,300),(300,330)]:
                w.writerow([a,m,n,*x[i,:,:,m:n,:].mean((0,1,2))[[3,4,5,7]]])
