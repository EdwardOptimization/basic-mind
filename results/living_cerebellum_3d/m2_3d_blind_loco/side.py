from run_m2 import *

with t.no_grad():
    for name in names:
        errors = []
        side = []
        for k in range(12):
            b, d = babble(name, 1, k)
            errors.append(abs(d["A"] - d["K"]).sum())
            side.append(d["F"][d["idx"].argsort(), 2][::2])
        print(name, sum(errors), np.round(side, 3) if name in names[-2:] else "")
