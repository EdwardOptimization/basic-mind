import runtime,ctypes as ct,subprocess,numpy as np,json
from pathlib import Path
from gates import genes,ptr
def check(lib):
    g=genes()
    g[2:,70]=-4 # branch test only, excluded from the benchmark, selection and the population
    rows={}
    for a in (2,3):
        for M in (4,8,16,32,64):
            times=np.zeros(M,'i')
            lib.recruit(a,M,ptr(g[a]),ptr(times))
            times=times[times>=0]
            assert times[0]==0 and (np.diff(times)>=50).all()
            rows[f'{"ABCD"[a]}{M}']=times.tolist()
    return rows
if __name__=='__main__':
    subprocess.run(['bash','build.sh','recruitment','recruitment'],check=True)
    d=check(ct.CDLL(str(runtime.ROOT/'tmp/recruitment.so')))
    Path('results/recruitment.json').write_text(json.dumps(d,indent=2))
