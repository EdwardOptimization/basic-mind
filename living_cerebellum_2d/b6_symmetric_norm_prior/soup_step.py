import os, sys, inspect, json, hashlib
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
B1 = Path("../b1_morph_soup_model")
C = Path("../b1c_residual_fastweights")
D1 = Path("../b1d_surprise_nlms")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


anchor = json.loads((D1 / "frozen.json").read_text())


def check(p):
    assert sha(p) == anchor["sha"][str(p)]
    return p


check(B1 / "soup_env.py")
sys.path.append(str(B1.resolve()))
from soup_env import *

# Keep the entire original integrator verbatim. Yield before reflex blending.
src = inspect.getsource(sim).split("    S = t.stack(states)")[0]
src = (
    src.replace("def sim(", "def stream(copies,off,")
    .replace(
        "    def kin():",
        """    if copies>1:
        m,l,k,b,gain,g,mu,hit,base,mask,pol,X,Y,arm,end,q,v,pert = [
            x.repeat(copies,*([1]*(x.ndim-1))) for x in
            (m,l,k,b,gain,g,mu,hit,base,mask,pol,X,Y,arm,end,q,v,pert)]
        B*=copies
        idx=t.arange(B,device=D)
    def kin():""",
    )
    .replace(
        "        r = reflex(states[-1])",
        """        cmd=yield states[-1],A,U,m,actions,energies,q,arm
        r = reflex(states[-1])
        if off: r[-off:]=0""",
    )
    .replace("U[:, step]", "cmd")
)
exec(src + "    yield states[-1],A,U,m,actions,energies,q,arm\n")


class SoupEnv:
    def __init__(self, seed, n, B=32, T=240, fault="", copies=1, off=0):
        self.it = stream(copies, off, seed, n, B, T, fault)
        self.step(None)

    def step(self, u):
        self.s, self.A, self.U, self.m, self.actions, self.E, q, arm = self.it.send(u)
        self.x = ((q[:, :1] + mv(arm, q[:, 2:].cos())) * self.m).sum(1) / self.m.sum(1)
        return self.s


def equivalence():
    errors = {}
    for f in ["", *faults]:
        T = 240 if not f else 20
        env = SoupEnv(1, 3, 8, T, f)
        S, U, *_ = sim(1, 3, 8, T, f)
        z = t.stack([env.s] + [env.step(a) for a in env.U.transpose(0, 1)])
        errors[f or "clean"] = float((z - S).abs().max())
        assert errors[f or "clean"] < 1e-6 and t.equal(t.stack(env.actions), U)
    return errors


if __name__ == "__main__":
    print(equivalence())
