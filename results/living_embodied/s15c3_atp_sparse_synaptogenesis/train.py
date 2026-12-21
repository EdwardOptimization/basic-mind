import env
import os, time, ctypes as ct, json, csv, subprocess
from pathlib import Path
import numpy as np

R = Path("results")



def check(name):
    subprocess.run(["sha256sum", "--quiet", "-c", name + ".sha256"], check=True)


def sign(name, files):
    with open(name + ".sha256", "xb") as f:
        subprocess.run(["sha256sum", *files], stdout=f, check=True)


def library(path):
    subprocess.run(["bash", "build.sh", path], check=True)
    lib = ct.CDLL(path)
    assert lib.init() == 4002000
    lib.evaluate.restype = None
    return lib


def ptr(a):
    assert a.flags.c_contiguous
    return ct.c_void_p(a.ctypes.data)


def streams(start, count):
    assert (start, count) in ((8201, 16), (8217, 8), (8001, 8))
    if start == 8001:
        check("frozen")
    x = np.zeros((count * 2, 16500, 49))
    goals = np.empty((count * 2, 2048, 2))
    for i in range(2 * count):
        n = 8 if i < count else 6
        s = start + i % count
        rng = np.random.default_rng(20000 + s)
        d = n * 3 + 14
        x[i, :, :d] = rng.normal(size=(16500, d)) * 0.0005
        x[i, :, d : d + 3] = rng.normal(size=(16500, 3)) * 0.2
        x[i, 1500:3000, :41] *= 10
        x[i, :, 41 : 41 + n] = np.random.default_rng(40000 + s).normal(size=(16500, n))
        a, l = np.random.default_rng(s).uniform([-np.pi, 0.6], [np.pi, 1], (2048, 2)).T
        goals[i] = np.stack([l * np.cos(a), l * np.sin(a)], 1)
    return x, goals


def run(lib, env, jobs, dna, seconds, detail=False):
    j = np.asarray(jobs, dtype="i", order="C")
    g = np.asarray(dna, dtype="<f4", order="C")
    assert j.shape == (len(j), 4) and g.shape == (len(g), 66 if j[0,2]==2 else 60) and np.all(j[:,2]==j[0,2])
    assert (j >= 0).all() and (j[:, 1] < len(env[0])).all() and (j[:, 3] < len(g)).all()
    a = np.zeros((len(j), seconds, 24))
    h = np.zeros((len(j), 32), "u1")
    t = np.zeros(len(j))
    lib.evaluate(
        len(j),
        ptr(j),
        ptr(env[0]),
        ptr(env[1]),
        ptr(g),
        seconds,
        ptr(a),
        ptr(h) if detail else None,
        ptr(t) if detail else None,
    )
    assert np.isfinite(a).all() and not a[:, :, 8].any()
    return a, h, t


def components(a):
    read = 150 if a.shape[1] == 180 else 270
    v = a[:, :, 0] * 20
    up = np.logical_and.accumulate(a[:, :, 2] > 0, axis=1)
    H, S, A, P = [
        v[:, i:j].mean(1)
        for i, j in ((10, 30), (30, 60), (60, read), (read, read + 30))
    ]
    rec = v[:, 300:].mean(1) if read == 270 else np.zeros(len(v))
    return np.stack(
        [
            H,
            S,
            A,
            P,
            rec,
            up[:, 59],
            up.mean(1),
            up[:, -1],
            up[:, -1] & (P >= 40),
            a[:, :, 4].sum(1),
        ],
        axis=1,
    )


def fitness(c):
    h, s, a, p, r, ok, survive, live, passed, checks = c.T
    return (
        52 * ok
        + 58 * survive
        + 80 * live
        + 55 * passed
        + 48 * np.tanh(s / 100)
        + 65 * np.tanh(a / 100)
        + 110 * np.tanh(p / 85)
        + 27 * np.tanh(r / 100)
    )


class PGPE:
    def __init__(self, arm, rep):
        G=66 if arm==2 else 60
        self.extra=np.random.default_rng(151013+rep)
        self.rng = np.random.default_rng(151011+rep)
        self.m = np.zeros(G)
        self.sd = np.ones(G)
        self.v = np.zeros(G)

    def ask(self):
        self.z = self.rng.standard_normal((16, 60))
        if len(self.m)==66: self.z=np.column_stack([self.z,self.extra.standard_normal((16,6))])
        return (self.m + np.concatenate((self.z, -self.z)) * self.sd).astype("f")

    def update(self, scores):
        order = np.argsort(scores, kind="stable")
        u = np.empty(32)
        u[order] = np.linspace(-0.5, 0.5, 32)
        grad = ((u[:16] - u[16:])[:, None] * self.z / self.sd).mean(0)
        self.v = 0.82 * self.v + 0.20 * grad / (np.linalg.norm(grad) + 1e-20)
        self.v *= min(1, 0.46 / (np.linalg.norm(self.v) + 1e-20))
        self.m += self.v
        ds = (((u[:16] + u[16:]) * 0.5)[:, None] * (self.z**2 - 1)).mean(0)
        self.sd = np.clip(
            self.sd * np.exp(np.clip(0.32 * ds - 0.007, -0.065, 0.065)), 0.13, 1.35
        )


def train_jobs(gen,arm):
    return [
        [f, (gen + 5 * f) % 16 + 16 * (f == 3), arm, k]
        for k in range(32)
        for f in range(4)
    ]


def selection(genes, centers, scores, seconds):
    long = np.flatnonzero(np.array(seconds) == 330)
    picks = np.unique(
        np.rint(np.linspace(long[0], long[-1], min(len(long), 8))).astype(int)
    )
    cand = [centers[i] for i in picks]
    tag = [f"mean_{i}" for i in picks]
    for j in np.argsort(-np.array(scores)[long].ravel(), kind="stable"):
        i, k = long[j // 32], j % 32
        if not any(np.array_equal(genes[i][k], c) for c in cand):
            cand.append(genes[i][k])
            tag.append(f"draw_{i}_{k}")
        if len(cand) == len(picks) + 4:
            break
    return np.array(cand, "f"), tag


def final_jobs(num,arm):
    return [
        [f, s + 8 * (f == 3), arm, k]
        for k in range(num)
        for f in range(4)
        for s in range(8)
    ]


def balanced(c, n):
    fields = c.reshape(-1, 4, n, 10)
    q = fields[:, :3, :, 0].mean((1, 2))
    cr = fields[:, 3, :, 0].mean(1)
    other = fitness(c).reshape(-1, 4 * n).mean(1)
    return (
        other
        + 47.5 * (np.tanh(q / 115) + np.tanh(cr / 115))
        + 120 * np.tanh(np.minimum(q, cr) / 115)
    )


def usage(a,seeds):
    secs=a.shape[1]
    # Four fields, contiguous seeds within each candidate and field.
    n=np.where(np.arange(len(a))//seeds%4==3,6,8)
    stats=a[:,:,9:11].sum(1)/(secs*50*36*n[:,None])
    assert ((stats>=0)&(stats<=1)).all() and (stats[:,0]<=stats[:,1]+1e-13).all()
    return np.column_stack((stats,a[:,149 if secs==180 else 269,11]/n))

def charge(c,u,n):
    return balanced(c,n)-45.*u[:,:2].mean(1).reshape(-1,4*n).mean(1)

def train(arm,rep, lib, env, w, f, t0):
    pg = PGPE(arm,rep)
    genes = []
    centers = []
    scores = []
    seconds = []
    costs=[]
    cs = []
    sd = []
    for i in range(200):
        sec = 180 if i < 100 else 330
        g = pg.ask()
        a=run(lib,env,train_jobs(i,arm),g,sec)[0]
        c=components(a)
        u=usage(a,1)
        costs.append(u)
        y=charge(c,u,1)
        pg.update(y)
        genes.append(g)
        centers.append(pg.m.astype("f"))
        scores.append(y)
        seconds.append(sec)
        cs.append(c)
        sd.append(pg.sd)
        now = time.monotonic()
        h = c[:, 0].reshape(32, 4)
        row = [
            arm,rep,
            i,
            sec,
            now - t0,
            y.mean(),
            y.max(),
            h[:, :3].mean(),
            h[:, 3].mean(),
            *c[:, :9].mean(0),
            int(c[:, 9].sum()),
            pg.sd.mean(),*u.mean(0),balanced(c,1).mean(),45*u[:,:2].mean(),
        ]
        w.writerow(row)
        f.flush()
        print(
            arm,rep,
            i,
            sec,
            round(now - t0, 2),
            round(y.mean(), 2),
            round(y.max(), 2),
            c[:, 8].sum(),
            flush=True,
        )
    candidates, tags = selection(genes, centers, scores, seconds)
    with open(R / f"training{arm}_{rep}.npz", "xb") as out:
        np.savez_compressed(
            out,
            genes=genes,
            centers=centers,
            scores=scores,
            secs=seconds,
            c=cs,usage=costs,
            sd=sd,
            candidates=candidates,
            tags=tags,
        )
    return candidates, [f"rep{rep}_{t}" for t in tags]


def main():
    check('initial')

    lib=library('./tmp/train.so')
    t0=time.monotonic()
    world=streams(8201,16)
    with (R/'evolution.csv').open('x') as f:
        w=csv.writer(f)
        w.writerow('arm_id rep gen seconds wall_s mean best quad_health crawler_health health storm adapt read repair up60 survival upright pass checks mean_sd mean_gate active_fraction active_at_read original_mean penalty_mean'.split())
        pools=[]
        for i in [2]:
            sets=[train(i,rep,lib,world,w,f,t0) for rep in range(2)]
            pools.append((np.concatenate([a for a,b in sets]),sum([b for a,b in sets],[])))
    del world
    sign('training',['initial.sha256',R/'evolution.csv',*[R/f'training{i}_{r}.npz' for i in [2] for r in range(2)]])
    check('initial')
    check('training')
    world=streams(8217,8)
    lock=['# S1.5-C3 唯一冠军锁','初始协议与训练、两重复共24份候选全部终选证据随 frozen.sha256 绑定。按含ATP综合分无条件取最高，平局取先列，零 PPO。']
    files=[]
    with (R/'selection.csv').open('x') as f:
        w=csv.writer(f)
        w.writerow('arm candidate score quad_health crawler_health selected upright success read original penalty mean_gate active_fraction active270'.split())
        for i,(gs,tags) in zip([2],pools):
            arm='C_atp'
            assert len(gs)==24
            a=run(lib,world,final_jobs(24,i),gs,330)[0]
            c=components(a)
            u=usage(a,8)
            scores=charge(c,u,8)
            best=scores.argmax()
            z=c.reshape(24,4,8,10)
            assert (z[:,:3,:,:2]==z[:,:1,:,:2]).all()
            for k,t in enumerate(tags):
                w.writerow([arm,t,scores[k],*z[k,[0,3],:,0].mean(1),int(k==best),z[k,:,:,7].sum(),z[k,:,:,8].sum(),z[k,:,:,3].mean(),balanced(c,8)[k],balanced(c,8)[k]-scores[k],*u.reshape(24,32,3)[k].mean(0)])
            p=Path(f'raw/arm{arm}.npz')
            q=R/f'selection{arm}.npz'
            with p.open('xb') as out: np.savez(out,g=gs[best])
            with q.open('xb') as out: np.savez(out,c=c,usage=u,scores=scores,best=best)
            files.extend([p,q])
            lock.append(f'* {arm} 取 {tags[best]}，得分 {scores[best]:.12f}，净载荷 {gs[best].nbytes} B。')
    with open('LOCK.md','x') as f: f.write('\n\n'.join(lock)+'\n')
    sign('frozen',['LOCK.md','initial.sha256','training.sha256',R/'selection.csv',*files])
    print('Frozen',time.monotonic()-t0,flush=True)
if __name__=='__main__': main()
