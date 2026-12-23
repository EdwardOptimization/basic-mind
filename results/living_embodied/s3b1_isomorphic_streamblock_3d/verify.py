"""Run with the designated GPU Python from this directory."""

import os, sys, subprocess, hashlib
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
for key in ["TMPDIR", "HOME", "XDG_CACHE_HOME", "CUDA_CACHE_PATH"]:
    os.environ[key] = str(Path("cache").absolute()) + (
        "/cuda" if key == "CUDA_CACHE_PATH" else ""
    )
os.environ.update(
    OMP_NUM_THREADS="24", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1"
)
sys.dont_write_bytecode = True
assert __debug__
Path('cache').mkdir(exist_ok=True)
assert sum(p.stat().st_size for p in Path("raw").rglob("*") if p.is_file()) < 15000000
locks = "initial before_retry retry training plan frozen champion clearance unseal exam".split()


def checks():
    for f in locks + (["checksums"] if Path("checksums.sha256").is_file() else []):
        subprocess.run(
            ["sha256sum", "-c", f + ".sha256"], check=True, stdout=subprocess.DEVNULL
        )
    for arg in [[], ["gpu"]]:
        subprocess.run(["bash", "build.sh"] + arg, check=True)


checks()
subprocess.run([sys.executable, "crosscheck.py"], check=True)
assert subprocess.check_output([sys.executable, "passive.py"]) == Path("results/passive.txt").read_bytes()
from host import *
import csv, json, itertools
from analysis import outputs, contrasts, read


def replay_pgpe(name):
    z = np.load(f"raw/{name}.npz")
    rng = np.random.default_rng(int(name[1:]))
    mu = np.zeros(154)
    mu[20:60] = phi
    vel = np.zeros(154)
    sigma = np.full(154, 0.28)
    assert z["states"].shape == (60, 3, 154)
    selected = []
    for t in range(60):
        eps = rng.standard_normal((POP // 2, 154))
        if t < 25:
            eps[:, 20:60] = 0
        delta = sigma * eps
        members = np.stack([mu + delta, mu - delta], axis=1).clip(-4.5, 4.5).astype("f")
        assert hashlib.sha256(members.tobytes()).hexdigest() == z["hashes"][t]
        k, s, r, o, u = z["metrics"][t].T
        factor = .25 + .75 * np.exp(-8*s) * (.30+.70*np.exp(-8*o))
        score = u**3 * (.15*np.maximum(0.,r)+np.where(k>0,k*factor,k))
        assert np.isfinite(score).all() and np.array_equal(score, z["scores"][t])
        rank = np.linspace(-0.5, 0.5, POP)[np.argsort(np.argsort(score, kind="stable"))]
        a, b = rank[0::2], rank[1::2]
        grad = ((0.5 * (a - b))[:, None] * delta).mean(0)
        norm = np.linalg.norm(grad)
        if norm > 1e-12:
            vel = 0.85 * vel + 0.16 * (grad / norm)
            speed = np.linalg.norm(vel)
            if speed > 0.24:
                vel *= 0.24 / speed
            mu = (mu + vel).clip(-4.5, 4.5)
        curvature = (
            ((a + b) * 0.5 - rank.mean())[:, None] * ((eps * eps - 1) / sigma)
        ).mean(0)
        sigma = (sigma * np.exp(0.08 * np.tanh(curvature))).clip(0.025, 0.65)
        if t < 25:
            sigma[20:60] = 0.28
        assert np.array_equal([mu, vel, sigma], z["states"][t]), (name, t)
        if t + 1 in [25, 35, 45, 50, 55, 60]:
            selected.append(mu.astype("f"))
    return selected


def compare(file, result):
    raw = np.load("raw/" + file + ".npz")
    for key, x in zip(["metrics", "trajectory"], result):
        assert raw[key].tobytes() == x.tobytes(), (file, key)
    print("bitwise", file, len(result[0]), flush=True)


def replay():
    candidates = np.array([replay_pgpe(n) for n in names])
    print("PGPE 540/540")
    dna = np.stack([np.fromfile("raw/" + name + ".bin", "f") for name in names])
    assert dna.shape == (9, 154)
    vals = []
    for body in ["quad", "crawler"]:
        job = [
            [a * 6 + c, s, 64, a // 3, 1]
            for a, c, s in itertools.product(range(9), range(6), range(8))
        ]
        result = trial(body, candidates, job, range(2000000, 2000008))
        compare("select_" + body, result)
        vals.append(result[0][:, [0,1,20,3,4]].reshape(9, 6, 8, 5))
    winners = fitness(np.mean(vals, axis=(0, 3))).argmax(axis=1)
    assert dna.tobytes() == candidates[np.arange(9), winners].tobytes()
    from gates import audit, check, invariance

    assert audit() == "PASS"
    initial = json.loads(Path("results/gate.json").read_text())
    assert (
        initial["upper_min"] < 90 and 50 <= initial["estimate_min"] <= 75
        and float(Path("results/evolution_seconds.txt").read_text()) < 5400
    )
    post = json.loads(Path("results/post.json").read_text())
    from gates import witness
    from train import ask,init
    pop=ask(init('A101'))[0]
    for body in bodies:
        assert max(initial[body]['stress']) < 1e-5
        assert witness(np.load('results/'+body+'_screen.npy'))==initial[body]['gpu']
        devjobs=[[i,j,64,0,1] for i in range(POP) for j in range(WORLDS)]
        assert witness(trial(body,pop,devjobs,range(711,715))[0])==initial[body]['native']
        assert initial[body]["zero"] == [1, 1, 0, 0] and not initial[body]["overflow"]
        z = np.zeros((3, 154), "f")
        z[:, 20:60] = phi
        for k, v in invariance(body, z[2]).items():
            assert initial[body][k] == v
        assert max(check(body, z, [0, 1, 2])) < 1.0e-5
        errors = check(body, dna, np.repeat(range(3), 3))
        assert max(errors) < 1.0e-5 and np.array_equal(post[body], errors)
    for body, case in itertools.product(
        ["quad", "crawler", "hex"],
        ["N32", "N64", "N128", "long", "NoPlastic", "WrongCue", "DoubleScale"],
    ):
        width = {"N32": 32, "N128": 128}.get(case, 64)
        num = 3 if case in ["NoPlastic", "WrongCue", "DoubleScale"] else 9
        j = [
            [i, s, width, i // 3, 1 + int(case == "DoubleScale")]
            for i in range(num)
            for s in range(32)
        ]
        compare(
            body + "_" + case,
            trial(
                body,
                dna,
                j,
                range(3000000, 3000032),
                225 if case == "long" else 125,
                case,
            ),
        )


def independent_difference(data,b,comparison,metric):
    def samples(name,case='N64',index=0,body=b):
        i='ABC'.index(name)*3
        x=data[body,case][i:i+3]
        v=x[:,:,index] if index>=0 else x[:,:,12]-x[:,:,11]
        return (v[0]+v[1]+v[2])/3
    if b=='transfer':
        return (samples(comparison,body='quad')+samples(comparison,body='crawler'))/2-samples(comparison,body='hex')
    if '-' in comparison:
        a,z=comparison.split('-')
        measure,case=metric.rsplit('_',1)
        idx={'K':0,'cos':5,'strict':6,'silent_u_rms':1,'ood_silence_rate':2,'ood_u_rms':3,'U_life':4,'surprise_gap':-1,'K_walk_child':20,'go_u_rms':21,'pred_r2_fam':9}[measure]
        return samples(a,case,idx)-samples(z,case,idx)
    if metric.startswith('K_'):
        case1,case2=metric[2:].split('-')
        return samples(comparison,'N64' if case1=='normal' else case1)-samples(comparison,case2)
    target,baseline=metric.split('-')
    return samples(comparison,index={'K':0,'walk':20,'pred':9,'gap':-1}[target])-float(baseline)


def stats():
    for f, content in outputs().items():
        assert Path("results/" + f).read_text() == content
    records = list(csv.DictReader(open("results/paired_holm.csv")))
    assert len(records) == 192
    ps = []
    data=read()
    keys=set()
    for row in records:
        key=tuple(row[i] for i in ["body","contrast","metric"])
        assert key not in keys
        keys.add(key)
        diff=independent_difference(data,*key)
        assert abs(diff.mean()-float(row["mean_diff"]))<1e-12
        v = diff[diff != 0]
        a = sorted(abs(v))
        rank = [a.index(abs(x)) + len(a) - a[::-1].index(abs(x)) + 1 for x in v]
        assert len(v)==int(row["n_nonzero"])
        assert sum(t for t,x in zip(rank,v) if x>0)/2==float(row["Wplus"])
        mass = np.array([1], np.int64)
        for rank2 in rank:
            mass = np.convolve(mass, np.array([1] + [0] * (rank2 - 1) + [1], np.int64))
        signed = abs(sum(r * (1 if x > 0 else -1) for r, x in zip(rank, v)))
        prob = mass[
            abs(np.arange(mass.size) * 2 - sum(rank)) >= signed
        ].sum() / 2 ** len(v)
        assert prob == float(row["p"])
        ps.append(prob)
    order = np.argsort(ps)
    adjusted = np.minimum(
        1, np.maximum.accumulate(np.array(ps)[order] * np.arange(192, 0, -1))
    )
    assert np.array_equal(
        adjusted, np.array([float(r["holm"]) for r in records])[order]
    )


if __name__ == "__main__":
    replay()
    stats()
    from axis_audit import audit_axes
    assert audit_axes()==Path("results/walk_axes.csv").read_text()
    print("PASS 540 PGPE, 864 selection, 4320 blind, 192 exact Holm")
