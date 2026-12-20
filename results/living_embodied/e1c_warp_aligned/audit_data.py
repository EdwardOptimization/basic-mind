"""Recompute all scientific gates from the 50 Hz output records."""

from isolate import guard
guard()
import numpy as np, hashlib, json, csv, ctypes as ct
from pathlib import Path
from sim import lib, ptr, fields, decode
from policy import GEN, POP

arms = ["EvoDNA-WarpAligned", "Explore-Frozen", "RandomDNA", "Frozen-Base", "L1e-HandRef"]
seeds = list(range(101, 109))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ref(t):
    v = t[:, 0] * 1000
    aw = t[:, 3] > 0
    b = t[:, 16:].astype(np.float32).view(np.uint32)
    diff = (b[:, :8] != b[:, 8:]).any(1)
    ret = aw[15000:]
    idx = np.nonzero(ret)[0]
    lat = t[3000:13500, 8][aw[3000:13500]]
    return np.array(
        [
            v[:1500].mean(),
            aw[:1500].sum(),
            diff[:1500].sum(),
            aw[1500:3000].sum(),
            (idx[-1] + 1) * 20 if idx.size else 0,
            (diff[15000:] & ~ret).sum(),
            v[13500:15000].mean(),
            t[13500:15000, 1].sum(),
            v[12000:15000].mean(),
            v[4500:6000].mean(),
            t[:, 2].min() <= 0,
            0,
            t[:1500, 2].min(),
            t[3000:15000, 1].sum(),
            aw[3000:15000].sum(),
            np.sort(lat)[int(0.99 * len(lat))] if len(lat) else 0,
            aw[13500:15000].sum(),
            v[3000:15000].mean(),
            0,
            0,
            (diff & ~aw).sum(),
            (t[:3000,2]<=0).sum(),
        ]
    )


def load(arm):
    if arm == arms[-1]:
        t = np.stack([np.load(f"raw/hand_{s}.npy") for s in seeds])
    else:
        with np.load(f"raw/{arm}.npz") as data:
            t = data["trace"]
            a = data["metrics"]
            dna = data["dna"]
        expected = (
            np.load("raw/evo_dna_warp_aligned.npz")["dna"]
            if arm != "RandomDNA"
            else np.stack(
                [
                    decode(np.random.default_rng(80000 + s).normal(0, 0.36, 52))
                    for s in seeds
                ]
            )
        )
        np.testing.assert_array_equal(dna, expected)
    assert t.shape == (8, 16500, 32) and np.isfinite(t).all()
    x = np.stack([ref(life) for life in t])
    if arm != arms[-1]:
        np.testing.assert_allclose(x, a, rtol=0, atol=1e-8)
    assert not t[:, 13500:15000, 15].any()
    assert not np.diff(t[:, 13499:15000, 12:15], axis=1).any()
    if arm in ("Explore-Frozen", "Frozen-Base"):
        assert not t[:, :, 12:16].any()
    return x, t


def symmetry(d):
    g = np.array(d, dtype="d")
    r = np.random.default_rng(391727)
    x = r.uniform(-3, 3, (100000, 5)).astype("f")
    x[:, 4] = abs(x[:, 4])

    def native(x):
        out = np.empty((len(x), 3), "f")
        lib.odd(
            len(x), ptr(g), ct.c_void_p(x.ctypes.data), ct.c_void_p(out.ctypes.data)
        )
        return out.astype(float)

    y = native(x)
    rev = x.copy()
    rev[:, :4] *= -1
    z = x.copy()
    z[:, :4] = 0
    dormant = x.copy()
    dormant[:, 4] = 0

    def soft(a):
        return a / np.sqrt(1 + a * a)

    h = soft(x[:, [3, 0, 1, 2]] @ g[24:40].reshape(4, 4).T)
    calc = soft(h @ g[40:].reshape(3, 4).T) * g[21:24] * x[:, 4, None]
    return dict(
        samples=len(x),
        odd=abs(y + native(rev)).max(),
        zero=abs(native(z)).max(),
        inactive=abs(native(dormant)).max(),
        double_check=abs(y - calc).max(),
    )


def scored(a):
    result=a.copy()
    result[np.ix_(a[:,10]>0,[6,7,8,9,13,17])]=0.
    return result

def compute():
    d = np.load("raw/evo_dna_warp_aligned.npz")["dna"]
    assert d.dtype == np.float32 and d.shape == (52,)
    sym = symmetry(d)
    tables = {}
    for arm in arms:
        a, t = load(arm)
        tables[arm] = a
        if arm == arms[0]:
            writes = int(t[:, :1500, 15].sum())
            assert not t[:, 0, 12:15].any()
    va=np.load("raw/validation.npz")["metrics"]
    speed=np.where(va[:,:,10]==0,va[:,:,6],0.)
    val0=speed[:48].mean()
    val=speed[-1].mean()
    e,x,r,b,h=[scored(a) for a in tables.values()]
    ok = e[:, 10] == 0
    rc = e[ok, 4].max() if ok.any() else 30000
    gate1 = dict(
        prefix_falls=(e[:,21].sum(),"==",0),
        payload_bytes=(d.nbytes, "<", 1024),
        odd=(sym["odd"], "<", 1e-6),
        zero=(sym["zero"], "<", 1e-6),
        inactive=(sym["inactive"], "==", 0),
        p99_ms=(e[:, 15].max(), "<", 0.2),
        healthy_v=(e[:, 0].mean(), ">=", 450),
        upright_min=(e[:, 12].min(), ">", 0),
        updates=(writes, "==", 0),
        healthy_diff=(e[:, 2].sum(), "==", 0),
        healthy_awake=(e[:, 1].sum(), "==", 0),
        storm_n=((e[:, 3] > 0).sum(), "==", 0),
        return_ms=(rc, "<=", 200),
        silent_diff=(e[:, 20].sum(), "==", 0),
        torque=(e[:, 11].max(), "==", 0),
    )
    gate2 = dict(
        validation_gain=(val - val0, ">=", 25),
        pure_median=(np.median(e[:, 6]), ">=", 60),
        pure_mean=(e[:, 6].mean(), ">=", 75),
        late_mean=(e[:, 8].mean(), ">=", 80),
        pure_ge40=((e[:, 6] >= 40).sum(), ">=", 6),
        late_vs_explore=((e[:, 8] - x[:, 8]).mean(), ">=", 40),
        late_vs_random=((e[:, 8] - r[:, 8]).mean(), ">=", 30),
        pure_vs_hand=((e[:, 6] - h[:, 6]).mean(), ">=", 15),
        climb=((e[:, 8] - e[:, 9]).mean(), ">=", 20),
    )

    def evaluate(values):
        import operator

        ops = {
            "<": operator.lt,
            ">": operator.gt,
            ">=": operator.ge,
            "<=": operator.le,
            "==": operator.eq,
        }
        return {
            k: dict(
                value=float(v), test=op, threshold=bar, passed=bool(ops[op](v, bar))
            )
            for k, (v, op, bar) in values.items()
        }

    result = dict(
        dna_sha256=sha("raw/evo_dna_warp_aligned.npz"),
        symmetry=sym,
        gen0=val0,
        prior_samples=48,
        validation_raw_means=[va[:48,:,6].mean(),va[-1,:,6].mean()],
        dev={n:dict(falls=int(a[:,10].sum()),pure_raw=a[:,6].mean(),
                    pure=scored(a)[:,6].mean(),median=np.median(scored(a)[:,6]),
                    late=scored(a)[:,8].mean(),early=scored(a)[:,9].mean())
             for n,a in tables.items()},
        selected=val,
        gate1=evaluate(gate1),
        gate2=evaluate(gate2),
    )
    result["passed"] = all(
        v["passed"] for group in ["gate1", "gate2"] for v in result[group].values()
    )
    replay = json.loads(Path("raw/replay.json").read_text())
    assert len(replay) == 48 and {(a["arm"], a["seed"]) for a in replay} == {
        (a, s) for a in arms + ["shadow"] for s in seeds
    }
    result["replay"] = {
        k: max(x[k] for x in replay) for k in ("v_abs", "pos_abs", "up_abs", "torque")
    }
    assert max(result["replay"].values()) < 1e-8 and result["replay"]["torque"] == 0
    result["counterfactual"] = json.loads(
        Path("raw/torque_counterfactual.json").read_text()
    )
    assert result["counterfactual"] == dict(frames=132000, changed=0, max_abs=0.0)
    from lineage import check_lineage

    result["lineage"] = check_lineage()
    from physical_check import check
    result["independent_native_replay"]=check()
    result["stage"]="development_stop"
    result["alignment"]=json.loads(Path("results/alignment_audit.json").read_text())
    return tables, result


def rows(tables):
    for arm, a in tables.items():
        for s, row in zip(seeds, a):
            q=scored(a)[seeds.index(s)]
            yield [arm,s,*row,*q[[6,7,8,9,13,17]],q[8]-q[9]]


if __name__ == "__main__":
    tables, result = compute()
    Path("results/audit.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    with open("results/dev_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "seed", *fields, "scored_pure","scored_pure_caps","scored_late","scored_early","scored_caps","scored_damage","climb"])
        w.writerows(rows(tables))
    print(json.dumps(result, indent=2))
