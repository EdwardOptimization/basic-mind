import runtime
import csv, hashlib, ctypes as ct, subprocess, time, json, sys
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
from streams import streams, stitched

arms = ["A","B","C","D","R8C-ZeroShot","C-NoPlastic","D-NoPlastic","C-WrongDemo"]
REF="b0eae4dc0fe45cccfd0991a08e2a40e2eed1ba617cb2d14c1bb8a3a765aaa33b"

def reference_gene():
    check('frozen')
    d=np.load('raw/R8C.npz')['dna']
    assert d.dtype==np.float32 and d.shape==(72,) and digest(d)==REF
    return d

def import_reference():
    check('frozen')
    with open('raw/R8C.npz','xb') as file:
        file.write(Path('../s15r8_purehebb_nobetafloor/raw/armC.npz').read_bytes())
    reference_gene()
fields = ["Quad10", "Quad160", "QuadGain", "Crawler40", "Hex170"]
directions = ["Forward", "Backward", "Left", "Right", "SpinL", "SpinR"]


def utc():
    return datetime.now(timezone.utc).isoformat()


def dump(path, data):
    Path(path).write_text(
        json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    )


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def check(*names):
    for name in names:
        subprocess.run(["sha256sum", "--quiet", "-c", name + ".sha256"], check=True)


def seal(name, paths):
    with open(name + ".sha256", "x") as f:
        subprocess.run(["sha256sum", *paths], stdout=f, check=True)


def compile_native(tag):
    subprocess.run(["bash", "build.sh", "native", tag], check=True)
    return ct.CDLL(str(runtime.ROOT / f"tmp/{tag}.so"))


def loadgenes():
    return [np.load(f"raw/arm{i}.npz")["dna"] for i in "ABCD"]


def panel():
    return np.load("raw/evolution.npz")["candidates"].reshape(4, 8, 72)


def jobs_and_streams(exam, candidates):
    if exam:
        check("frozen","champion","stage2")
        seeds = range(8101, 8133)
        lib=np.load('raw/demos_test.npz')['s_other']
        goals = np.empty((32, 2048, 2))
        for k, s in enumerate(seeds):
            a = np.random.default_rng(70000 + s).uniform(-np.pi, np.pi, 2048)
            goals[k] = np.column_stack([np.cos(a), np.sin(a)])
        jobs = [
            (a, f, idx, k, intervention)
            for a,idx,intervention in [(0,0,0),(1,1,0),(2,2,0),(3,3,0),(2,4,0),(2,2,1),(3,3,1),(2,2,2)]
            for k in range(32)
            for f in range(5)
        ]
        shape = (8, 32, 5)
    else:
        seeds=range(8217,8225)
        lib=np.load('raw/demos_train.npz')['s_other']
        goals = np.zeros((8, 2048, 2))
        jobs = [
            (a, f, a * candidates + c, k, 0)
            for a, c, k, f in np.ndindex(4, candidates, 8, 4)
        ]
        shape = (4, candidates, 8, 4)
    # Extend weather using the same RNG prefixes. Retain 330s R9 intents.
    data=[(*streams(s,350,exam)[:2],streams(s,330,exam)[2]) for s in seeds]
    target=np.stack([stitched(lib,s,33,not exam) for s in seeds])
    placebo=np.zeros_like(target)
    if exam:
        wrong=lib[(np.arange(8)+4)%8,::-1].copy()
        placebo=np.stack([stitched(wrong,s,33,False) for s in seeds])
    series=np.zeros((5,4000,3),'f')
    return shape, np.array(jobs, "i"), [np.stack(t) for t in zip(*data)] + [goals,target,placebo,lib,series]


def run(lib, exam, genes):
    start = utc()
    clock = time.perf_counter()
    shape, jobs, data = jobs_and_streams(exam, genes.shape[1])
    n = len(jobs)
    scores = np.zeros((*shape, 5))
    records = np.zeros((*shape, 330, 53))
    probe = np.zeros((*shape, 418))
    timing = np.zeros((*shape, 25300 if exam else 16500))
    traces=np.zeros((*shape,5,32),dtype=np.uint8)
    args = [jobs, genes, *data, scores, records, probe, timing, traces]
    assert genes.dtype == np.float32 and genes.shape[-1] == 72
    assert all(a.flags.c_contiguous for a in args)
    lib.evaluate(int(exam), n, *[ct.c_void_p(a.ctypes.data) for a in args])
    elapsed = time.perf_counter() - clock
    assert all(np.isfinite(a).all() for a in [scores, records, probe, timing])
    assert not scores[..., 2].any()
    # per arm, field, and phase control p99
    p99 = {}
    for name, lo, hi in [
        ("life", 0, 16500),
        ("imitation",16500,20500),
        ("recall", 20500, 21700),
        ("waypoint", 21700, 24700),
        ("transition", 24700, 25300),
    ][: 5 if exam else 1]:
        p99[name] = np.quantile(
            timing[..., lo:hi], 0.99, axis=tuple(range(1, len(shape) - 1)) + (-1,)
        ).tolist()
    assert max(np.max(v) for v in p99.values()) < .2
    stats = dict(
        start=start,
        finish=utc(),
        seconds=elapsed,
        n=n,
        p99_ms=p99,
        checks=int(scores[..., 3].sum() + probe[..., 46:49].sum()+probe[...,97].sum()),
        sha=[digest(x) for x in [scores, records, probe,data[-1]]],
        trajectories=[digest(traces[...,i,:]) for i in range(5 if exam else 1)],
    )
    print(
        "exam",
        exam,
        n,
        elapsed,
        "seconds",
        stats["checks"],
        "torque checks",
        flush=True,
    )
    return scores, records, probe, stats,traces,data[-1]


def freeze():
    check("initial", "sources", "training", "native")
    assert not Path("frozen.sha256").exists()
    assert len(json.loads(Path("raw/timing.json").read_text())['gens'])==75
    assert np.load('raw/evolution.npz')['hist'].shape==(75,4,4,2,256,2,4)
    genes = panel()
    scores, _, _, stats,traces,_ = run(compile_native("selection"), False, genes)
    assert scores[...,4].min()>=.70
    val = (2*scores[...,0]+2*scores[...,1]/np.where(np.arange(4)[:,None,None,None]%2,scores[...,4],1.)).mean((-2,-1))
    winners = val.argmax(1)
    np.savez_compressed("raw/selection.npz", scores=scores,traces=traces[...,:1,:])
    dump("raw/selection.json", stats)
    origins = np.load("raw/evolution.npz")["origin"]
    with open("results/selection.csv", "x") as fp:
        w = csv.writer(fp)
        w.writerow(
            [
                "arm",
                "index",
                "rep",
                "type",
                "gen",
                "draw",
                "mean_U",
                "mean_K",
                "mean_ATP",
                "score",
                "frozen",
            ]
        )
        for a, c in np.ndindex(4, 8):
            r, j = divmod(c, 4)
            g, d = (55 + 10 * j, -1) if j < 3 else origins[a, r]
            w.writerow(
                [
                    arms[a],
                    c,
                    r,
                    "mean" if j < 3 else "draw",
                    g,
                    d,
                    *scores[a, c, :, :, :2].mean((0, 1)),
                    scores[a,c,:,:,4].mean(),
                    val[a, c],
                    int(c == winners[a]),
                ]
            )
    text = [
        "# S2-I0 验证后冻结",
        "",
        "按 LOCK.initial.md 逐臂在 8 个候选中择优，序号从 0 开始。下表记录编号、验证分及原始 FP32 基因 SHA256。",
        "",
    ]
    for a, c in enumerate(winners):
        dna = genes[a, c].copy()
        np.savez(f"raw/arm{arms[a]}.npz", dna=dna, index=c)
        text.append(f"- {arms[a]} {c} {val[a, c]:.12g} `{digest(dna)}`")
    assert len(set(digest(x) for x in loadgenes())) == 4
    Path("LOCK.md").write_text("\n".join(text) + "\n\n" + utc() + "\n")
    seal(
        "frozen",
        [
            "LOCK.md",
            "initial.sha256",
            "raw/pre.json", "raw/gen0.npy", "sources.sha256",
            "training.sha256",
            "native.sha256",
            "raw/evolution.npz",
            "raw/timing.json",
            "results/evolution.csv",
            "results/selection.csv",
            "raw/selection.json",
            "raw/selection.npz",
            *[f"raw/arm{i}.npz" for i in "ABCD"],
        ],
    )
    check("frozen")


def blindgenes():
    g = np.zeros((5, 1, 72), "f")
    for i, x in enumerate(loadgenes()):
        g[i, 0, : len(x)] = x
    g[4,0]=reference_gene()
    return g


def exam_run():
    check("initial", "sources", "training", "native", "frozen")
    check("champion")
    gate=json.loads(Path("raw/champion.json").read_text())
    assert gate["champions"] and gate["ticks"]==256
    assert set(gate["arms"])==set(arms[:5])
    assert gate['passed'] and not gate['failures']
    check("demos")
    assert not Path("raw/hex12.xml").exists()
    src = "../s15r8_purehebb_nobetafloor/raw/hex12.xml"
    Path("raw/hex12.xml").write_bytes(Path(src).read_bytes())
    seal("stage2", ["champion.sha256","raw/hex12.xml"])
    scores, rec, probe, stats,traces,series = run(compile_native("blind"), True, blindgenes())
    dump("raw/blind.json", stats)
    np.savez_compressed("raw/blind.npz", scores=scores,probe=probe,traces=traces,series=series)
    np.save("tmp/records.npy", rec)


if __name__ == "__main__":
    {"freeze": freeze, "exam": exam_run}[sys.argv[1]]()
