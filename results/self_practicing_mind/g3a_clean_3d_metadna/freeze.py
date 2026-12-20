from run_g3a import *

assert gate()["PASS"] and not list(pathlib.Path("raw").glob("*"))
tests = []
for b in B:
    for c, m, i, js in [
        ("C0", "S1", 2, [5]),
        ("C1", "S1", 0, [1, 5]),
        ("C2", "S1", 0, [3, 2]),
        ("C3", "noise", 0, [2, 3]),
        ("C3", "return20", 0, [2, 3]),
        ("C4", "S3", 0, [4]),
    ]:
        for j in js:
            tests.append([c, b, m, A[i], A[j]])
files = [
    "envs_3d.py",
    "learners.py",
    "run_g3a.py",
    "LOCK.md",
    "results/clean_base_gate.json",
    "freeze.py",
]
json.dump(
    dict(
        dev=[1, 2],
        formal=list(range(101, 111)),
        steps=L,
        arms=A,
        lr=LR,
        dna=HASH,
        tests=tests,
        files={f: sha(f) for f in files},
        mujoco=mj.__version__,
        torch=t.__version__,
    ),
    open("frozen.json", "x"),
    indent=2,
)
