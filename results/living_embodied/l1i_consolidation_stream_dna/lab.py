import os, sys, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
assert Path.cwd() == ROOT
for k, d in dict(
    HOME=".",
    TMPDIR=".tmp",
    XDG_CACHE_HOME=".cache",
    MPLCONFIGDIR=".mpl",
    CUDA_CACHE_PATH=".cuda",
).items():
    os.environ[k] = str(ROOT / d)
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
sys.dont_write_bytecode = True
ENV = ROOT.parent / "l1e_lowdim_synergy_stream" / "quad_env.py"
WARM = ROOT.parent / "l1b_living_quadruped" / "raw" / "warm.pt"
seen = set()


def guard(event, args):
    if (
        event == "import"
        and args[0].split(".")[-1] in ("synergy_stream", "common")
        and str(ENV.parent) in str(args[1])
    ):
        raise PermissionError(args[0])
    if event != "open" or not isinstance(args[0], (str, bytes)):
        return
    path = os.path.abspath(os.fsdecode(args[0]))
    if path.endswith(("healthy_basis.npz", "synergy_stream.py")):
        raise PermissionError(path)
    if path.startswith(str(ROOT.parents[2]) + "/") and not path.startswith(
        str(ROOT) + "/"
    ):
        if path not in (str(ENV), str(WARM)) or (args[2] & 3):
            raise PermissionError(path)
        seen.add(path)


sys.addaudithook(guard)
import numpy as np, torch, mujoco, engine


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def network():
    assert (
        digest(WARM)
        == "d525c99ff76c59bf78650b66fc47d911bd403c522b856ce8de7020e92d1b325d"
    )
    s = torch.load(WARM, map_location="cpu", weights_only=True)
    weights = [s["scale"], s["err"]]
    for k in ("actor", "pred"):
        for i in ("0", "2", "4"):
            weights.extend([s[k][i + ".weight"].T, s[k][i + ".bias"]])
    return np.concatenate([x.numpy().ravel() for x in weights])


env = {}
exec(compile(ENV.read_bytes(), str(ENV), "exec"), env)
net = network()
model = mujoco.MjModel.from_xml_string(env["xml"]())
cols = "healthy_v healthy_updates healthy_diff storm_wakes early_post_shock late_v pure_v peak_30s_v return_ms fall healthy_fall probe_updates mean_gate return_diff torque dead_checks healthy_s storm_s".split()
signals = (
    "v surprise gate sigma eta eta_c pull w2 c2 us update diff torque upright goals".split()
    + ["u" + str(i) for i in range(8)]
)
front = 10
train = list(range(1, 17))
valid = list(range(17, 25))
dev = list(range(101, 109))


def popdata(seeds):
    if not set(seeds) <= set(train + valid + dev):
        raise ValueError("sealed")
    r = []
    goals = []
    for seed in seeds:
        r.append(
            np.random.default_rng([seed, 883]).standard_normal((16500, 46), dtype="f")
        )
        a, l = (
            np.random.default_rng(seed)
            .uniform([-np.pi, 0.6], [np.pi, 1], size=(16501, 2))
            .T
        )
        goals.append(np.stack((np.cos(a) * l, np.sin(a) * l), 1))
    return np.stack(r), np.stack(goals)


def run(genes, data, jobs, log=False, shadow=False):
    assert all(j[2] in [2, 8, 32, 128, 130, 40, 10] for j in jobs)
    return engine.batch(
        model._address,
        net,
        np.array(genes, dtype="f"),
        *data,
        np.array(jobs, "i"),
        24,
        log,
        shadow,
    )


initial = np.array(
    [
        0.6,
        4,
        0,
        0,
        -0.9,
        0,
        0,
        0,
        -3.4,
        0,
        0,
        0,
        -1,
        0,
        0,
        0,
        -2.2,
        0,
        0,
        0,
        -1.8,
        0,
        0,
        0,
        1,
        0,
        0.3,
        0,
        0.3,
        -1,
        -1,
        -0.4,
        -2,
        -2,
        -3,
        -1.5,
        1,
        0.75,
        0.65,
        0.65,
        1,
        0,
        0,
        1,
    ],
    dtype="f",
)
scale = np.array(
    [
        0.32,
        0.65,
        0.32,
        0.2,
        0.6,
        0.4,
        1.6,
        1,
        0.75,
        0.5,
        0.8,
        0.8,
        0.8,
        0.6,
        1.6,
        1,
        1.4,
        1,
        1.6,
        1.4,
        1.4,
        1,
        1.6,
        1.4,
        0.5,
        0.5,
        0.5,
        0.5,
        0.5,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        0.35,
        0.32,
        0.32,
        0.17,
        0.28,
        1.15,
        1.15,
        0.5,
    ],
    "f",
)
if __name__ == "__main__":
    import time

    data = popdata(train)
    t = time.time()
    x, r = run(
        [initial],
        data,
        [(0, i, front, a) for a in [0, 1, 2, 3] for i in range(16)],
        True,
    )
    print(time.time() - t, seen)
    for name, y in zip(cols, x.T):
        print(name, y.reshape(4, -1).mean(1).round(3), y[:16].round(2))
    print("p99", np.percentile(r[:, :, 9], 99))
    print(
        "binned", r[:16, 3000:15000, :9].reshape(16, 8, 1500, 9).mean((0, 2)).round(3)
    )
