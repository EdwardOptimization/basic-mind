from pathlib import Path
import ctypes as ct, subprocess, numpy as np, os

os.chdir(Path(__file__).resolve().parent)
os.environ.setdefault("OMP_NUM_THREADS", "30")
R = Path("results")
fields = ["front10", "rear160", "gain03", "mask40", "mask32", "healthyQ", "healthyC"]
oracle_fields = [0, 1, 2, 3, 5, 6]
arms = ["B0b-Full", "B0b-NoRefine", "B0b-NoFeelGate", "B0b-NoPlastic"]


def check(*names):
    for name in names:
        subprocess.run(["sha256sum", "--quiet", "-c", name + ".sha256"], check=True)


def streams():
    wx = np.zeros((16, 16500, 41))
    goals = np.empty((16, 2048, 2))
    for i in range(16):
        s = 8001 + i % 8
        D = (8 if i < 8 else 6) * 3 + 14
        gen = np.random.default_rng(20000 + s)
        wx[i, :, :D] = gen.normal(size=(16500, D)) * 0.0005
        wx[i, :, D : D + 3] = gen.normal(size=(16500, 3)) * 0.2
        wx[i, 1500:3000] *= 10
        a, l = np.random.default_rng(s).uniform([-np.pi, 0.6], [np.pi, 1], (2048, 2)).T
        goals[i] = np.column_stack((l * np.cos(a), l * np.sin(a)))
    return wx, goals


def ptr(x):
    if x is None:
        return None
    assert x.flags.c_contiguous
    return ct.c_void_p(x.ctypes.data)


class Engine:
    def __init__(self, path, stream=streams):
        check("initial", "inputs", "protocol")
        subprocess.run(["bash", "build.sh", path], check=True)
        self.lib = ct.CDLL(path)
        assert self.lib.init() == 4002000
        self.wx, self.goals = stream()
        self.zero = np.zeros((16, 16500, 8))

    def run(self, jobs, seconds, theta=None, hp=(0.095, 0.10), xp=None, record=False):
        tasks = np.array(jobs, "i")
        count = len(tasks)
        if theta is None:
            theta = np.zeros((1, 170))
        if xp is None:
            xp = self.zero
        assert theta.shape[1] == 170 and theta.dtype == np.float64
        rows = np.zeros((count, seconds, 48))
        digest = np.empty((count, 32), "u1") if record else None
        times = np.empty(count)
        h = np.array(hp, "d")
        self.lib.evaluate(
            count,
            *[ptr(a) for a in (tasks, self.wx, self.goals, xp, theta, h)],
            seconds,
            ptr(rows),
            ptr(digest),
            ptr(times),
        )
        assert (
            np.isfinite(rows).all()
            and np.all(rows[:, :, 10] == 0)
            and times.max() < 0.2
        )
        return dict(tasks=tasks, rows=rows, digest=digest, p99=times)
