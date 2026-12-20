import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import time, hashlib, json, copy, ctypes as ct, sys
from pathlib import Path
from multiprocessing import Pool
from morph_gen import make, mj, np, names
from driver import Driver

advance = ct.CDLL("./contact.so").advance
advance.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p]
advance.restype = None


def step(m, d, p, n=8):
    advance(m._address, d._address, n, p.ctypes.data)


def drop(m, flip=False):
    d = mj.MjData(m)
    if flip:
        d.qpos[3:7] = [0, 1, 0, 0]
    mj.mj_forward(m, d)
    h = (
        d.geom_xpos[1:, 2]
        - abs(d.geom_xmat[1:, 8]) * m.geom_size[1:, 1]
        - m.geom_size[1:, 0]
    ).min()
    d.qpos[2] += 0.003 - h
    mj.mj_forward(m, d)
    return d


def prepare(kind, seed):
    rejected = []
    for attempt in range(300):
        xml, legs = make(kind, seed, attempt)
        m = mj.MjModel.from_xml_string(xml)
        d = drop(m)
        if d.ncon:
            rejected.append("overlap")
            continue
        p = np.zeros(4)
        step(m, d, p, 12000)
        if p[0] >= 0.026 or max(abs(d.qvel)) > 0.1 or d.warning.number.any():
            rejected.append(p.tolist() + [float(max(abs(d.qvel)))])
            continue
        return m, xml, legs, rejected, p
    raise ValueError((kind, seed, rejected[:3]))


def pose(d):
    R = d.xmat[1]
    return np.array([*d.qpos[:2], np.arctan2(R[3], R[0])])


def sense(prev, now, target):
    x, y, w = now - prev
    c, s = np.cos(prev[2]), np.sin(prev[2])
    a, b = target - now[:2]
    return np.round(
        [
            x * c + y * s,
            y * c - x * s,
            np.arctan2(np.sin(w), np.cos(w)),
            np.angle(complex(a, b) * np.exp(-1j * now[2])),
            np.hypot(a, b),
        ],
        9,
    )


arms = [
    "full",
    "go",
    "random",
    "stand",
    "right",
    "resume",
    "passive",
    "flip",
    "frozen",
    "lock",
    "old",
]


def policy(tag, t):
    return dict(
        mode={
            "passive": "passive",
            "right": "full",
            "flip": "full",
            "frozen": "full",
            "lock": "full",
            "old": "full",
        }.get(tag, tag),
        freeze=tag == "frozen" and t >= 300,
        adapt=tag in ("full", "flip", "frozen", "lock", "old")
        and not (tag == "old" and t >= 300),
    )


def run(job, save=True):
    kind, seed, folder = job
    key = kind + str(seed)
    start = time.perf_counter()
    m, xml, legs, rejected, p = prepare(kind, seed)
    n = m.nu
    rng = np.random.default_rng([seed, 77])
    wire = rng.permutation(n)
    sign = rng.choice([-1, 1], n)
    offsets = rng.choice([-1, 1], 64) * rng.uniform(np.pi / 3, 2 * np.pi / 3, 64)
    d = drop(m)
    ctrl = Driver(n)
    logs = {}
    health = {}
    costs = []

    def episode(tag, d, c, T):
        meter = np.zeros(4)
        prev = pose(d)
        goal = None
        count = 0
        damage = np.ones(n)
        joint = -1
        log = np.empty((T, 13 + 3 * n))
        for t in range(T):
            now = pose(d)
            if goal is None:
                angle = now[2] + offsets[count]
                goal = now[:2] + [np.cos(angle), np.sin(angle)]
            if t == 300 and tag in arms[7:]:
                joint = int(np.argmax(abs(log[:300, 13 + n : 13 + 2 * n]).sum(0)))
                if tag in arms[7:9]:
                    damage[joint] = -0.45
                else:
                    damage[joint] = 0.05
                    m.dof_damping[6 + joint] *= 15
            obs = sense(prev, now, goal)
            z = d.xmat[1, 8]
            q, v = d.qpos[7:].copy(), d.qvel[6:].copy()
            a = time.perf_counter_ns()
            u = c.step(q, v, z, obs[:3], obs[3:], **policy(tag, t))
            costs.append(time.perf_counter_ns() - a)
            d.ctrl[:] = damage * sign * u[wire]
            prev = now
            step(m, d, meter)
            dist = np.linalg.norm(goal - d.qpos[:2])
            hit = dist <= 0.25
            log[t] = [*now, *goal, z, *obs, obs[4] - dist, hit, *q, *v, *u]
            if hit:
                count += 1
                goal = None
        if tag in ("lock", "old"):
            m.dof_damping[:] = original
        assert np.isfinite(log).all() and not d.warning.number.any()
        logs[tag] = log
        logs[tag + "_end"] = np.r_[pose(d), d.xmat[1, 8], d.qpos[7:], d.qvel[6:]]
        health[tag] = meter.tolist() + [joint, c.retries]

    episode("learn", d, ctrl, 2670)
    ctrl.finish_learning(
        d.qpos[7:], d.xmat[1, 8], sense(logs["learn"][-1, :3], pose(d), np.zeros(2))[:3]
    )
    paired = wire[ctrl.order] == ctrl.wire
    correct = paired & (sign[ctrl.order] == ctrl.sign)
    inv = drop(m, True)
    setup = np.zeros(4)
    for i in range(300):
        inv.qpos[3:7] = [0, 1, 0, 0]
        inv.qvel[3:6] = 0
        step(m, inv, setup, 1)
    inv.qpos[3:7] = [0, 1, 0, 0]
    inv.qvel[:] = 0
    mj.mj_forward(m, inv)
    original = m.dof_damping.copy()
    for j, tag in enumerate(arms):
        episode(
            tag,
            copy.copy(inv if 4 <= j < 7 else d),
            copy.deepcopy(ctrl),
            1500 if j < 4 else 750 if j < 7 else 900,
        )
    info = dict(
        key=key,
        n=n,
        legs=legs,
        rejected=rejected,
        off=p.tolist(),
        setup=setup.tolist(),
        initial=0,
        health=health,
        wire=wire.tolist(),
        sign=sign.tolist(),
        paired=int(paired.sum()),
        correct=int(correct.sum()),
    )
    if save:
        path = Path(folder) / key
        np.savez(path, **logs)
        path.with_suffix(".xml").write_text(xml)
        info.update(
            ms=np.array(
                [np.mean(costs), *np.percentile(costs, [50, 95, 99, 100])]
            ).tolist(),
            elapsed=time.perf_counter() - start,
        )
        path.with_suffix(".json").write_text(json.dumps(info))
        print(
            key,
            n,
            paired.sum(),
            correct.sum(),
            np.round(logs["full"][:, 11:].sum(0)[:2], 2),
            round(max(x[0] for x in health.values()), 5),
            round(info["elapsed"], 2),
            flush=True,
        )
    return logs, info, ctrl


def worker(job):
    run(job)


jobs = [("Rand", s, "raw") for s in range(1001, 1025)] + [
    (k, 2000 + i * 100 + s, "raw")
    for i, k in enumerate(names[1:])
    for s in range(1, 13)
]
if __name__ == "__main__":
    if sys.argv[1] == "dev":
        jobs = [("Rand", s, "dev") for s in range(1, 7)]
    else:
        assert sys.argv[1] == "formal" and not list(Path("raw").glob("*"))
        for f, h in json.load(open("frozen.json")).items():
            assert hashlib.sha256(Path(f).read_bytes()).hexdigest() == h
    with Pool(min(16, len(jobs))) as pool:
        pool.map(worker, jobs, 1)
