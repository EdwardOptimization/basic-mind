from models import *
from envs_3d import *
import sys, time, hashlib, json, multiprocessing as mp
from pathlib import Path

t.set_num_threads(1)
T = [4500, 750, 2250, 750]


def rollout(b, mode, seed, inject=False, short=False):
    w = World(b, seed)
    d = len(w.sense())
    net = Mind(d, w.n, len(w.g), mode, seed)
    inj = np.random.default_rng(321) if inject else None
    probes = []

    def probe():
        import copy

        agent = copy.deepcopy(net)
        agent.frozen = True
        agent.u *= 0
        agent.lat *= 0
        agent.k = 0
        for cell in agent.cells:
            cell.err = None
        test = World(b, seed, variant=99)
        rtest = np.random.default_rng(seed + 987)
        x = test.sense()
        data = []
        for j in range(600):
            if j % 150 == 0:
                test.goal()
            agent.prepare(x, test.g)
            a = agent.act(x, test.g)
            hist = test.step(a, False, rtest.normal(0, 0.18, 3), inj)
            y = test.sense()
            agent.observe(x, test.g, a, y)
            data.append(
                np.concatenate(
                    ([score(y, test.g), np.max(np.array(hist)[:, -1])], test.g, a, y)
                )
            )
            x = y
        probes.append(data)

    def episode(w, stages, r, save):
        goals = []
        rows = []
        x = w.sense() + r.normal(0, 0.0025, d)
        for i, stage in enumerate(stages):
            if i % 150 == 0:
                w.goal()
                goals.append(w.g)
            g = goals[26 + (i - 7500) // 150] if stage == 4 and i < 8100 else w.g
            net.prepare(x, g)
            k = net.k
            start = time.perf_counter_ns()
            a = net.act(x, g)
            ns = time.perf_counter_ns() - start
            force = r.normal(0, 1.8 if stage == 2 else 0.18, 3)
            hist = w.step(a, stage == 3, force, inj)
            state = w.sense()
            y = state + r.normal(0, 0.025 if stage == 2 else 0.0025, d)
            update = net.observe(x, g, a, y)
            if save and i in (4499, 7499):
                probe()
            if save:
                rows.append(
                    (
                        g,
                        a,
                        force,
                        hist,
                        state,
                        k,
                        net.s.copy(),
                        [c.hard for c in net.cells],
                        [c.hard for c in net.cells],
                        [c.snr for c in net.cells],
                        [c.err or 0 for c in net.cells],
                        update,
                        net.sleep,
                        ns,
                        score(state, g),
                        [c.steps for c in net.cells],
                    )
                )
            x = y
        return dict(
            zip(
                "goal action force sub state winner gate stiff maturity snr pred update sleep ns error steps".split(),
                map(np.asarray, zip(*rows)),
            )
        )

    if mode == 4:
        for j in range(20):
            net.u *= 0
            net.lat *= 0
            episode(
                World(b, seed, True, j),
                [1] * 600,
                np.random.default_rng(50000 + seed + j),
                False,
            )
        net.frozen = True
        net.lat *= 0
        net.u *= 0
    result = episode(
        w,
        np.repeat([1, 2, 3, 4], T)[: 96 if short else None],
        np.random.default_rng(seed + 800),
        True,
    )
    result["probe"] = np.array(probes)
    return result


def job(args):
    b, m, s, out = args
    file = Path(out) / f"{b}_{m}_{s}.npz"
    assert not file.exists()
    z = rollout(b, m, s)
    np.savez_compressed(file, **z)
    print(
        file,
        round(z["sub"][:, :, -1].max(), 5),
        np.round(
            [
                z["error"][a:b].mean()
                for a, b in [(3900, 4500), (4500, 5250), (6900, 7500), (7500, 7600)]
            ],
            3,
        ),
        np.round(z["stiff"][-1], 2),
        np.sum(z["gate"][[4499, 5249, 7499]] >= 0.5, 1),
        z["sleep"].mean().round(3),
        np.percentile(z["ns"], 99) / 1e6,
        flush=True,
    )


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


if __name__ == "__main__":
    out = sys.argv[1]
    seeds = [1, 2]
    if out == "raw":
        assert "DEV_ADAM" not in os.environ
        cfg = json.loads(Path("frozen.json").read_text())
        assert all(digest(k) == v for k, v in cfg["hash"].items())
        seeds = cfg["seeds"]
    Path(out).mkdir(exist_ok=True)
    with mp.get_context("fork").Pool(14) as pool:
        pool.map(
            job,
            [
                (b, m, s, out)
                for s in seeds
                for b in range(2)
                for m in (MODES if out == "raw" else [3])
            ],
            chunksize=1,
        )
