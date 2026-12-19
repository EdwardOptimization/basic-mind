"""Salvage independent rows after an M1 hard stop without extrapolating endpoints."""

from run_m2 import *
import inspect

step = Body.step


def guarded(self, u):
    if hasattr(self, "abort"):
        return self.last
    try:
        self.last = step(self, u)
    except AssertionError:
        assert np.isfinite(self.d.qpos).all() and np.isfinite(self.d.qvel).all()
        self.abort = dict(
            t=float(self.d.time),
            qpos=self.d.qpos.tolist(),
            qvel=self.d.qvel.tolist(),
            warnings=self.d.warning.number.tolist(),
        )
    return self.last


def save(bodies, labels, seed, name):
    failures = []
    for i, b in enumerate(bodies):
        if hasattr(b, "abort"):
            failures.append(
                dict(
                    arm=labels[i // 12],
                    body=i % 12,
                    invalid_from=round(b.abort["t"] / 0.02) - 150,
                    **b.abort,
                )
            )
    assert failures
    print(failures, flush=True)
    Path(f"failure_{seed}_{name}.json").write_text(json.dumps(failures, indent=2))


@t.no_grad()
def recover(seed, name):
    for f, v in json.load(open("frozen.json")).items():
        assert sha(f) == v
    assert not Path(f"raw/{seed}_{name}.npz").exists()
    # only insert logging of the failed row IDs, no change to actions
    src = inspect.getsource(run).replace(
        "    depth = np.array",
        "    save(bodies,labels,seed,name)\n    depth = np.array",
    )
    env = dict(globals())
    exec(src, env)
    Body.step = guarded
    env["run"](name, seed, init(seed))


if __name__ == "__main__":
    recover(int(sys.argv[1]), sys.argv[2])
