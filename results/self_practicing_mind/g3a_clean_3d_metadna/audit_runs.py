from run_g3a import *


def replay(job):
    s, b, k, _ = job
    w = World(B[b], s, 18000)
    m = w.m
    assert m.opt.timestep == 0.002 and (m.actuator_dynprm[:, 0] == 0.02).all()
    assert (m.actuator_dyntype == mj.mjtDyn.mjDYN_FILTEREXACT).all()
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    z = np.load(f"raw/{s}_{b}_{k}.npz")
    assert np.array_equal(w.goals, z["g"]) and w.initial == z["initial"] == 0
    tr = z["tr"]
    assert tr.shape == (18000, 6 + m.nu) and np.isfinite(tr[:, :6]).all()
    assert (
        np.nanmax(abs(tr[:, 6:])) <= 1
        and (tr[:, 5] > 0).all()
        and np.quantile(tr[:, 5], 0.99) < 1000000
    )
    assert (z["start"] == z["end"]) == (k >= 4)
    if k == 5:
        assert not tr[:, 6:].any()
    command = tr[:, 6:][:, w.order] * w.sign
    command[11000:15000, w.inj] = 0.25 - command[11000:15000, w.inj] * 0.5
    command *= 0.16 if b else 0.62
    force = w.forces * (0.12 if b else 0.045)
    force[9000:11000] *= 10
    ans = np.empty((18000, 5))
    worst = 0.0
    for i in range(18000):
        d.ctrl[:] = command[i]
        d.xfrc_applied[-1, :3] = force[i]
        for _ in range(10):
            mj.mj_step(m, d)
            if d.ncon:
                worst = max(worst, -d.contact.dist.min())
        mj.mj_forward(m, d)
        ans[i, :3] = (d.xmat[1, 2], d.xmat[1, 5], d.qpos[2]) if b else d.site_xpos[0]
        ans[i, 3] = d.xmat[1, 8]
        ans[i, 4] = max(0.0, -d.contact.dist.min(initial=0.0))
    assert np.array_equal(ans, tr[:, :5]) and worst < 0.026
    return worst


def evidence():
    locked()
    assert len(list(pathlib.Path("raw").glob("*.npz"))) == 120
    with mp.get_context("fork").Pool(6) as pool:
        cf = pool.map(run, [j + (True,) for j in jobs], chunksize=1)
        print("Counterfactual complete", max(cf), flush=True)
        maxima = pool.map(replay, jobs, chunksize=1)
    return dict(
        torque_max_delta=max(cf),
        bit_exact_runs=len(cf),
        independent_replays=len(maxima),
        substeps=len(maxima) * 180000,
        max_depth_mm=max(maxima) * 1000,
    )


if __name__ == "__main__":
    print(evidence())
