from lab import *


def physics(item):
    seed, r = item
    m = mujoco.MjModel.from_xml_string(env["xml"]())
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    rng = np.random.default_rng(seed)

    def spawn():
        a = rng.uniform(-np.pi, np.pi)
        return d.qpos[:2] + rng.uniform(0.6, 1) * np.array([np.cos(a), np.sin(a)])

    goal = spawn()
    prev = np.zeros(8)
    vel = np.empty(len(r))
    checks = 0
    fallen = False
    healthy_fall = False
    for i, row in enumerate(r):
        if i in (3000, 15000):
            m.actuator_gear[[1, 3], 0] = 0 if i == 3000 else 1
            m.dof_damping[[7, 9]] = 10 if i == 3000 else 0.36
        d.ctrl[:] = prev * 0.68
        old = np.linalg.norm(goal - d.qpos[:2])
        mujoco.mj_step(m, d, nstep=4)
        if 3000 <= i < 15000:
            assert d.qfrc_actuator[7] == d.qfrc_actuator[9] == 0
            checks += 2
        fallen |= bool(d.xmat[1, 8] <= 0 or d.qpos[2] < 0.09)
        if i < 1500:
            healthy_fall = fallen
        new = np.linalg.norm(goal - d.qpos[:2])
        if new < 0.22:
            goal = spawn()
        vel[i] = (old - new) * 50000
        prev = row[15:].astype("d")
    return float(np.abs(vel - r[:, 0]).max()), checks, fallen, healthy_fall


if __name__ == "__main__":
    x, r = run([initial], popdata([1]), [(0, 0, 10, 0)], True)
    print(physics((1, r[0])))
