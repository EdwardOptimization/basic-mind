from envs_3d import *
import json


def gate():
    out = []
    for seed in range(801, 809):
        n = 6 + 2 * (seed % 2)
        row = [seed, n]
        for active in [False, True]:
            a = Env(seed, n)
            x, g = a.obs()
            scores = []
            ang = np.arctan2(a.m.body_pos[2::2, 1], a.m.body_pos[2::2, 0])
            vec = np.stack([np.cos(ang), np.sin(ang)], 1).repeat(2, 0)
            for t in range(1000):
                # dev-only calibrated servo with access to physical port configuration
                d = a.d
                u = np.clip(
                    0.18
                    + 0.12 * g[2]
                    - 0.12 * (vec @ g[:2])
                    - 0.52 * d.qpos[7:]
                    - 0.045 * d.qvel[6:],
                    -1,
                    1,
                )
                scores.append(a.score)
                x, g = a.step(u[a.port] * a.sign * active)
            row.append(np.mean(scores[200:500]))
        out.append(row)
    p, b = np.mean(out, 0)[2:]
    return dict(
        rows_seed_n_passive_servo=out,
        passive=p,
        active=b,
        passed=bool(p < 0.4 and b - p > 0.05 and all(i[3] > i[2] for i in out)),
    )


if __name__ == "__main__":
    data = gate()
    print(data)
    json.dump(data, open("results/task_gate.json", "w"), indent=2)
