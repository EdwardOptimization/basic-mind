from analysis import *
import analysis as a


def audit():
    p = a.root / "results/audit.json"
    data = json.loads(p.read_text())
    depth = [float(a.load(s, n, "open")["depth"].max()) for s in seeds for n in zoo]
    replay = json.loads(Path("results/replay.json").read_text())
    shifts = json.loads(Path("supplement/shifts.json").read_text())
    data.update(
        parameters=17902,
        fp32_bytes=71608,
        initial_placement_valid=a.root == Path("supplement"),
        depth_valid=max(depth) < 0.026,
        max_open_depth_m=max(depth),
        max_closed_depth_m=max(replay.values()),
        translated_bodies=0 if a.root == Path(".") else len(shifts),
        phase="locked" if a.root == Path(".") else "posthoc_placement",
        closed_replay_groups=len(replay),
        seeds=list(seeds),
    )
    p.write_text(json.dumps(data, indent=2))
    print(data)


if __name__ == "__main__":
    for a.root in [Path("."), Path("supplement")]:
        audit()
    a.root = Path(".")
    rows = []
    for s in seeds:
        for n in walk[:2]:
            d = load(s, n, 1)
            for i, k in enumerate(d["hit"]):
                h = d["trace"][:, 4, i, k]
                for t in range(200):
                    rows.append([s, n, i, k, t, h[t, 30], (h[t, 13] - h[t, 29]) ** 2])
    pd.DataFrame(rows, columns="seed body pair joint step alpha mse".split()).to_csv(
        "results/recovery.csv", index=False
    )
