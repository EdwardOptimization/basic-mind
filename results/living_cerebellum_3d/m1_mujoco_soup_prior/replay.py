from soup_3d import *
import multiprocessing as mp


def replay(args):
    seed, name, flip = args
    x = np.load(f"raw/{seed}_{name}_{flip}.npz")["trace"]
    depths = []
    for k in range(x.shape[1]):
        for i in range(16):
            b = Body(name, seed, 3, i)
            y = x[:, k, i]
            assert np.array_equal(b.obs()[0], y[0, :, :13])
            for row in y:
                z, R = b.step(row[:, 28])
                assert np.array_equal(z, row[:, 13:26])
            depths.append(float(b.depth))
    return max(depths)


if __name__ == "__main__":
    with mp.Pool(8) as pool:
        jobs = [
            (s, n, f)
            for s in range(31, 36)
            for n in ("Snake6", "Quad8", "Hex12")
            for f in range(1 + (n != "Hex12"))
        ]
        result = pool.map(replay, jobs)
        print(max(result))
        assert max(result) < 0.026
        Path("results/replay.json").write_text(
            json.dumps(dict(zip(map(str, jobs), result)), indent=2)
        )
