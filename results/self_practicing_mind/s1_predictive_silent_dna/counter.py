from run_s1 import *
from itertools import product


def counter(args):
    b, m, s = args
    file = f"raw/{b}_{m}_{s}.npz"
    z = rollout(b, m, s, inject=True)
    for _ in range(600):
        if file in Path("formal.log").read_text():
            break
        time.sleep(1)
    with np.load(file) as ref:
        for k, v in z.items():
            if k != "ns":
                assert ref[k].tobytes() == v.tobytes(), (file, k)
    print(file, flush=True)
    return file, digest(file)


if __name__ == "__main__":
    with mp.get_context("fork").Pool(10) as pool:
        records = dict(
            pool.map(
                counter,
                [(b, m, s) for s, b, m in product(range(101, 109), range(2), range(6))],
                chunksize=1,
            )
        )
    Path("results").mkdir(exist_ok=True)
    Path("results/injection.json").write_text(json.dumps(records, indent=2))
