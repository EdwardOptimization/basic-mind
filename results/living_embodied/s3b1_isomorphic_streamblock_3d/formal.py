from host import *
import json, subprocess, sys, shutil, time

slots = [25, 35, 45, 50, 55, 60]
all_bodies = bodies + ["hex"]
controls = ["NoPlastic", "WrongCue", "DoubleScale"]
cases = ["N32", "N64", "N128", "long"] + controls


def checklocks(*files):
    for f in files:
        subprocess.run(["sha256sum", "-c", f], check=True, stdout=subprocess.DEVNULL)


def lock(filename, files):
    with open(filename, "x") as out:
        for f in files:
            out.write(sha(f) + "  " + str(f) + "\n")


def candidates():
    return np.stack(
        [np.load("raw/" + s + ".npz")["states"][np.array(slots) - 1, 0] for s in names]
    ).astype("f")


def select():
    checklocks("initial.sha256", "training.sha256", "plan.sha256")
    assert not Path("LOCK.md").exists()
    dna = candidates()
    jobs = [[i, j, 64, i // 18, 1] for i in range(54) for j in range(8)]
    arr = []
    for body in bodies:
        a, h = trial(body, dna, jobs, range(2000000, 2000008))
        arr.append(a.reshape(9, 6, 8, 24))
        np.savez_compressed("raw/select_" + body + ".npz", metrics=a, trajectory=h)
        print(body, "selection", len(a), flush=True)
    val = fitness(np.mean(np.stack(arr)[..., [0,1,20,3,4]], axis=(0, 3)))
    ix = np.argmax(val, axis=1)
    lines = [
        "# S3-B1 九冠冻结",
        "",
        f"初始清单 {sha('initial.sha256')}，训练清单 {sha('training.sha256')}。",
        "",
        "|冠军|代|原生选择分|SHA-256|",
        "|---|---:|---:|---|",
    ]
    paths = []
    for i, name in enumerate(names):
        f = Path("raw/" + name + ".bin")
        dna[i, ix[i]].tofile(f)
        assert f.stat().st_size == 616
        paths.append(f)
        lines.append(f"|{name}|{slots[ix[i]]}|{val[i, ix[i]]:.17g}|{sha(f)}|")
    lock("champion.sha256", paths)
    Path("LOCK.md").write_text("\n".join(lines) + "\n")
    lock(
        "frozen.sha256",
        [
            "LOCK.md",
            "champion.sha256",
            "initial.sha256",
            "training.sha256",
            "plan.sha256",
        ]
        + ["raw/select_" + n + ".npz" for n in bodies],
    )
    print("\n".join(lines), flush=True)


def champions():
    checklocks(
        "initial.sha256",
        "training.sha256",
        "plan.sha256",
        "frozen.sha256",
        "champion.sha256",
    )
    return np.stack([np.fromfile("raw/" + name + ".bin", "<f4") for name in names])


def clear():
    dna = champions()
    from gates import check

    errors = {n: check(n, dna, np.arange(9) // 3) for n in bodies}
    Path("results/post.json").write_text(json.dumps(errors, indent=2))
    assert np.max(list(errors.values())) < 1e-5
    lock("clearance.sha256", ["frozen.sha256", "results/post.json"])


def unseal():
    champions()
    checklocks("clearance.sha256")
    assert (
        np.max(list(json.loads(Path("results/post.json").read_text()).values())) < 1e-5
    )
    assert not Path("raw/hex.xml").exists()
    shutil.copyfile("../s3b0_isomorphic_streamblock_3d/raw/hex.xml", "raw/hex.xml")
    lock("unseal.sha256", ["clearance.sha256", "raw/hex.xml"])


def exam():
    dna = champions()
    checklocks("clearance.sha256", "unseal.sha256")
    paths = []
    for body in all_bodies:
        for case in cases:
            width = int(case[1:]) if case in cases[:3] else 64
            jobs = [
                [i, j, width, i // 3, 2 if case == "DoubleScale" else 1]
                for i in range(3 if case in controls else 9)
                for j in range(32)
            ]
            a, h = trial(
                body,
                dna,
                jobs,
                range(3000000, 3000032),
                225 if case == "long" else 125,
                case,
            )
            path = f"raw/{body}_{case}.npz"
            np.savez_compressed(
                path, metrics=a.reshape(-1, 32, 24), trajectory=h.reshape(-1, 32, 32)
            )
            paths.append(path)
            print(time.strftime("%T"), body, case, len(a), a[:, 0].mean(), flush=True)
    lock("exam.sha256", paths)


if __name__ == "__main__":
    for action in sys.argv[1:]:
        dict(select=select, clear=clear, unseal=unseal, exam=exam)[action]()
