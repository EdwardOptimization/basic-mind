from grid153 import *
from contacts import dev
import shutil, csv


def stage_observer(path, prog):
    obs = path / "observer"
    obs.mkdir(exist_ok=True)
    for f in ["wire.h", "scalar.h", "shadow.cc", "mg10_shadow.py", "OBSERVER.md"]:
        shutil.copyfile(DIR / f, obs / f)
    (obs / "v10.i8").write_bytes(prog[:, 0].tobytes())
    with tempfile.TemporaryDirectory() as folder:
        dev(Path(folder), prog)
        shutil.copyfile(Path(folder) / "dev.z", obs / "dev.z")
        shutil.copyfile(
            Path(folder) / "build_gpu.log", path / "logs" / "observer_gpu.log"
        )
    txt = sp.check_output(
        [sys.executable, "-IB", str(obs / "mg10_shadow.py")], text=True
    )
    (path / "logs" / "shadow.json").write_text(txt)
    print(txt)
    assert json.loads(txt)["streams"] == 64 and json.loads(txt)["seconds"] < 3


def freeze(path):
    local = path / "local"
    cloud = path / "cloud/out"
    bank = np.load(path / "inputs" / "parents.npy")
    assert bank.shape == (16, 9, NGENE)
    hands, flags = grid()
    request = json.loads((path / "request.json").read_text())
    assert sha(hands, flags) == request["table"]
    assert sha(path / "inputs/parents.npy") == request["parents"]
    allgenes = np.zeros((16, 10, NGENE), np.int8)
    allgenes[:, :9] = bank
    modes = np.tile(np.array(MASK, np.uint32), (16, 1))
    rows = []
    total = np.zeros(2, np.int64)
    for source, expected in [(local, set(range(10))), (cloud, {0, *range(10, 16)})]:
        assert {int(x.stem[5:]) for x in source.glob("grid_*.npz")} == expected
    for c in range(16):
        name = f"grid_{c:02}.npz"
        with np.load((local if c < 10 else cloud) / name) as f:
            rec = dict(f)
        if not c:
            with np.load(cloud / name) as z:
                assert set(z.files) == set(rec)
                for k in rec:
                    equal(z[k], rec[k], k)
            overlap = {k: bytes(rec[k]).hex() for k in rec if k.startswith("h")}
        part = np.arange(COUNT, dtype=np.int32)
        for rnd in (0, 1):
            value = rec[f"r{rnd}_1"] + rec[f"r{rnd}_4"]
            assert value.shape == (len(part),) and np.all(value >= 0)
            ix = (
                np.argsort(-value, kind="stable")
                if not rnd
                else np.array(
                    sorted(
                        range(len(part)), key=lambda i: (-int(value[i]), int(part[i]))
                    )
                )
            )
            win = ix[0]
            part = part[ix[: (512, 1)[rnd]]]
            equal(part, rec[f"pick{rnd}"])
            total += rec[f"t{rnd}_1"] + rec[f"t{rnd}_4"]
        pick = int(part[0])
        allgenes[c, 9] = hands[pick]
        modes[c, 9] = flags[pick]
        rows.append(
            [
                c,
                pick,
                int(flags[pick]),
                rec["r1_1"][win] / (512 * 240),
                rec["r1_4"][win] / (512 * 240),
                int(value[win]),
                int((value == value.max()).sum()),
            ]
        )
    with (path / "grid.csv").open("w") as out:
        writer = csv.writer(out)
        writer.writerow("cluster grid_index flags solo_R pvp_R sum_ticks ties".split())
        writer.writerows(rows)
    np.save(path / "programs.npy", allgenes)
    np.save(path / "modes.npy", modes)
    (path / "v10.i8").write_bytes(allgenes[:, 0].tobytes())
    obs = path / "observer"
    assert (obs / "v10.i8").read_bytes() == (path / "v10.i8").read_bytes()
    hashes = {
        str(x.relative_to(path)): sha(x)
        for x in [
            path / "programs.npy",
            path / "modes.npy",
            path / "v10.i8",
            path / "grid.csv",
            path / "GRID.md",
            *sorted(obs.glob("*")),
        ]
    }
    put(
        path / "FROZEN.json",
        dict(
            time_utc=time.strftime("%FT%TZ", time.gmtime()),
            programs=[16, 10, NGENE],
            roles=AXES,
            hashes=hashes,
            parents=request["parents"],
            manual=request["table"],
            grid0_sha256=overlap,
            coverage=total.tolist(),
            scored_births=16 * 2097152,
            differences=0,
        ),
    )
    print(
        "grid",
        np.mean(np.array(rows)[:, 3:5], axis=0),
        total,
        sha(path / "FROZEN.json"),
    )


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    if sys.argv[2] == "observer":
        stage_observer(root, np.load(root / "inputs" / "parents.npy"))
    else:
        freeze(root)
