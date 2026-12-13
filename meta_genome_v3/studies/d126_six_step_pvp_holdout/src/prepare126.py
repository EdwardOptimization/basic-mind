"""Freeze a single exam manifest, inputs and seat schedules. Never invoke a policy."""

from frame126 import *

ORIGINS = {
    115: "65d4210a9769dbb9576e018f2cd9a0a740286316a5fa88e807ef1327c5d8d162",
    118: "43bbcd35108c0b7735a60c7a3d691ac72a01e414cdf83c808934152fb9e85738",
    121: "2d94ca6f00ed007cf80944b779b5db0c42520e1400ccaa7851e3045dd88e99b5",
    122: "f3556ec26116b90f492be9bb436395757c33969d4f5c841440e593b8456106ae",
    123: "a6968a704daca0b2ec65d011aad2e034b6bd5dfe3f6fcf45196b468bf29e671c",
    124: "939bf05a62e863716a5e0e37598eeef6653d472e49a9317db74ed3eb9097c321",
    125: "029611ce5109ac8c65818fe1d10f14c99dd261e914886aad0c1f2fd04e84580b",
}
REG = "cdc250e12dcb0b61ee270fbd98db063e6b2896645c45d4784c78b25e7be61729"
DESIGN = "71d3653259fe019d18ec83f65e1f14f4bea4a9fd2cb1b57c12a10185a94043db"


def bind_sources(root, upstream):
    for version, folder in upstream.items():
        assert sha(folder / "SHA256SUMS") == ORIGINS[version]
        subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=folder, check=True)
    subprocess.run(["sha256sum", "-c", "--quiet", "design.sha256"], cwd=root, check=True)
    assert sha(root / "DESIGN.md") == DESIGN == sha(HERE / "DESIGN.md")
    assert REG == sha(root / "HOLDOUT.md") == sha(HERE / "HOLDOUT.md") == sha(upstream[123] / "HOLDOUT.md")
    for name in ["body.h", "surface.h", "account.h", "check.h", "image.h", "records.h", "forge.py"]:
        for d in (123, 125):
            assert sha(HERE / name) == sha(upstream[d] / "src" / name)
    for name in ["mg2.h", "witness.h"]:
        assert sha(HERE / name) == sha(upstream[122] / "src" / name)
    for name, old, new in [
        ("branch.h", None, None),
        ("cell.h", "assert(pending==2&&y&&arm<4);", "assert(pending==2&&arm<4);"),
        ("scalar.h", "assert(y&&depth==2);", "assert(depth==2);"),
    ]:
        text = (upstream[118] / "src" / name).read_bytes()
        if old:
            assert text.count(old.encode()) == 1
            text = text.replace(old.encode(), new.encode())
        assert (HERE / "legacy" / name).read_bytes() == text
    source = (
        (upstream[122] / "src/relay_ref.cc")
        .read_text()
        .split("struct Document{")[1]
        .split("struct Historical {")[0]
    )
    assert ("struct Document{" + source) in (HERE / "history_image.h").read_text()
    chosen = np.load(upstream[125] / "deployment.npy", allow_pickle=False)
    assert digest(chosen) == "69af631ed688c86f6bbde6e9eb5ee6c40c2a83c60a4ee15665721b0c662e0639"
    assert chosen.dtype == np.int8 and chosen.shape == (16, 8, 284)
    eq(np.load(upstream[124] / "finalists.npy"), chosen[:, :7])
    eq(chosen[:, 0], np.fromfile(upstream[125] / "observer/v3_all.bin", "i1").reshape(16, 284))
    old = np.load(upstream[121] / "deployment.npy")[:, 0]
    ancient = np.fromfile(upstream[115] / "v1_all.bin", "i1").reshape(16, 200)
    prev = np.load(upstream[122] / "inputs/programs.npy")
    assert old.dtype == np.int8 and old.shape == (16, 304)
    eq(old, prev[:, 0])
    eq(ancient, prev[:, 5, :200])
    eq(old, np.fromfile(upstream[121] / "observer/v2_all.bin", "i1").reshape(16, 304))
    output = np.zeros((16, len(ROLES), 304), np.int8)
    deck = read(upstream[125] / "selection.json")["order"]
    for k, body in enumerate(ROLES):
        if k == 2:
            output[:, k] = old
        elif k == 3:
            output[:, k, :200] = ancient
        else:
            output[:, k, :284] = chosen[:, deck.index(body)]
    return output


def write(path, x):
    with path.open("xb") as f:
        np.save(f, x, allow_pickle=False)


def register(root):
    seen = []
    folder = root / "inputs"
    manifests = []
    for p, name in enumerate(PANELS):
        ids = np.arange((200 + p) * 10**6, (200 + p) * 10**6 + size(p), dtype="u4")
        assert int(ids.min()) >= 200_000_000 and int(ids.max()) <= 206_008_191
        rows, edges = setup(p, ids)
        seen.append(rows[:, 0, 0])
        write(folder / f"p{p}.npy", rows)
        write(folder / f"p{p}_edges.npy", edges)
        write(folder / f"p{p}_ids.npy", ids)
        manifests.append(
            dict(
                panel=name,
                worlds=size(p),
                start=int(ids[0]),
                stop=int(ids[-1]),
                ticks=ATTEMPTS[p] * 6,
                participants=rows.shape[1],
                births=size(p) * len(layout(p)),
                fields=digest(rows),
                boundaries=digest(edges),
            )
        )
    assert len(np.unique(np.concatenate(seen))) == sum(size(p) for p in range(7)) == 35840
    return manifests


def verify_worlds(root):
    # Independent direct construction of the schedule using the published formula.
    def mix_array(x):
        x = x % 2**32
        x = ((x ^ (x >> 16)) * 0x7FEB352D) % 2**32
        x = ((x ^ (x >> 15)) * 0x846CA68B) % 2**32
        return x ^ (x >> 16)

    for p in range(7):
        data = np.load(root / f"p{p}.npy", mmap_mode="r")
        ids = np.load(root / f"p{p}_ids.npy").astype("u8")
        edges = np.load(root / f"p{p}_edges.npy")
        n = 1024 if p in [3, 4, 5] else 8192
        slots = 108 if p in [3, 4, 5] else 14 if p < 3 else 3
        assert data.shape == (n, slots, 12) and data.dtype == np.uint32
        eq(ids, np.arange(n) + (p + 200) * 1000000)
        src = (ids * 2654435761 + 0x0B15CAFE) % 2**32

        def rng(i, j):
            return mix_array(src + i * 0x9E3779B9 + j * 0x6C8E9CF5)

        for k in range(1, 7):
            eq(edges[:, k - 1], 192 * k + rng(k, 505) % 32)
        head = data[:, 0, :8]
        eq(head[:, 0], src)
        assert not (data[..., :8] != head[:, None, :]).any()
        assert (head[:, 1] == p).all() and (head[:, 2] == [640, 1408, 640, 640, 1408, 640, 1024][p]).all()
        eq(head[:, 3], np.array([0, 0, 5, 4])[rng(0, 501) % 4])
        eq(head[:, 4], rng(0, 502) % 3)
        eq(head[:, 6], rng(0, 503))
        eq(head[:, 7], edges[:, 0])
        assert not head[:, 5].any()
        controls = data[0, :, 8:]
        assert not (data[..., 8:] != controls).any()
        if p in [3, 4, 5]:
            order = controls.reshape(6, 3, 6, 4)
            for rot in range(6):
                for mode in range(3):
                    for actor in range(6):
                        place = (actor + rot) % 6
                        eq(order[rot, mode, place], [actor, 0 if actor else mode, 0, place])
        elif p < 3:
            for row in range(14):
                eq(controls[row], [row, 0, 0, 0] if row < 10 else [0, row - 9, 0, 0])
        else:
            eq(controls, [[0, 0, 1, 0], [0, 3, 1, 0], [0, 0, 0, 0]])


def freeze(root, inputs):
    folder = root / "inputs"
    assert not list(folder.iterdir()) and len(inputs) == 7
    weights = bind_sources(root, dict(zip(ORIGINS, inputs)))
    manifests = register(root)
    verify_worlds(folder)
    total = sum(x["births"] for x in manifests)
    contacts = sum(x["births"] * x["ticks"] for x in manifests)
    assert total == 700416 and contacts == 3784310784
    write(folder / "genes.npy", weights)
    plan = dict(
        panels=manifests,
        arms=ROLES,
        solo=SOLO,
        contest=MODES,
        comfort=COMFORT,
        windows=WINDOWS,
        fields=METRICS,
        loaded_program_bytes=[284, 284, 304, 200, 284, 284, 284, 284, 284, 284],
        row_sha256=[digest(weights[:, k]) for k in range(10)],
        programs=digest(weights),
        upstream=ORIGINS,
        holdout=REG,
        design=DESIGN,
        births=total,
        ticks=contacts,
    )
    save(folder / "schema.json", plan)
    files = {
        f.relative_to(root).as_posix(): sha(f)
        for d in [HERE, folder]
        for f in sorted(d.rglob("*"))
        if f.is_file()
    }
    work = [[p, i] for i in range(16) for p in (1, 4, 0, 3, 2, 5, 6)]
    for local in [True, False]:
        save(
            root / ("local.json" if local else "cloud.json"),
            dict(
                stage=126,
                script="exam.py",
                files=files,
                order=work if local else work[::-1],
                gpu="5080" if local else "A100",
                save_local=local,
            ),
        )
    print(
        "registered",
        len(files),
        "files",
        total,
        "births",
        contacts,
        "positions per architecture",
        digest(weights),
    )


if __name__ == "__main__":
    freeze(Path(sys.argv[1]).resolve(), list(map(lambda x: Path(x).resolve(), sys.argv[2:])))
