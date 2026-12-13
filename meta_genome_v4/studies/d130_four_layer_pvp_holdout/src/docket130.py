"""Fixed design. The whole seat, stimulus and intervention schedule can be regenerated without the kernel."""

from lab import *

ORDER = ("main", "sham", "unicell", "private", "blind", "dry", "both", "nonplan", "blank", "tuned")
ROLES = ("main", "tuned", "unicell", "blank", "sham", "private")
AUX = ("blind", "dry", "both", "nonplan")
CUT = {"stop": 1, "unwire": 2, "lone": 4, "noplan": 8, "mask": 64, "single": 1, "bill": 16, "noprune": 32}
TESTS = ("stop", "unwire", "lone", "noplan", "mask")
SOLO = ROLES + AUX + TESTS + ("single", "bill")
ARENA = ("main",) + TESTS
COMFORT = ("turn", "noprune", "complex", "simple")
LABELS = ("aba", "repeat", "abc")
HOURS = (112, 240, 112, 112, 240, 112, 160)
PANEL = tuple("s_" + v for v in LABELS) + tuple("p_" + v for v in LABELS) + ("comfort",)
SCOPE = (4096, 4096, 4096, 512, 512, 512, 4096)
MODES = (0, 1, 2, 0, 1, 2, 4)
VERSION = "BMG4-receipts-01"
GENE = "82a5d223f9aa8c1f31c009b6b833272ad6f5e56520a6428102704c2aac91a470"
D129 = "a87519bdce0c51f9085c684b2dc528bfffa61826e6b1b31966c0fadfd4388738"
D127 = "c50a37cb4b1cc3ab60e1668c7b3cc09185004df25fe7d62a33643905c776a58d"
BATCH = (256, 256, 256, 48, 48, 48, 256)
METRICS = ("groups", "births", "ticks", "event_ints", "pool_bytes", "whole_groups", "prefix_ticks")


def arms(name):
    return SOLO if name.startswith("s_") else ARENA if name.startswith("p_") else COMFORT


def draws(i, episode, address):
    mask = 2**32 - 1
    x = (int(i) * 2654435761 + 0x46926B71 + int(episode) * 0x9E3779B9 + address * 0x5A992D31) & mask
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & mask
    x = ((x ^ (x >> 15)) * 0x846CA68B) & mask
    return (x ^ (x >> 16)) & 3


def knots(world):
    n = len(world)
    fluctuations = int(world[0, 3])
    return np.column_stack(
        [(32 * j + ((world[:, 4] >> (2 * j - 2)) & 3)).astype("i4") for j in range(1, fluctuations + 1)]
    ).reshape(n, fluctuations)


def layout(mode, indices):
    n = len(indices)
    amount = [2, 6, 2, 4, 4, 4][mode]
    result = np.zeros((n, 8), "u4")
    result[:, 0] = indices
    result[:, 1] = mode
    result[:, 2] = 3
    result[:, 3] = amount
    for j, world in enumerate(indices):
        result[j, 4] = sum(draws(world, m, 89) << (2 * m - 2) for m in range(1, amount + 1))
        result[j, 5] = draws(world, 0, 61)
    return result


def timetable(panel, fixture=False):
    j = PANEL.index(panel)
    n = 16 if fixture else SCOPE[j]
    p = 6 if panel.startswith("p_") else 1
    start = (801 + j if fixture else 410 + j) * 1000000
    world = layout(MODES[j], np.arange(start, start + n, dtype="u4"))
    assert len(np.unique(world[:, 0])) == n
    world = np.repeat(world, p, axis=0)
    founder = np.repeat(np.arange(16, dtype="i4"), p * n // 16)
    boundary = knots(world)
    switch = 24 * boundary[:, 0]
    focus = np.tile(np.arange(p, dtype="i4"), n)
    if panel == "comfort":
        ends = np.tile(np.array([1, 4, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160], "i4"), (n, 1))
    else:
        blocks = [np.full(len(world), a, "i4") for a in [1, 4, 16]]
        for start in boundary.T:
            blocks.extend([start, start + 4, start + 16])
        blocks.append(np.full(len(world), HOURS[j], "i4"))
        ends = np.column_stack(blocks)
    stops = np.ascontiguousarray(ends * 24, dtype="i4")
    assert np.all(stops[:, 1:] > stops[:, :-1])
    assert np.all(stops[:, -1] == HOURS[j] * 24)
    roster = np.array([ORDER.index(name) for name in ROLES])
    if p == 6:
        id_matrix = roster[(np.arange(6)[None, :] - focus[:, None]) % 6]
        eq(id_matrix[np.arange(n * 6), focus], 0)
        eq(id_matrix[np.arange(n * 6), (focus + 2) % 6], 2)
        eq(np.sort(id_matrix.reshape(n, 6, 6), axis=1), np.tile(np.sort(roster)[None, :, None], (n, 1, 6)))
    ids = []
    mods = []
    prefix = []
    terrain = []
    for arm in arms(panel):
        assign = change(len(world))
        assign[:, 2] = focus
        if p == 6:
            slots = id_matrix
        else:
            slots = np.full((n, 1), ORDER.index(arm) if arm in ORDER else 0)
        assign[:, 3] = np.sum((slots == 2) * (256 << np.arange(p)), axis=1)
        assert np.all((assign[:, 3] & 1) == 0)
        assign[:, 1] = CUT.get(arm, 0)
        branch = np.zeros(len(world), "i4")
        if arm in CUT and arm != "single":
            if arm == "stop":
                branch.fill(24)
            elif arm == "noprune":
                branch.fill(64 * 24)
            else:
                branch = switch.copy()
            assign[:, 0] = branch
        if arm == "complex":
            branch.fill(64 * 24)
        ids.append((10 * founder[:, None] + slots).astype("u2"))
        mods.append(assign)
        prefix.append(branch)
        terrain.append(dict(complex=3, simple=5).get(arm, MODES[j]))
    return dict(
        world=world,
        edges=boundary.astype("i4"),
        stops=stops,
        founder=founder,
        focal=focus,
        ids=np.stack(ids),
        mods=np.stack(mods),
        prefix=np.stack(prefix),
        mode=np.array(terrain, "i4"),
    )


def planned(panel, run, idx, lo, hi):
    span = HOURS[PANEL.index(panel)] * 24
    area = run["world"][lo:hi].copy()
    area[:, 1] = run["mode"][idx]
    return (
        run["ids"][idx, lo:hi],
        area,
        span,
        run["mods"][idx, lo:hi],
        run["stops"][lo:hi],
        run["prefix"][idx, lo:hi],
    )


def read(root, panel, fixture=False):
    with np.load(root / "inputs" / (panel + ".npz")) as f:
        data = {k: f[k] for k in f}
    truth = timetable(panel, fixture)
    assert sorted(data) == sorted(truth)
    for k in truth:
        assert truth[k].dtype == data[k].dtype and truth[k].shape == data[k].shape
        eq(truth[k], data[k])
    return data


def bank(root, fixture):
    x = np.load(root / "inputs" / "programs.npy")
    assert x.shape == (16, 10, GENES) and x.dtype == "i1" and x.flags.c_contiguous
    if fixture:
        assert digest(x) != GENE
    else:
        assert digest(x) == GENE
    return x.reshape(160, GENES)


def write(root, x, fixture=False):
    r = root / "inputs"
    r.mkdir()
    npy(r / "programs.npy", x)
    bank(root, fixture)
    rows = {}
    for j, name in enumerate(PANEL):
        data = timetable(name, fixture)
        pack(r / (name + ".npz"), **data)
        c = len(data["world"])
        a = len(arms(name))
        s = data["ids"].shape[-1]
        t = c * a * s * 24 * HOURS[j]
        rows[name] = dict(
            worlds=c // s,
            rotations=s,
            arms=arms(name),
            seats=s,
            groups=c * a,
            births=c * a * s,
            ticks=t,
            prefix_ticks=int(data["prefix"].sum() * s),
            step=BATCH[j] if not fixture else (16 if s == 1 else 24),
            hash=sha(r / (name + ".npz")),
        )
    data = dict(
        script="terminal130.py",
        fixture=fixture,
        protocol=VERSION,
        fingerprint=sha(r / "programs.npy"),
        panels=rows,
        order=ORDER,
    )
    save(root / "request.json", data)
    if not fixture:
        assert sum(u["births"] for u in rows.values()) == 557056
    return data
