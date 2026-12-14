"""Immutable fixtures and D134 schedule. No landscape execution. Panel number, founder and seat are separate."""

from lab import *
import shutil

HOLDOUT = "8b376b2858e78213386cf1d127268dcb6d0b39df4605eb155b034da32040574f"
PHYSICAL = "98712d8a50bd65b76e17f1e89e034894394a95e5193fab509fdd63598b3cc0b2"
BANK = "77fa12b68db717e291b3b80d46ae29d65e04fe9d0006a64f2101a4a2ceac1269"
LOCK = "7eed674aa3605ec2b4bd8aa9b8626e93b86dd4f0a0a4009d2bea7341fb9be399"
GATE = "36a944413a3d75dca66a00771193b1fe9943463005e84393908fc4ac7c2090c3"
VERSION = "D134:5.1"
ORDER = ("main", "sham", "unicell", "nosynapse", "private", "nonplan", "blind", "neutral", "blank", "tuned")
NATIVE = (0, 0, 1, 256, 0, 8, 0, 2048, 0, 0)
SIX = ("main", "tuned", "unicell", "nosynapse", "blank", "sham")
CUTS = {
    "unsynapse": 2,
    "scramble_tags": 16,
    "stop": 1,
    "lone": 4,
    "noplan": 8,
    "norelay": 4096,
    "flat": 2048,
    "mask": 64,
    "bill": 8192,
}
COMFORT = {
    "turn": (3, 0),
    "noprune": (3, 32),
    "noedgeprune": (3, 512),
    "complex": (4, 0),
    "simple": (5, 0),
    "nocellprune": (3, 1024),
}
PANEL = ("s_aba", "s_repeat", "s_abc", "p_aba", "p_repeat", "p_abc", "comfort")
SPAN = (112, 240, 112, 112, 240, 112, 160)
BATCH = (192, 96, 192, 36, 18, 36, 96)
SWITCH = (2, 6, 2, 4, 4, 0)
MERIT = ("tuned", "unicell", "nosynapse", "blank", "sham")
TARGET = ("unsynapse", "scramble_tags", "stop", "lone", "noplan")
WIDTH = 32
FORMAL = "release"
FIX = ("smoke", "sandbox")
W = WORLDS_1 = (192, 192, 192, 24, 24, 24, 192)


def arms(panel):
    return (
        tuple(COMFORT)
        if panel == "comfort"
        else (("main",) if panel.startswith("p") else ORDER) + tuple(CUTS)
    )


def length(panel):
    return SPAN[PANEL.index(panel)] * WIDTH


def seats(panel):
    return 6 if panel.startswith("p") else 1


def arena(panel):
    return "pvp" if seats(panel) == 6 else "comfort" if panel == "comfort" else "solo"


def founders(kind):
    assert kind in (*FIX, FORMAL)
    return 2 if kind == "smoke" else 16


def slices(kind):
    return (
        [list(range(a, a + 4)) for a in range(0, 16, 4)]
        if kind == FORMAL
        else [list(range(founders(kind)))]
    )


def origin(kind, panel):
    return ({FORMAL: 600, "sandbox": 820, "smoke": 830}[kind] + PANEL.index(panel)) * 1000000


def per_seed(kind, panel):
    return W[PANEL.index(panel)] if kind == FORMAL else (1 if seats(panel) > 1 else 2)


def size(kind, panel):
    return per_seed(kind, panel) * seats(panel)


def batch(kind, panel):
    j = PANEL.index(panel)
    if kind != FORMAL:
        return min(size(kind, panel) * founders(kind), 24 if seats(panel) == 6 else 32)
    return BATCH[j]


def entropy(ids, stream):
    h = (ids.astype("u8") * 2654435761 + 0x571C49B5 + stream * 0x5A992D31).astype("u4")
    h = (h ^ (h >> 16)) * np.uint32(0x7FEB352D)
    h = (h ^ (h >> 15)) * np.uint32(0x846CA68B)
    return h ^ (h >> 16)


def cards(kind, panel):
    per = per_seed(kind, panel)
    n = per * founders(kind)
    j = PANEL.index(panel)
    p = seats(panel)
    w = np.zeros((n, 8), "u4")
    w[:, 0] = np.arange(origin(kind, panel), origin(kind, panel) + n, dtype="u4")
    assert (kind == FORMAL) == bool(np.all(w[:, 0] < 800000000))
    mode = 3 if j == 6 else j % 3
    w[:, 1:5] = mode, 5, SWITCH[mode], 2 + (mode == 2)
    w[:, 5] = entropy(w[:, 0], 19) & 3
    w[:, 7] = entropy(w[:, 0], 18) & 4095
    w = np.repeat(w, p, axis=0)
    groups = len(w)
    slot = np.arange(groups, dtype="i4")
    main = slot % p
    seed = slot // (p * per)
    stations = np.array([ORDER.index(r) for r in SIX] if p == 6 else [0])
    ids = (10 * seed[:, None] + stations[(np.arange(p) - main[:, None]) % p]).astype("u2")
    fixed = np.zeros(groups, "i4")
    if p > 1:
        for name, bit in (("unicell", 8), ("nosynapse", 14)):
            fixed |= 1 << (bit + (main + SIX.index(name)) % p)
        eq(ids[slot, main], 10 * seed)
    first = np.full(groups, 2048, "i4") if j == 6 else (32 + w[:, 7].astype("i4") % 4) * 32
    return dict(world=w, seed=seed, station=main, ids=ids, fixed=fixed, first=first)


def bank(root, kind):
    x = np.load(root / "inputs/programs.npy", allow_pickle=False)
    assert x.shape == (16, 10, 384) and x.dtype == "i1" and x.flags.c_contiguous
    assert (digest(x) == BANK) == (kind == FORMAL)
    if kind != FORMAL:
        eq(x, dummy())
    return x.reshape(160, GENES)


def dummy():
    # No copy of the elected actors enters synthetic software tests.
    rng = np.random.default_rng(1349001)
    x = rng.integers(-26, 27, size=(16, 10, 384), dtype="i1")
    x[:, 0] = rng.integers(-2, 3, size=(16, 384), dtype="i1")
    x[:, 0, 64::20] = np.array([24, -32, 12, 32, 0, 5, 20, 0, 14, 23, 16, 4, 27, 32, -6, 8], "i1")
    x[1::2, 0, 84] = -4
    x[::3, 0, 64 + 20 * 14] = -48
    return x


def assignments(panel, roster, key, lo, hi):
    assert 0 <= lo < hi <= len(roster["world"]) and key in arms(panel)
    idx = slice(lo, hi)
    world = roster["world"][idx]
    ids = roster["ids"][idx]
    ch = np.zeros((hi - lo, 4), "i4")
    ch[:, 2] = roster["station"][idx]
    ch[:, 3] = roster["fixed"][idx]
    forks = np.zeros(hi - lo, "i4")
    if key in COMFORT:
        mode, op = COMFORT[key]
        world = world.copy()
        world[:, 1] = mode
        world[:, 3] = SWITCH[mode]
        if key not in ("turn", "simple"):
            forks[:] = 2048
            ch[:, 0] = 2048
            ch[:, 1] = op
    elif key in CUTS:
        forks[:] = 32 if key == "stop" else roster["first"][idx]
        ch[:, 0] = forks
        ch[:, 1] = CUTS[key]
    elif seats(panel) == 1:
        role = ORDER.index(key)
        ids = ids.copy()
        ids[:, 0] += np.uint16(role)
        ch[:, 1] = NATIVE[role]
    else:
        assert key == "main"
    return ids, world, ch, forks


def read(root, panel, kind):
    raw = cards(kind, panel)
    with np.load(root / "inputs" / (panel + ".npz")) as f:
        assert set(f.files) == set(raw)
        for key, value in raw.items():
            a = f[key]
            assert a.shape == value.shape and a.dtype == value.dtype and a.tobytes() == value.tobytes()
    return raw


def plan(root, kind, selected, i):
    sections = {}
    acc = dict(blocks=0, births=0, slots=0, prefix=0)
    for panel in PANEL:
        z = read(root, panel, kind)
        p = seats(panel)
        t = length(panel)
        step = batch(kind, panel)
        n = size(kind, panel)
        lo = selected[0] * n
        hi = (selected[-1] + 1) * n
        assert hi - lo == len(selected) * n and (hi - lo) % step == 0 and step % p == 0
        assert z["ids"].shape == (founders(kind) * n, p)
        seeds = z["seed"][lo:hi]
        assert set(seeds.tolist()) == set(selected)
        hashes = {}
        prefix = 0
        for key in arms(panel):
            data = assignments(panel, z, key, lo, hi)
            hashes[key] = [digest(v) for v in data]
            prefix += int(data[-1].sum()) * p
        total = (hi - lo) * len(arms(panel)) * p
        q = dict(blocks=(hi - lo) // step * len(arms(panel)), births=total, slots=t * total, prefix=prefix)
        for name in acc:
            acc[name] += q[name]
        sections[panel] = dict(
            lo=lo,
            hi=hi,
            step=step,
            seats=p,
            span=t,
            arms=list(arms(panel)),
            inputs=hashes,
            sheet=sha(root / "inputs" / (panel + ".npz")),
            **q,
        )
    return dict(
        script="terminal134.py",
        version=VERSION,
        job="all",
        kind=kind,
        chunk=i,
        groups=selected,
        bank=digest(bank(root, kind)),
        order=list(ORDER),
        native=list(NATIVE),
        file=sha(root / "inputs/programs.npy"),
        original=LOCK if kind == FORMAL else "random",
        holdout=HOLDOUT,
        physics=PHYSICAL,
        total=acc,
        panels=sections,
    )


def submit(root, kind, source=None):
    assert kind in (*FIX, FORMAL)
    inputs = root / "inputs"
    request = root / "dispatch"
    inputs.mkdir()
    request.mkdir()
    if kind == FORMAL:
        assert source and sha(source / "SHA256SUMS") == GATE and sha(source / "freeze/SEALED.json") == LOCK
        assert sha(root / "HOLDOUT.md") == HOLDOUT and sha(root / "PHYSICS.md") == PHYSICAL
        seal = load(source / "freeze/SEALED.json")
        assert seal["programs"] == BANK and seal["order"] == list(ORDER) and seal["native"] == list(NATIVE)
        shutil.copyfile(source / "checked/programs.npy", inputs / "programs.npy")
        raw = bank(root, kind).reshape(16, 10, 384)
        assert raw[:, 0].tobytes() == (source / "observer/v5.i8").read_bytes()
        for j in range(16):
            assert raw[j, 0].tobytes() == (source / "freeze" / f"main-{j:02d}.i8").read_bytes()
    else:
        assert source is None
        npy(inputs / "programs.npy", dummy())
    for panel in PANEL:
        pack(inputs / (panel + ".npz"), **cards(kind, panel))
    configs = []
    for i, selected in enumerate(slices(kind)):
        cfg = plan(root, kind, selected, i)
        save(request / f"chunk{i}.json", cfg)
        configs.append(cfg)
    counts = {k: sum(c["total"][k] for c in configs) for k in configs[0]["total"]}
    if kind == FORMAL:
        assert counts["births"] == 608256 and counts["slots"] == 3013607424
    save(
        request / "plan.json",
        dict(
            kind=kind,
            totals=counts,
            sets=slices(kind),
            sources={p.name: sha(p) for p in sorted(request.glob("chunk*.json"))},
        ),
    )
    print(kind, counts, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    submit(Path(sys.argv[1]), sys.argv[2], *(map(Path, sys.argv[3:])))
