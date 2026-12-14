"""One deterministic roster for the frozen fifth-layer test. No fitness or outcome filters."""

from lab10 import *
from columns import *
from itertools import combinations

RIVAL = ["tuned", "unicell", "nosynapse", "nodiff", "singlespine", "blank", "sham"]
CUT = {
    "flatten_grn": 32,
    "single_spine": 8,
    "unsynapse": 2,
    "freeze_edges_intact": 64,
    "freeze_edges_scrambled": 192,
    "plastic_scrambled": 128,
    "stop": 1,
    "lone": 256,
    "mute_silent": 512,
    "pool_ctx": 1024,
    "no_bootstrap": 8192,
    "echo": 16384,
    "unhold": 32768,
    "no_relax": 65536,
    "unbounded": 131072,
    "all_near": 262144,
    "unstable": 524288,
}
HABITAT = {
    "relax": (3, 0),
    "complex": (4, 0),
    "easy": (5, 0),
    "noprune": (3, 6144),
    "keep_edges": (3, 4096),
    "keep_cells": (3, 2048),
}
PANEL = [
    "solo_ABA",
    "solo_ABABABA",
    "solo_ABC",
    "pvp_ABA",
    "pvp_ABABABA",
    "pvp_ABC",
    "change",
]
LAPS = [72, 144, 72, 72, 144, 72, 96]


def arms(p):
    return list(HABITAT) if p == 6 else (AXES if p < 3 else ["main"]) + list(CUT)


def seats(p):
    return 6 if 3 <= p <= 5 else 1


def sample_count(c, p):
    return 2 + int(seats(p) == 6 and c % 3 == p - 3)


def basekey(w):
    return (int(w) * 2654435761 + 0x57A81CBD) & 0xFFFFFFFF


def noise(w, t, r):
    a = (basekey(w) + int(t) * 0x9E3779B9 + int(r) * 0x5A992D31) & 0xFFFFFFFF
    a = (a ^ (a >> 16)) * 0x7FEB352D & 0xFFFFFFFF
    a = (a ^ (a >> 15)) * 0x846CA68B & 0xFFFFFFFF
    return a ^ (a >> 16)


def phase_boundaries(w, p):
    return [20 * j + noise(w, j, 71) % 3 for j in range(1, 7 if p % 3 == 1 else 3)]


def plan(c, p, modes):
    s = seats(p)
    names = arms(p)
    n = 126 if s == 6 else 96
    j = np.zeros((n, len(names), 6), np.int32)
    idx = np.empty((n, len(names), s), np.uint32)
    # Last two dimensions are arm and physical seat, respectively.
    rosters = list(combinations(sorted(RIVAL), 5))
    for k in range(n):
        w = 1250000000 + p * 1000000 + c * 10000 + (k // 6 if s > 1 else k)
        first = 48 * 56 if p == 6 else phase_boundaries(w, p)[0] * 56
        if s == 6:
            team = [0] + [AXES.index(a) for a in rosters[k // 6]]
            team = team[-(k % 6) :] + team[: -(k % 6)]
        for i, label in enumerate(names):
            if p == 6:
                mode, cut = HABITAT[label]
            else:
                mode, cut = p % 3, CUT.get(label, 0)
            if s == 1:
                team = [AXES.index(label) if label in AXES else 0]
            focus = k % 6 if s == 6 else 0
            j[k, i, :] = [
                w,
                first * 256 + mode,
                0,
                56 if label == "stop" else first,
                cut,
                focus,
            ]
            idx[k, i] = [10 * c + a + (int(modes[c, a]) << 16) for a in team]
    return j, idx


def deployment(root):
    meta = json.loads((root / "FROZEN.json").read_text())
    for n in ["programs.npy", "modes.npy", "v10.i8"]:
        assert sha(root / n) == meta["hashes"][n]
    genes = np.load(root / "programs.npy")
    modes = np.load(root / "modes.npy")
    assert (
        meta["roles"] == AXES
        and genes[:, 0].tobytes() == (root / "v10.i8").read_bytes()
    )
    assert modes.shape == (16, 10) and genes.shape == (16, 10, 120)
    return genes.reshape(-1, 120), modes


def docket(modes):
    proof = []
    total = sample = 0
    worlds = set()
    births = 0
    for c in range(16):
        for p in range(7):
            j, ix = plan(c, p, modes)
            n = len(j)
            if seats(p) == 6:
                for name in RIVAL:
                    assert (
                        int((((ix[:, 0] & 65535) % 10) == AXES.index(name)).sum()) == 90
                    )
                assert np.all(ix[np.arange(126), 0, np.arange(126) % 6] == 10 * c)
                for w in range(21):
                    six = ix[w * 6 : (w + 1) * 6, 0]
                    assert (np.sort(six, axis=0) == np.sort(six[0])[:, None]).all()
            real = np.unique(j[:, :, 0])
            assert (
                len(real) == (21 if seats(p) == 6 else 96) and min(real) >= 1250000000
            )
            assert not (set(real) & worlds)
            worlds.update(real)
            dur = LAPS[p] * 56
            proof.append(
                [
                    c,
                    p,
                    n,
                    ix.size,
                    ix.size * dur,
                    sample_count(c, p) * ix[0].size * dur,
                    sha(j, ix),
                ]
            )
            births += ix.size
            total += ix.size * dur
            sample += sample_count(c, p) * ix[0].size * dur
    return dict(
        proof=proof,
        worlds=len(worlds),
        arms=[arms(p) for p in range(7)],
        columns=FIELDS154,
        rows=births,
        total=total,
        sample=sample,
    )


if __name__ == "__main__":
    path = Path(sys.argv[1])
    m = docket(deployment(path / "inputs")[1])
    print({k: m[k] for k in ("worlds", "rows", "total", "sample")})
    put(path / "design.json", m)
