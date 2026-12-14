"""After-the-fact TD and address audit using the frozen physical contact stream only."""

import json, sys, subprocess, struct, zlib, tempfile, ctypes as ct, hashlib, csv
from pathlib import Path
import numpy as np
from design146 import INDEX, plan, deployment, PANEL

HERE = Path(__file__).resolve().parent


def replay(root, obs, out):
    full = zlib.decompress((root / "local/terminal.z").read_bytes())
    assert full[:5] == b"MG8S\1"
    n = struct.unpack_from("<I", full, 5)[0]
    assert n == 128
    dna = (obs / "v8.i8").read_bytes()
    assert dna == (root / "inputs/v8.i8").read_bytes()
    _, modes = deployment(root / "inputs")
    pos = 9
    keys = set()
    totals = np.zeros(9, "i8")
    metrics = []
    decisions = []
    details = []
    with tempfile.TemporaryDirectory() as d:
        lib = Path(d) / "read.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                "-I",
                str(obs),
                str(obs / "shadow.cc"),
                str(HERE / "check_td.cc"),
                "-o",
                lib,
            ],
            check=True,
        )
        dll = ct.CDLL(str(lib))
        fn = dll.shadow
        fn.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_int, ct.c_void_p, ct.c_void_p]
        fn.restype = ct.c_int
        check = dll.check
        check.argtypes = [ct.c_char_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p]
        check.restype = ct.c_int
        for index in range(n):
            c, p, number, dur = struct.unpack_from("<BBHI", full, pos)
            assert number == 0
            keys.add((c, p))
            expected = full[pos + 8 : pos + 40]
            pos += 40
            raw = full[pos : pos + 20 * dur]
            pos += 20 * dur
            f = np.zeros((dur, 48), dtype="<i4")
            b = np.zeros((dur, 1988), dtype="u1")
            prog = dna[120 * c : 120 * c + 120]
            assert fn(prog, raw, dur, f.ctypes.data, b.ctypes.data) == 0
            h = hashlib.sha256(f)
            h.update(b)
            assert h.digest() == expected
            tallies = np.zeros(9, "i8")
            err = check(prog, f.ctypes.data, b.ctypes.data, dur, tallies.ctypes.data)
            assert not err, (c, p, err)
            totals += tallies
            if p >= 6:
                continue
            counts = np.load(
                root / ("local" if c < 10 else "cloud/out") / f"c{c:02d}.npz"
            )
            row = counts[f"p{p}"][0, 0, 0]
            counts.close()
            after = int(plan(c, p, modes)[0][0, 0, 3])
            assert (
                row[INDEX["ACT"]] == tallies[0]
                and row[INDEX["QWRITE"]] == f[:, 28].sum()
            )
            assert row[INDEX["POST_ACT"]] == (f[after:, 3] != 0).sum()
            assert row[INDEX["RETURNED"]] == (f[after:, 4] == 2).sum()
            for h in range(after, dur - 2):
                # Two consecutive physical returns separated by one entry. Both contacts and
                # the preceding entry must fall in this same trip, no hidden map is used.
                if (
                    h % 56 == 0
                    or h % 56 >= 54
                    or f[h, 4] != 2
                    or f[h - 1, 4] != 1
                    or f[h + 2, 4] != 2
                    or f[h + 1, 4] != 1
                ):
                    continue
                first = f[h - 1]
                again = f[h + 1]
                if (
                    first[19] != again[19]
                    or first[44] != again[44]
                    or first[3] != again[3]
                ):
                    continue
                work, ctx, act = int(first[19]) - 1, int(first[44]), int(first[3]) - 1
                if work + 1 in f[h : h + 2, 21]:
                    continue
                base = 28 + 98 * work
                addr = base + 38 + ctx * 12
                prior = np.frombuffer(b[h - 1], dtype="<i2", count=6, offset=addr)
                settled = np.frombuffer(b[h], dtype="<i2", count=6, offset=addr)
                current = np.frombuffer(
                    b[h + 1], dtype="<i2", count=6, offset=addr
                ).astype(int)
                g = np.frombuffer(prog, dtype="i1")
                prior_tries = int(b[h, base + 32 + ctx])
                bonus = np.array(
                    [
                        max(0, min(48, int(g[106]))) * 8 * (1 - (prior_tries >> j & 1))
                        for j in range(6)
                    ]
                )
                assert bonus[act] == 0 and current[act] == (current + bonus).max()
                assert not first[5] and not f[h, 5] and first[13] + f[h, 13] > 0
                alt = max(int((current + bonus)[j]) for j in range(6) if j != act)
                r = dict(
                    cluster=c,
                    panel=PANEL[p],
                    index=h,
                    work=work,
                    ctx=ctx,
                    act=act,
                    delta_enter=-int(first[13]),
                    delta_back=-int(f[h, 13]),
                    prior=int(prior[act]),
                    next_max=int(f[h, 46]),
                    goal=int(f[h, 30]),
                    settled=int(settled[act]),
                    reread=int(current[act]),
                    next_best=alt,
                    alpha16=max(1, min(16, 11 + int(int(g[109]) / 5))),
                    gamma64=min(63, max(0, int(g[107]) + 44)),
                )
                decisions.append(r)
                if (
                    len(details) < 4
                    and r["settled"] < r["prior"]
                    and r["reread"] > r["next_best"]
                    and r["reread"] == r["settled"]
                ):
                    details.append(r)
    assert pos == len(full) and keys == {(c, p) for c in range(16) for p in range(8)}
    report = dict(
        streams=n,
        discrepancies=0,
        counts=dict(
            zip(
                [
                    "actions",
                    "uses_context",
                    "bootstrap_updates",
                    "nonzero_value",
                    "positive_value",
                    "protected_empty",
                    "terminal",
                    "rows_checked",
                    "deaths_on_attempt",
                ],
                map(int, totals),
            )
        ),
        scope="128 fixed streams, contact evidence only. Repeats require advance, rebound, advance, rebound within the same trip and same slot, row, direction at both entries.",
        repeats=len(decisions),
        above_alternatives=sum(x["reread"] > x["next_best"] for x in decisions),
        entered_value_fell=sum(x["settled"] < x["prior"] for x in decisions),
        fell_and_still_greedy=sum(
            x["settled"] < x["prior"] and x["reread"] > x["next_best"]
            for x in decisions
        ),
        examples=details,
    )
    if decisions:
        with (out / "repeat_witness.csv").open("w") as fp:
            w = csv.DictWriter(fp, fieldnames=list(decisions[0]))
            w.writeheader()
            w.writerows(decisions)
    (out / "td_witness.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    replay(root, Path(sys.argv[2]), root / "score")
