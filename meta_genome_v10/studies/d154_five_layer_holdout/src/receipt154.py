"""Inspect the pre-selected streams without a simulator. Rebuild every baseline, residual and visit bit."""

from pathlib import Path
import ctypes as ct
import json, subprocess, sys, struct, zlib, hashlib, csv, tempfile
import numpy as np
from design154 import INDEX, PANEL, plan, deployment, FIELDS, POOL

HERE = Path(__file__).resolve().parent
ITEMS = "live actions uses_context bootstrap_updates nonzero_value protected_empty immediate no_echo confirmed_returns checked_cell_snapshots shared_visit_repeats actions_changed_by_residual".split()
HEADER = "valid work ctx act prior interim debit target reread shared next_max new_work new_ctx chosen same_slot_row repeated new_value visited approach_bid best_other_bid chosen_value chosen_shared skin contact".split()


def replay(root, obs, out, dev=False):
    source = obs / "dev.z" if dev else root / "local/terminal.z"
    data = zlib.decompress(source.read_bytes())
    assert data[:5] == b"M10S\1"
    n = struct.unpack_from("<I", data, 5)[0]
    assert n == (64 if dev else 128)
    dna = (obs / "v10.i8").read_bytes()
    if not dev:
        assert dna == (root / "inputs/v10.i8").read_bytes()
        _, modes = deployment(root / "inputs")
    keys = set()
    totals = np.zeros(len(ITEMS), dtype=np.int64)
    records = []
    pos = 9
    assert len(HEADER) == 24
    with tempfile.TemporaryDirectory() as folder:
        lib = Path(folder) / "read.so"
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
                str(lib),
            ],
            check=True,
        )
        dll = ct.CDLL(str(lib))
        fn = dll.shadow
        fn.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_int, ct.c_void_p, ct.c_void_p]
        fn.restype = ct.c_int
        check = dll.check
        check.argtypes = [
            ct.c_char_p,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_int,
            ct.c_void_p,
            ct.c_void_p,
        ]
        check.restype = ct.c_int
        for seq in range(n):
            c, p, number, dur = struct.unpack_from("<BBHI", data, pos)
            assert 0 < dur < 65535 and c < 16
            keys.add((c, p, number))
            expected = data[pos + 8 : pos + 40]
            pos += 40
            raw = data[pos : pos + 20 * dur]
            pos += 20 * dur
            f = np.zeros((dur, FIELDS), dtype="<i4")
            b = np.zeros((dur, POOL), dtype="u1")
            prog = dna[120 * c : 120 * c + 120]
            assert fn(prog, raw, dur, f.ctypes.data, b.ctypes.data) == 0
            h = hashlib.sha256(f)
            h.update(b)
            assert h.digest() == expected
            tallies = np.zeros_like(totals)
            steps = np.zeros((dur, len(HEADER)), dtype="<i4")
            err = check(
                prog,
                f.ctypes.data,
                b.ctypes.data,
                dur,
                tallies.ctypes.data,
                steps.ctypes.data,
            )
            assert err == 0, (c, p, err, tallies)
            assert np.array_equal(steps[:, 0], f[:, 48])
            totals += tallies
            if dev:
                continue
            panel, arm = (p, 0) if p < 7 else (6, 1)
            after = int(plan(c, panel, modes)[0][0, arm, 1] >> 8)
            with np.load(
                root / ("local" if c < 10 else "cloud/out") / f"c{c:02}.npz"
            ) as z:
                row = z[f"p{panel}"][0, arm, 0]
                for label, col in [("ACT", 3), ("QWRITE", 28)]:
                    assert row[INDEX[label]] == (
                        np.count_nonzero(f[:, col]) if col == 3 else f[:, col].sum()
                    )
                assert row[INDEX["POST_ACT"]] == np.count_nonzero(f[after:, 3])
                assert row[INDEX["RETURNED"]] == (f[after:, 4] == 2).sum()
                assert row[INDEX["POST_BUMP"]] == (f[after:, 4] == 3).sum()
                for field, col in [
                    ("POST_LOOP", 48),
                    ("POST_RESID", 49),
                    ("POST_BROAD", 50),
                    ("POST_PROTECTED", 51),
                ]:
                    assert row[INDEX[field]] == f[after:, col][f[after:, 3] != 0].sum()
                mask = (np.arange(dur) >= after) & (steps[:, 0] > 0) & (f[:, 3] > 0)
                assert int(steps[mask, 15].sum()) == row[INDEX["LOOP_AGAIN"]]
                assert int(steps[mask, 14].sum()) == row[INDEX["LOOP_REUSE"]]
                for t in np.flatnonzero(mask):
                    item = dict(zip(HEADER, map(int, steps[t]), strict=True))
                    assert item["debit"] < 0 and item["act"] > 0
                    if item["same_slot_row"]:
                        assert item["visited"] & (1 << item["act"])
                        assert item["new_value"] == item["reread"]
                    item.pop("valid")
                    records.append(
                        dict(
                            cluster=c,
                            panel=PANEL[p]
                            if p < 6
                            else ("relax" if p == 6 else "complex"),
                            tick=int(t) + 1,
                            **item,
                        )
                    )
    assert pos == len(data) and len(keys) == n
    if not dev:
        assert keys == {(c, p, 0) for c in range(16) for p in range(8)}
    report = dict(
        streams=n,
        discrepancies=0,
        counts=dict(zip(ITEMS, map(int, totals), strict=True)),
    )
    if not dev:
        combat = [r for r in records if r["panel"].startswith(("solo_", "pvp_"))]
        report.update(
            scope="All 128 streams for snapshot checks. Returns below use the 96 battle streams post-switch only. IDs zero-based, ticks one-based.",
            combat_closures=len(combat),
            repeats=sum(r["repeated"] for r in combat),
            same_address=sum(r["same_slot_row"] for r in combat),
            same_address_repeat=sum(r["same_slot_row"] * r["repeated"] for r in combat),
        )
        with (out / "loop_witness.csv").open("w", newline="") as fp:
            writer = csv.DictWriter(
                fp, fieldnames=["cluster", "panel", "tick", *HEADER[1:]]
            )
            writer.writeheader()
            writer.writerows(records)
        (out / "td_witness.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    replay(
        root,
        Path(sys.argv[2]),
        root / "score",
        len(sys.argv) > 3 and sys.argv[3] == "dev",
    )
