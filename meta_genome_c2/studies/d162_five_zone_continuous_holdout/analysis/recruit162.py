"""Read-only diagnostic on the already selected 128 factual contact streams.
No environment replay and no change to any activation, cue or score."""

import numpy as np, sys, hashlib, ctypes as ct, struct, zlib, csv, tempfile, subprocess
from pathlib import Path


def inspect(obs, tape, target):
    data = zlib.decompress(tape.read_bytes())
    assert data[:5] == b"CM2S\x01" and int.from_bytes(data[5:9], "little") == 128
    pop = np.frombuffer((obs / "c2.i8").read_bytes(), np.int8).reshape(16, 144)
    offset = 9
    results = []
    with tempfile.TemporaryDirectory() as td:
        lib = Path(td) / "reader.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                str(obs / "shadow.cc"),
                "-o",
                str(lib),
            ],
            check=True,
        )
        reader = ct.CDLL(str(lib)).shadow
        reader.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p]
        for _ in range(128):
            c, p, seat, n = struct.unpack_from("<BBHI", data, offset)
            expect = data[offset + 8 : offset + 40]
            offset += 40
            inputs = (
                np.frombuffer(data, "<i4", count=n * 14, offset=offset)
                .reshape(n, 14)
                .copy()
            )
            offset += n * 56
            f = np.empty((n, 86), np.int32)
            b = np.empty((n, 2000), np.uint8)
            assert not reader(
                pop[c].ctypes.data, inputs.ctypes.data, n, f.ctypes.data, b.ctypes.data
            )
            h = hashlib.sha256(f)
            h.update(b)
            assert h.digest() == expect
            mask = f[:, 3] > 0
            # No hidden room or law is input. Separate physical cue bands by dominant observed component.
            # Roster row zero carries main at seat zero. Long gaps checked in separate all-birth meters.
            far = (np.abs(inputs[:, 12]) > np.abs(inputs[:, 13])) & mask
            close = (np.abs(inputs[:, 13]) > np.abs(inputs[:, 12])) & mask
            assert not (
                (np.abs(inputs[:, 13]) == np.abs(inputs[:, 12])) & (inputs[:, 13] != 0)
            ).any()
            starts = far & ~np.r_[False, far[:-1]]
            idx = np.flatnonzero(far & (f[:, 33] == 1))
            assert not (idx == 0).any() and (b[idx - 1, 12] == 1).all()
            genome = pop[c].astype("i4")
            prior = b[idx - 1, 40:138]
            mu = prior[:, 10:18].view("i1").astype("i4")
            gap = np.abs(f[idx, 52:60] - mu).sum(1)
            stress = prior[:, 63].astype("i4")
            signal = np.abs(f[idx, 81])
            assert np.array_equal(
                f[idx, 81],
                np.trunc((f[idx, 52:60] @ genome[16:24]) / 32).clip(-127, 127),
            )
            threshold = (
                genome[92]
                + gap * (48 + genome[93]) // 256
                + stress * (48 + genome[94]) // 256
                + np.trunc(signal * genome[95] / 64).astype("i4")
                - (genome[96] + 48) // 32
                - 16
            )
            potential = threshold.clip(0, 64)
            # Death while attempting construction can prevent the daughter from appearing.
            hit = (f[idx, 2] % 64) < potential
            assert np.array_equal(hit, (f[idx, 20] > 0) | (f[idx, 12] == 2))
            z = f[mask, 52:60]
            u = f[mask, 60:62]
            x = f[mask, 19]
            unique = lambda v: len(np.unique(v, axis=0))
            live = f[:, 0] > 0
            cell = b[:, 40:].reshape(n, 20, 98)
            al = (b[:, 4:8].copy().view("<u4").reshape(n, 1) >> np.arange(20)) & 1
            assert (al.sum(1) == b[:, 12]).all()
            quiet = (cell[:, :, 59] == 0) & (al > 0)
            quiet[:, 0] = False
            stable = quiet & (cell[:, :, 58].astype("i4") ** 2 >= 145)
            tagged = b[:, 36:40].copy().view("<u4").ravel() != 0
            gain = (cell[:, :, 84:86].view("i1") != 0).any(2) & (al > 0)
            right = (f[:, 4] == 5) & (f[:, 45] == 1)
            ident = (f[:, 4] == 3) & (f[:, 45] == 1)
            empty = (f[:, 4] == 7) & (f[:, 45] == 1)
            # Count local events only. A BUMP at the time limit is not necessarily a terminal wall.
            free = (inputs[:, 12] == 0) & (inputs[:, 13] == 0)
            zero = free & (f[:, 44] == 0)
            gain_any = (f[:, 71] & 2) > 0
            raw_gain = cell[:, :, 84:86].view("i1")
            first = (b[:, 12] == 1) & mask
            nearflag = close & (f[:, 27] > 0)
            results.append(
                dict(
                    cluster=c,
                    panel=p,
                    steps=int(mask.sum()),
                    unique_inputs=unique(z),
                    unique_forces=unique(u),
                    rightward=int((u[:, 1] > 0).sum()),
                    leftward=int((u[:, 1] < 0).sum()),
                    root_actions=int((x == 1).sum()),
                    controller_cells=unique(x),
                    covered_laps=int(starts.sum()),
                    far_samples=int(far.sum()),
                    solitary_b_samples=len(idx),
                    impossible=int((potential == 0).sum()),
                    draws_possible=int(potential.sum()),
                    draws_total=len(idx) * 64,
                    accepted=int(hit.sum()),
                    zero_signal=int((signal == 0).sum()),
                    solo_motor=int((al.sum(1) - quiet.sum(1) == 1)[mask].sum()),
                    only_zygote=int(first.sum()),
                    silent_exposure=int(quiet[live].sum()),
                    long_exposure=int(stable[live].sum()),
                    signals_on_b=int(np.count_nonzero(f[far, 81])),
                    b_quiet_writes=int(f[far, 28].sum()),
                    near_actions=int(close.sum()),
                    near_quiet=int(nearflag.sum()),
                    near_ctx=int(np.count_nonzero(f[close, 44])),
                    near_resid=int(np.count_nonzero(f[close, 48])),
                    gain_peak=int(np.abs(raw_gain.astype("i4")).max()),
                    gain_ever=int(gain.any()),
                    gain_nonzero=int((gain.any(1) & mask).sum()),
                    credit_nonzero=int((tagged & mask).sum()),
                    reward_end=int(right.sum()),
                    empty_end=int(empty.sum()),
                    reward_ctx0=int((right & zero).sum()),
                    reward_ctx0_gain=int((right & zero & gain_any).sum()),
                    any_bump_end=int(ident.sum()),
                    blind_bump_gain=int(
                        (ident & zero & gain_any & (f[:, 12] == 0)).sum()
                    ),
                    unique_root_inputs=unique(z[x == 1]),
                    unique_root_forces=unique(u[x == 1]),
                    actuator_max=int((np.abs(u[:, 0]) == 127).sum()),
                )
            )
            del b, f
    assert offset == len(data)
    with target.open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    for field in (0, 3):
        rows = [r for r in results if field <= r["panel"] < field + 3]
        print(
            field,
            {
                k: sum(row[k] for row in rows)
                for k in rows[0]
                if k not in ("cluster", "panel")
            },
        )


if __name__ == "__main__":
    inspect(*(Path(z) for z in sys.argv[1:]))
