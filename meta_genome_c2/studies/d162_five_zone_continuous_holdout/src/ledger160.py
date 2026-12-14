"""Read-only retrospective. Replay just the actual four-seat contests of gen 0 and 255 main champions.
No extra world, mechanism feedback or contender. The formal holdout is not available to this script.
"""

import csv, tempfile
from evolve160 import *


def row_summary(c, t, pop, dest, idx, run, expected):
    jobs, ids = field(c, t, 0)
    which, seat = np.nonzero(ids == idx)
    assert len(which) == W
    j = jobs[which]
    players = ids[which]
    assert len(np.unique(j[:, 0])) == 64 and np.all(players[np.arange(W), seat] == idx)
    # Trace in RAM. Keep the 64 focal birth ledgers, not the state tape.
    stats, streams, states = run(pop, j, players, L, True)
    focal = stats[np.arange(W), seat]
    assert focal[:, 0].sum(dtype=np.int64) == expected
    vals = []
    for g, sel in enumerate(seat):
        f = np.ascontiguousarray(streams[:, g, sel])
        p = np.ascontiguousarray(states[:, g, sel])
        m = focal[g]
        energy = p[:, 0:4].copy().view("<i4").ravel()
        prior = START + np.cumsum(f[:, 5] - f[:, 13], dtype=np.int64)
        assert np.array_equal(prior, energy)
        assert np.array_equal(f[:, 13], f[:, 14] + f[:, 15] + f[:, 17] + f[:, 18])
        assert not np.any((f[:, 4] == 7) & (f[:, 5] != 0))
        press = (f[:, 4] == 3) * ((f[:, 60] ** 2 + f[:, 61] ** 2) // 4)
        assert np.all(
            f[:, 18] == (np.abs(f[:, 60]) + np.abs(f[:, 61]) + 1) // 2 + press
        )
        paid = np.sum(f[:, 5].clip(min=0))
        harm = np.sum((-f[:, 5]).clip(min=0))
        assert max(int(energy[-1]) - START, 0) == int(m[0])
        assert m[3] == paid and m[4] == harm and int(m[5]) == f[:, 13].sum()
        n = p[:, 12]
        motors = (p[:, 40 + 59 :: 98] != 0).sum(1)
        alive = f[:, 0] > 0
        active = f[:, 3] > 0
        assert np.all(motors <= n)
        assert np.all(
            p[:, 13]
            == (p[:, 40 + 68 :: 98] != 0).sum(1)
            + (p[:, 40 + 71 :: 98] != 0).sum(1)
            + (p[:, 40 + 74 :: 98] != 0).sum(1)
            + (p[:, 40 + 77 :: 98] != 0).sum(1)
        )
        assert (f[:, 60:62] >= -127).all() and (f[:, 60:62] <= 127).all()
        meals = f[:, 4] == 5
        early = (f[:, 6] == 1) & meals
        end = (f[:, 6] == 2) & meals
        assert int(f[early | end, 5].sum()) == int(paid)
        terminal = (end | (f[:, 85] != 0)) & (f[:, 12] == 0) & (j[g, 1] >= 2)
        blank = terminal & (f[:, 44] == 0) & (f[:, 58] == 0) & (f[:, 59] == 0)
        vals.append(
            dict(
                cluster=c,
                generation=t,
                world=int(j[g, 0]),
                family=int(j[g, 1]),
                row=int(idx),
                seat=int(sel),
                input_hash=sha(pop[players[g]], j[g], sel.tobytes()),
                output_hash=sha(f, p),
                R=int(m[0]),
                dead=int(m[6]),
                lived=int(m[1]),
                actions=int(m[2]),
                early=int(f[early, 5].sum()),
                last=int(f[end, 5].sum()),
                paid=int(paid),
                harm=int(harm),
                tax=int(m[5]),
                base=int(f[:, 14].sum()),
                split=int(f[:, 15].sum()),
                wire=int(f[:, 17].sum()),
                effort=int(f[:, 18].sum()),
                empty_early=int(((f[:, 4] == 7) & (f[:, 6] == 1)).sum()),
                empty_end=int(((f[:, 4] == 7) & (f[:, 6] == 2)).sum()),
                cells=int(n[alive].sum()),
                motor=int(motors[alive].sum()),
                silent=int((n - motors)[alive].sum()),
                edges=int(p[alive, 13].sum()),
                born=int(m[7]),
                linked=int(m[8]),
                write=int(m[12]),
                syn=int(m[9]),
                quiet=int(m[11]),
                multi=int(m[10]),
                ctx=int(m[13]),
                residual=int((f[:, 48] > 0).sum()),
                fractures=int((f[:, 4] == 6).sum()),
                soft=int(f[:, 67].sum()),
                broken=int(f[:, 85].sum()),
                shear=int(f[:, 1].sum()),
                gated=int(f[:, 84].sum()),
                press=int(press.sum()),
                target_contact=int(terminal.sum()),
                delayed=int(blank.sum()),
                trace=int(((f[blank, 71] & 16) != 0).sum()),
                policy_commit=int(((f[blank, 71] & 2) != 0).sum()),
                critic_commit=int(((f[blank, 71] & 4) != 0).sum()),
                transfer=int(((f[blank, 71] & 8) != 0).sum()),
                cross=int(f[:, 69].sum()),
                right=int(f[:, 70].sum()),
                signed_thrust=int(f[:, 60].sum()),
                lateral_abs=int(np.abs(f[:, 61]).sum()),
            )
        )
    return vals


def replay(stage, dest, subset):
    with tempfile.TemporaryDirectory() as temp:
        run = Runner(build(Path(temp), "cpu"))
        for c in subset:
            path = (
                stage
                / ("local" if 8 * c % 32 < 21 else "cloud/out")
                / f"line_{8 * c:03}.npz"
            )
            with np.load(path) as rows:
                pop = founders(c)
                table = rows["pay"]
                champ = rows["best"]
            result = []
            for t in range(T):
                winner = np.argmax(table[t])
                equal(pop[winner], champ[t])
                if t == 0 or t == T - 1:
                    result.extend(
                        row_summary(c, t, pop, dest, winner, run, int(table[t, winner]))
                    )
                if t < T - 1:
                    pop = season(pop, c, t, 0, table[t].astype("i8"))[0]
            file = dest / f"ledger_{c:02}.csv"
            with file.open("x", newline="") as out:
                wr = csv.DictWriter(out, fieldnames=list(result[0]))
                wr.writeheader()
                wr.writerows(result)
            print(c, sha(file), flush=True)


def summary(dest):
    table = []
    for c in range(16):
        with (dest / f"ledger_{c:02}.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2 * W
        for ix, t in enumerate([0, T - 1]):
            group = rows[ix * W : (ix + 1) * W]
            assert len(set(int(r["row"]) for r in group)) == 1
            j, s = field(c, t, 0)
            ind, seat = np.where(s == int(group[0]["row"]))
            for r, job, slot in zip(group, j[ind], seat, strict=True):
                assert [
                    int(r[x])
                    for x in ["cluster", "generation", "world", "family", "seat"]
                ] == [c, t, int(job[0]), int(job[1]), int(slot)]
                q = {k: int(v) for k, v in r.items() if not k.endswith("hash")}
                assert q["early"] + q["last"] == q["paid"]
                assert q["tax"] == sum(
                    q[i] for i in ("base", "split", "wire", "effort")
                )
                assert q["R"] == max(0, q["paid"] - q["harm"] - q["tax"])
                assert (
                    q["motor"] + q["silent"] == q["cells"]
                    and 0 <= q["cells"] <= CAPACITY * q["lived"]
                )
                table.append(q)
    out = {}
    for t in [0, T - 1]:
        sel = [z for z in table if z["generation"] == t]
        for tag, part in [
            ("all", sel),
            ("compound", [v for v in sel if v["family"] >= 2]),
            ("short", [v for v in sel if v["family"] < 2]),
        ]:
            total = {k: sum(v[k] for v in part) for k in list(sel[0])[6:]}
            total["births"] = len(part)
            out[f"g{t}_{tag}"] = total
    return out


START = 620 * 240
CAPACITY = 20
if __name__ == "__main__":
    path = Path(sys.argv[1])
    dst = Path(sys.argv[2])
    dst.mkdir(exist_ok=True)
    if len(sys.argv) > 3:
        replay(path, dst, [int(x) for x in sys.argv[3:]])
    else:
        put(dst / "totals.json", summary(dst))
