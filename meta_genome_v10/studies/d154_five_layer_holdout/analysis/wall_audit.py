"""Post hoc, descriptive only. No terrain, transition calls or alternate policy deployment."""

import ctypes as ct
from pathlib import Path
import sys, struct, zlib, subprocess, tempfile, hashlib
from collections import Counter
import numpy as np
from design154 import INDEX, plan, deployment, PANEL
from lab10 import put
from score154 import write_csv
import carry10
import detail10

HERE = Path(__file__).resolve().parent


def roundq(a, n):
    return np.sign(a) * ((np.abs(a) + n // 2) // n)


def summarize(c, p, after, f, b, genes, row):
    n = len(f)
    w = f[:, 19] - 1
    a = f[:, 3] - 1
    used = b[:, 18, None]
    coin = (f[:, 2, None].astype("uint32") >> (np.arange(6) * 5)) & 31
    alpha = max(1, min(16, 11 + int(int(genes[109]) / 5)))
    gamma = max(0, min(63, 44 + int(genes[107])))
    cur = max(0, min(48, int(genes[106])))
    novelty = (((used >> np.arange(6)) & 1) == 0) * 8 * cur
    q = b[:, :6]
    base = b[:, 6:12]
    settled = b[:, 12:18]

    def score(values):
        return 32 * (values + novelty) + coin

    act = a >= 0
    bids = score(q)
    assert np.array_equal(bids.argmax(1)[act], a[act])
    change = (score(base).argmax(1) != a) & act
    post = act & (np.arange(n) >= after)
    next_ok = post & (np.arange(n) % 56 != 55) & np.roll(act, -1)
    bump = post & (f[:, 4] == 3)
    nxt = np.nonzero(next_ok & bump)[0]
    joint = (
        (w[nxt + 1] == w[nxt])
        & (f[nxt, 44] == f[nxt + 1, 44])
        & (f[nxt + 1, 21] != w[nxt] + 1)
    )
    assert np.array_equal(f[nxt, 1], f[nxt + 1, 1])
    same = a[nxt] == a[nxt + 1]
    ts = nxt[same]
    same_address = nxt[joint & same]
    wall = np.nonzero(bump)[0]
    target = roundq(-f[:, 13], 8)
    assert np.array_equal(f[wall, 30], target[wall])
    assert np.all(f[wall, 47] & 2)
    chosen = q[np.arange(n), a]
    hits = np.nonzero(post & (f[:, 4] == 6))[0]
    concern = hits[f[hits, 55] > 0]
    assert np.all((f[concern, 47] & 2) != 0)
    cost = -f[concern, 5] + f[concern, 13]
    goals = np.clip(roundq(-cost, 8), -32767, 32767)
    assert np.array_equal(f[concern, 30], goals)
    actual = settled[concern, a[concern]]
    update = actual - chosen[concern]
    # Restricted to a physical next action within the same trip.
    same_skin = next_ok[concern] & (f[concern, 1] == np.roll(f[:, 1], -1)[concern])
    following = np.roll(a, -1)[concern]
    visited = ((b[hits, 18] >> a[hits]) & 1).astype(bool)
    assert np.array_equal(settled[same_address], q[same_address + 1])
    proper = q + novelty
    runner = proper.copy()
    runner[np.arange(n), a] = -2000000
    gap = chosen + novelty[np.arange(n), a] - runner.max(1)
    stable = (chosen[same_address] == target[same_address]) & (
        chosen[same_address + 1] == target[same_address]
    )

    def total(x):
        return int(np.count_nonzero(x))

    assert total(post) == total(post & (b[:, 22] > 0))
    ce = Counter(
        actions=total(post),
        pre_exact_winner=total(post & (b[:, 22] == 1)),
        pre_exact_lost=total(post & (b[:, 22] == 2)),
        pre_exact_silent_only=total(post & (b[:, 22] == 3)),
        pre_no_exact=total(post & (b[:, 22] == 4)),
        recruitment_gain=total(post & (b[:, 23] > 0)),
        pre_quiet_only_bump=total(b[wall, 22] == 3),
        pre_quiet_only_harm=total(b[hits, 22] == 3),
        recruitment_gain_bump=total(b[wall, 23] > 0),
        recruitment_gain_harm=total(b[hits, 23] > 0),
        recruitment_gain_same_repeat=total(b[same_address, 23] > 0),
        bump=len(wall),
        eligible=len(nxt),
        repeated=len(ts),
        same_address=len(same_address),
        different_address=len(ts) - len(same_address),
        repeated_same_at_target=total(stable),
        same_stable_strict_lead=total(stable & (gap[same_address + 1] > 0)),
        same_strict_lead=total(gap[same_address + 1] > 0),
        same_nonpositive=total(chosen[same_address + 1] <= 0),
        same_uncertain=total((b[same_address + 1, 18] >> a[same_address + 1] & 1) == 0),
        damage=len(hits),
        damage_tried=total(visited),
        damage_tried_positive=total(visited & (chosen[hits] > 0)),
        damage_with_credit=len(concern),
        damage_positive_goal=total(goals > 0),
        damage_negative_goal=total(goals < 0),
        positive_goal_same_texture=total((goals > 0) & same_skin),
        damage_same_texture=total(same_skin),
        damage_positive_after=total(actual > 0),
        damage_positive_up=total((update > 0) & (chosen[concern] > 0)),
        damage_truncated=total(actual != goals),
        damage_up=total(update > 0),
        repeats_immediately_after_damage=total(same_skin & (a[concern] == following)),
        residual_choice=total(change & post),
        damage_changed=total(change[hits]),
        same_address_retry_without_advantage=total((gap[same_address + 1] <= 0)),
    )
    for name, col in [
        ("actions", "POST_ACT"),
        ("bump", "POST_BUMP"),
        ("eligible", "POST_WALL_NEXT"),
        ("repeated", "POST_WALL_RETRY"),
        ("damage", "POST_HARM"),
        ("damage_positive_up", "POST_HARM_POS_UP"),
        ("damage_positive_after", "POST_HARM_POS"),
        ("damage_with_credit", "POST_HARM_CREDIT"),
        ("damage_up", "POST_HARM_UP"),
        ("damage_positive_goal", "POST_HARM_GOAL_POS"),
        ("pre_exact_silent_only", "POST_UNCOVER"),
        ("damage_tried", "POST_HARM_TRIED"),
        ("damage_tried_positive", "POST_HARM_GREEDY"),
        ("damage_changed", "POST_HARM_RESID"),
        ("residual_choice", "POST_BASE_DIFF"),
    ]:
        assert ce[name] == row[INDEX[col]], (c, p, name, ce[name], row[INDEX[col]])
    runs = []
    flat = same_address[stable & (gap[same_address + 1] > 0)]
    if len(flat):
        for seq in np.split(flat, np.where(np.diff(flat) > 1)[0] + 1):
            if len(seq) < 3:
                continue
            t = seq[0] + 1
            runs.append(
                dict(
                    start=int(seq[0]) + 1,
                    repeated=len(seq),
                    end=int(seq[-1]) + 2,
                    work=int(w[t]),
                    ctx=int(f[t, 44]),
                    action=int(a[t]),
                    skin=int(f[t, 1]) - 1,
                    tried=int(b[t, 18]),
                    cost=int(f[t, 13]),
                    target=int(target[t]),
                    q=q[t].tolist(),
                    base=base[t].tolist(),
                    novelty=novelty[t].tolist(),
                    bids=bids[t].tolist(),
                    lead=int(gap[t]),
                    min_lead=int(gap[seq + 1].min()),
                )
            )
    ce["wall_runs3"] = len(runs)
    ce["wall_steps3"] = sum(r["repeated"] for r in runs)
    winners = sorted(runs, key=lambda z: (-z["repeated"], z["start"]))[:1]
    toxic = []
    for group in [
        (update > 0),
        (chosen[concern] > 0) & (actual < 0),
    ]:
        if group.any():
            k = np.nonzero(group)[0][0]
            t = concern[k]
            assert f[t, 5] < 0
            toxic.append(
                dict(
                    tick=int(t) + 1,
                    action=int(a[t]),
                    work=int(w[t]),
                    ctx=int(f[t, 44]),
                    skin=int(f[t, 1]) - 1,
                    q_before=int(chosen[t]),
                    cost=int(f[t, 13]),
                    harm=int(f[t, 5]),
                    next_max_used=0,
                    genome_discount64=gamma,
                    ordinary_rate16=alpha,
                    applied_rate16=16,
                    goal=int(goals[k]),
                    q_after=int(actual[k]),
                    next_action=int(following[k]) if next_ok[t] else None,
                )
            )
    return ce, winners, toxic


def audit(root, obs, out):
    tape = zlib.decompress((root / "local/terminal.z").read_bytes())
    assert tape.startswith(b"M10S\1") and struct.unpack_from("<I", tape, 5)[0] == 128
    genes = (obs / "v10.i8").read_bytes()
    assert genes == (root / "inputs/v10.i8").read_bytes()
    _, modes = deployment(root / "inputs")
    rows = []
    quiet_routes = []
    doors = []
    cases = []
    locations, retention = [], []
    seen = set()
    pos = 9
    with tempfile.TemporaryDirectory() as folder:
        so = Path(folder) / "values.so"
        subprocess.run(
            [
                "g++",
                "-O2",
                "-std=c++17",
                "-shared",
                "-fPIC",
                "-I",
                str(obs),
                str(obs / "shadow.cc"),
                str(HERE / "trace_values.cc"),
                "-o",
                str(so),
            ],
            check=True,
        )
        v = ct.CDLL(str(so))
        v.shadow.argtypes = [
            ct.c_char_p,
            ct.c_char_p,
            ct.c_int,
            ct.c_void_p,
            ct.c_void_p,
        ]
        v.values.argtypes = [
            ct.c_char_p,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_int,
            ct.c_void_p,
        ]
        for index in range(128):
            c, p, num, n = struct.unpack_from("<BBHI", tape, pos)
            expected = tape[pos + 8 : pos + 40]
            pos += 40
            data = tape[pos : pos + 20 * n]
            pos += 20 * n
            if p >= 6:
                continue
            assert num == 0
            seen.add((c, p))
            dna = genes[c * 120 : c * 120 + 120]
            f = np.zeros((n, 56), "<i4")
            pools = np.zeros((n, 1920), "u1")
            b = np.zeros((n, 24), "<i4")
            assert v.shadow(dna, data, n, f.ctypes.data, pools.ctypes.data) == 0
            h = hashlib.sha256(f)
            h.update(pools)
            assert h.digest() == expected
            assert (
                v.values(dna, f.ctypes.data, pools.ctypes.data, n, b.ctypes.data) == 0
            )
            after = int(plan(c, p, modes)[0][0, 0, 3])
            with np.load(
                root / ("local" if c < 10 else "cloud/out") / f"c{c:02}.npz"
            ) as raw:
                row = raw[f"p{p}"][0, 0, 0]
            metrics, examples, risks = summarize(
                c, p, after, f, b, np.frombuffer(dna, "i1"), row
            )
            labels = dict(field="solo" if p < 3 else "pvp", cluster=c, panel=PANEL[p])
            site, trace = carry10.observe(
                labels, int(plan(c, p, modes)[0][0, 0, 0]), after, f, pools
            )
            gates = detail10.quiet_sample(
                f,
                pools,
                np.frombuffer(dna, "i1"),
                int(plan(c, p, modes)[0][0, 0, 0]),
                after,
                row,
            )
            doors.extend(
                detail10.paired_doors(
                    f, int(plan(c, p, modes)[0][0, 0, 0]), p, row, labels
                )
            )
            quiet_routes.append(dict(**labels, **gates))
            for key, tag in [
                ("bumps", "bump"),
                ("eligible", "eligible"),
                ("retry", "repeated"),
                ("damage", "damage"),
            ]:
                assert sum(u[key] for u in site) == metrics[tag]
            locations.extend(site)
            retention.extend(trace)
            rows.append(dict(**labels, **metrics))
            cases.append(dict(**labels, plateau=examples, bounded_harm=risks))
    assert pos == len(tape) and len(seen) == 96
    write_csv(out / "doors.csv", doors)
    carry10.save(out, locations, retention)
    write_csv(out / "quiet_sample.csv", quiet_routes)
    write_csv(out / "wall_sample.csv", rows)
    put(out / "wall_cases.json", cases)
    totals = {}
    for field in ("solo", "pvp"):
        selected = [r for r in rows if r["field"] == field]
        totals[field] = {k: sum(r[k] for r in selected) for k in list(rows[0])[3:]}
    put(out / "wall_totals.json", totals)
    print(
        "verified",
        len(seen),
        "unmodified post-switch streams against events, raw states and counters",
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[1]) / "diagnostics")
