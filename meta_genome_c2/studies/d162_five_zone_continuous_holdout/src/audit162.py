"""Offline conformance of every compact life ledger and every memory pair.
No re-selection, no new measurements. The rank oracle does not use GPU pairing counts.
"""

from design162 import *
import csv
from collections import Counter


def read(p):
    return json.loads(p.read_text())


POPS = np.fromiter((i.bit_count() for i in range(1 << 20)), dtype=np.uint8)


def trajectory_check(x, p, keys):
    def m(label):
        return x[..., INDEX[label]]

    def ordered(*seq):
        for a, b in zip(seq, seq[1:]):
            assert np.all(m(a) >= m(b)), (a, b)

    assert x.dtype == np.int32
    assert (np.delete(x, INDEX["CASH"], axis=-1) >= 0).all()
    assert np.array_equal(m("R"), np.maximum(0, m("CASH") - 620 * 240))
    assert np.array_equal(m("DEAD"), m("CASH") <= 0)
    assert np.array_equal(
        m("CASH"), 620 * 240 + m("EARLY") + m("LAST") - m("PAIN") - m("BILL")
    )
    assert np.array_equal(
        m("BILL"), m("RENT") + m("MOTION") + m("WIRING") + m("CONSTRUCTION")
    )
    assert np.array_equal(m("RENT"), 36 * m("TIME") + 3 * m("CELLS") + m("EDGES"))
    assert np.array_equal(m("MOTORS") + m("SILENT"), m("CELLS"))
    assert np.all((m("CELLS") <= m("TIME") * 20) & (m("MOTORS") >= m("TIME")))
    assert np.all((m("EDGES") <= m("CELLS") * 4) & (m("TIME") <= LAPS[p] * 88))
    assert (m("OPEN") == ((m("TIME") + 87) // 88)).all()
    assert np.all(m("CREDIT_DROP") <= m("BRUISE_ALIVE"))
    assert (m("EARLY").sum(2) <= 16 * 240 * LAPS[p]).all()
    assert (m("LAST").sum(2) <= 300 * 240 * LAPS[p]).all()
    assert np.all(m("GAP_SUM") >= 33 * m("QUAL"))
    assert np.all(m("GAP_MAX") < 88)
    ordered("TIME", "ACT", "BRUISE", "BRUISE_ALIVE")
    ordered("OPEN", "CROSS", "POST_CROSS", "QUAL", "HIT", "GOOD")
    ordered("QUAL", "PAIRS", "GOOD")
    ordered(
        "QUAL",
        "HAS_SIL",
        "HAS_LONG",
        "LONG_B",
        "LIVE_B",
        "READ_B",
        "PROJECT_B",
        "RESID_B",
    )
    ordered("HAS_SIL", "WRITE_B", "LONG_B")
    ordered("POST_OPEN", "AT_B", "QUAL", "GAP_WINDOW")
    ordered("LINK_READ", "MULTI", "POST_MULTI")
    ordered("LINK_READ", "READ_SIL", "POST_QUIET")
    ordered("SILENT", "LONG")
    ordered("RIGHT", "HIT")
    ordered("ACT", "RESID", "POST_RESID")
    ordered("ACT", "POST_ACT", "POST_BOUNDED")
    assert np.all(m("SILENT_END") + m("MOTOR_END") == m("END_N"))
    assert np.all(m("POST_HIGH") == m("DAMAGE_EVENT_POST"))
    assert np.all(m("POST_DISK") == m("POST_RICH_LAP") + m("POST_EMPTY_DISK"))
    assert np.all(m("LAST_SILENT") + m("LAST_MOTOR") == 1 + m("CHILD") - m("DELETED"))
    ordered("POST_OPEN", "POST_RIDGE_LAP", "POST_SHEAR")
    ordered("POST_OPEN", "POST_AXIAL_LAP")
    ordered("POST_OPEN", "POST_DISK", "POST_RICH_LAP", "POST_FEED_BOTH")
    ordered(
        "POST_STRUCT_ACT",
        "POST_ACT",
        "POST_SEEN_C",
        "POST_ANY_LONG",
        "POST_ANY_LIVE",
        "POST_ANY_READ",
        "READ_B",
    )
    ordered("POST_ACT", "POST_STOPWALL", "POST_DIED_STOP")
    for prefix in ("DISK_", "WALL_"):
        ordered(
            *[
                prefix + u
                for u in ("CONTACT", "INSTANT_FREE", "PHIZ", "TAG", "TRACE", "ACTOR")
            ]
        )
        ordered(*[prefix + u for u in ("TAG", "EITHER", "CRITIC")])
        ordered(*[prefix + u for u in ("INSTANT_FREE", "CLEAR7", "ALLZERO")])
        assert np.all(
            m(prefix + "CONTACT") >= m(prefix + "TD_POS") + m(prefix + "TD_NEG")
        )
    assert (m("WALL_TD_POS") == 0).all()
    # Independently extract world signs, take ordered occurrences and match by ordinal.
    matched = np.zeros_like(m("R"))
    correct = matched.copy()
    eligible = matched.copy()
    success = matched.copy()
    words = x[..., INDEX["ELIG0"] :].reshape(*x.shape[:-1], 7, 4)
    for j in range(7):
        e, b, c, w = [words[..., j, h] for h in range(4)]
        assert e.max() < 1 << 20 and (((w | b | c) & ~e) == 0).all()
        if j * 20 >= LAPS[p] or j == 0:
            assert not e.any()
            continue
        eligible += POPS[e]
        success += POPS[w]
        codes = np.array(
            [[noise(wd, j * 20 + i, 93) & 3 for i in range(20)] for wd in keys]
        )
        for sign, actual in [(1, b), (2, c)]:
            masks = ((codes & sign) > 0).astype(np.int32) @ (
                1 << np.arange(20, dtype=np.int32)
            )
            assert np.array_equal(masks[:, None, None] & e, actual)
        for near in [0, 1]:
            same = (c if near else ~c) & e
            left = same & ~b
            right = same & b
            n = np.minimum(POPS[left], POPS[right])
            matched += 2 * n
            # Drop highest bit repeatedly until exactly n early occurrences remain.
            for pool in (left, right):
                mask = pool.copy()
                while True:
                    bad = POPS[mask] > n
                    if not bad.any():
                        break
                    subset = mask[bad]
                    mask[bad] = subset ^ (
                        1 << np.floor(np.log2(subset.astype("f8"))).astype("i4")
                    )
                correct += POPS[mask & w]
    for column, derived in [
        ("QUAL", eligible),
        ("HIT", success),
        ("PAIRS", matched),
        ("GOOD", correct),
    ]:
        assert np.array_equal(derived, m(column)), column
    if p == 6:
        assert not m("POST_CUTCELL")[:, 3].any()
        assert not m("POST_CUTLINK")[:, 3].any()
        assert not m("POST_CUTCELL")[:, 5].any()
    else:
        ix = np.arange(len(x))
        seat = ix % 6 if seats(p) > 1 else np.zeros(len(x), dtype=int)
        for label, metric in [
            ("single_spine", "POST_MULTI"),
            ("unsynapse", "POST_READ"),
            ("mute_silent", "POST_QUIET"),
            ("pool_ctx", "POST_RESID"),
            ("no_bootstrap", "POST_BOOT"),
            ("no_relax", "POST_RELAX"),
            ("unbounded", "POST_BOUNDED"),
            ("stop", "ANY_MORE"),
            ("instant", "DISK_TRACE"),
            ("instant", "WALL_TRACE"),
            ("pool_ctx", "POST_CTX"),
            ("pool_ctx", "DISK_TAG"),
            ("pool_ctx", "WALL_TAG"),
        ]:
            assert not m(metric)[ix, arms(p).index(label), seat].any(), (label, metric)
        assert np.array_equal(m("CREDIT_DROP")[:, 0], m("BRUISE_ALIVE")[:, 0])
        if p < 3:
            assert not m("CHILD")[:, AXES.index("unicell")].any()
            assert not m("LINK_READ")[:, AXES.index("nosynapse")].any()
            assert not m("MULTI")[:, AXES.index("singlespine")].any()
            assert not m("SILENT")[:, AXES.index("nodiff")].any()
    return tuple(
        int(m(key).sum(dtype=np.int64))
        for key in ("TIME", "ACT", "QUAL", "PAIRS", "GOOD")
    )


def verify(p):
    code, modes = deployment(p / "inputs")
    planned = docket(modes)
    assert planned == read(p / "design.json")
    assert (
        planned["worlds"] == 7152
        and planned["rows"] == 541440
        and planned["sample"] == 104569344
    )
    loc = p / "local"
    cloud = p / "cloud/out"
    blocks, other = read(loc / "blocks.json"), read(cloud / "blocks.json")
    sample, other_sample = read(loc / "spot.json"), read(cloud / "spot.json")
    assert (
        len(blocks) == 70
        and len(other) == 49
        and len(sample) == 112
        and len(other_sample) == 49
    )
    assert all(sample[k] == v for k, v in other_sample.items())
    assert set(blocks) & set(other) == {f"c00p{n}" for n in range(7)}
    assert all(blocks[k] == other[k] for k in set(blocks) & set(other))
    for path, cl in [(loc, range(10)), (cloud, [0, *range(10, 16)])]:
        assert {v.stem for v in path.glob("c??.npz")} == {f"c{i:02}" for i in cl}
        info = read(path / "spot_time.json")
        assert (
            info["scalar"] == (path == loc)
            and info["positions"] == (16 if path == loc else len(cl)) * 6535584
        )
    out = Counter()
    common = 0
    allkeys = []
    for cluster in range(16):
        file = f"c{cluster:02}.npz"
        with np.load((loc if cluster < 10 else cloud) / file) as data:
            for panel in range(7):
                name = f"c{cluster:02}p{panel}"
                j, ids = plan(cluster, panel, modes)
                r = data[f"p{panel}"]
                if cluster == 0:
                    with np.load(cloud / file) as v:
                        equal(v[f"p{panel}"], r, "cluster0")
                assert r.shape == (*ids.shape, WIDTH)
                keys = j[:, 0, 0]
                assert int(keys.min()) >= 1450000000
                allkeys.extend(set(map(int, keys)))
                signature = dict(input=sha(j, ids), summary=sha(r), shape=list(r.shape))
                assert (blocks if cluster < 10 else other)[name] == signature
                n = sample_count(cluster, panel)
                q = sample[name]
                assert q["result"] == sha(r[:n]) and q["input"] == sha(j[:n], ids[:n])
                assert (
                    q["actual"] == r[:n, ..., INDEX["ACT"]].sum()
                    and q["live"] == r[:n, ..., INDEX["TIME"]].sum()
                )
                assert len(q["fields_then_pools"]) == 8 and all(
                    len(s) == 64 for s in q["fields_then_pools"]
                )
                out.update({k: q[k] for k in ("actual", "live", "positions")})
                cut = j[:n, :, 3].copy()
                cut[:, 0] = 0
                if panel < 3:
                    cut[:, :10] = 0
                if panel == 6:
                    cut[:, 2] = 0
                common += int(cut.sum()) * seats(panel)
                result = trajectory_check(r, panel, keys)
                out.update(
                    dict(
                        zip(
                            [
                                "time_all",
                                "actions_all",
                                "eligible_all",
                                "paired_trials_all",
                                "paired_hits_all",
                            ],
                            result,
                        )
                    )
                )
    assert len(allkeys) == len(set(allkeys)) == planned["worlds"]
    assert common == read(loc / "spot_time.json")["common_prefix_positions"]
    assert out["positions"] == planned["sample"]
    return dict(
        worlds=planned["worlds"],
        rows=planned["rows"],
        scheduled=planned["total"],
        scalar_positions=out["positions"],
        actual_actions=out["actual"],
        living_positions=out["live"],
        common_prefix=common,
        full_overlap_blocks=7,
        spot_overlap_blocks=49,
        fields=FIELDS,
        pool=POOL,
        summary_columns=WIDTH,
        differences=0,
        **{k: s for k, s in out.items() if k.endswith("_all")},
    )


if __name__ == "__main__":
    base = Path(sys.argv[1])
    report = verify(base)
    put(base / "audit.json", report)
    print(report)
