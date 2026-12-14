"""Low-volume mechanism tables, no further simulation."""

from score154 import *
from collections import Counter


def stats(root):
    criterion = root / "score"
    assert (criterion / "tests.json").exists()
    db = Tables(root)
    by = []
    across = []
    traits = []
    mix = []
    pairs = []
    survival = []
    for field, ps in [("solo", range(3)), ("pvp", range(3, 6))]:
        for k in db.panels[ps[0]]:
            total = Counter()
            for p in ps:
                x = db.panels[p][k]
                for c, block in enumerate(x):
                    r = dict(
                        field=field,
                        cluster=c,
                        panel=PANEL[p],
                        arm=k,
                        births=len(block),
                        survivors=int((block[:, INDEX["CASH"]] > 0).sum()),
                        positive=int((block[:, 0] > 0).sum()),
                    )
                    y = block.sum(0, dtype=np.int64)
                    r.update(
                        {
                            col: int(y[i])
                            for i, col in enumerate(FIELDS154[: INDEX["EARLY0"]])
                            if col not in ("MIN_DELAY", "MAX_DELAY")
                        }
                    )
                    if k in arms(p):
                        r["planned"] = int(db.hours[p][c].sum())
                    else:
                        r["planned"] = None
                    by.append(r)
                    total.update(
                        {
                            h: v
                            for h, v in r.items()
                            if type(v) == int and h != "cluster"
                        }
                    )
                if k in RIVAL:
                    base = db.matched[p, k]
                    for c in range(16):
                        a = base[c]
                        b = x[c]
                        pairs.append(
                            dict(
                                field=field,
                                panel=PANEL[p],
                                arm=k,
                                cluster=c,
                                births=len(a),
                                main=int(a[:, 0].sum()),
                                opponent=int(b[:, 0].sum()),
                                main_eat=int(a[:, 3].sum()),
                                opponent_eat=int(b[:, 3].sum()),
                                main_survive=int((a[:, INDEX["CASH"]] > 0).sum()),
                                opponent_survive=int((b[:, INDEX["CASH"]] > 0).sum()),
                            )
                        )
            across.append(
                dict(
                    field=field,
                    arm=k,
                    R_balanced=float(combine(db.battles(ps, k))),
                    **total,
                )
            )
        for c in range(16):
            for k in [
                "main",
                "tuned",
                "singlespine",
                "nodiff",
                "nosynapse",
                "sham",
                "blank",
            ]:
                g = db.dna[c, AXES.index(k)].astype(int)
                action = sum(int(db.summed(p, k, "POST_ACT")[c]) for p in ps)
                ret = sum(int(db.summed(p, k, "BACK")[c]) for p in ps)
                stalls = sum(int(db.summed(p, k, "STALLS")[c]) for p in ps)
                trap = sum(int(db.summed(p, k, "STALL_BACK")[c]) for p in ps)
                traits.append(
                    dict(
                        field=field,
                        cluster=c,
                        arm=k,
                        curiosity=int(8 * np.clip(g[106], 0, 48)),
                        discount_64=int(np.clip(g[107] + 44, 0, 63)),
                        rate_16=int(np.clip(11 + int(g[109] / 5), 1, 16)),
                        write_gate=int(g[110]),
                        signal_mask=",".join(map(str, g[112:116])),
                        coefficients=",".join(map(str, 1 + (g[116:120] & 1))),
                        grow=g[96],
                        novelty=g[97],
                        motor=g[64],
                        adhesion=g[103],
                        admit=g[104],
                        activity=action,
                        trap=ret,
                        idle=stalls,
                        trap_idle=trap,
                        trap_ratio=trap / ret if ret else None,
                    )
                )
        for label in [
            "main",
            "flatten_grn",
            "single_spine",
            "unsynapse",
            "freeze_edges_intact",
            "freeze_edges_scrambled",
            "plastic_scrambled",
            "stop",
            "lone",
            "mute_silent",
            "pool_ctx",
            "no_bootstrap",
            "echo",
            "unhold",
            "no_relax",
            "unbounded",
            "all_near",
            "unstable",
        ]:
            count = 0
            alter = 0
            for p in ps:

                def signal(k):
                    return db.panels[p][k][..., INDEX["FINAL0"] : INDEX["FINAL1"] + 1]

                count += int(np.any(signal("main") != signal(label), axis=-1).sum())
                alter += int(
                    np.count_nonzero(db.col(p, "main", "R") != db.col(p, label, "R"))
                )
            mix.append(
                dict(field=field, cut=label, final_pool_changes=count, R_changes=alter)
            )
    for c in range(16):
        for k in HABITAT:
            z = db.panels[6][k][c]
            base = db.panels[6]["relax"][c]
            live = z[:, INDEX["CASH"]] > 0
            both = live & (base[:, INDEX["CASH"]] > 0)
            one = dict(
                cluster=c,
                arm=k,
                births=len(z),
                survive=int(live.sum()),
                paired_relax=int(both.sum()),
                R=int(z[:, 0].sum()),
            )
            for v in [
                "PRE_N",
                "PRE_E",
                "END_N",
                "END_E",
                "TAX_LATE",
                "POST_NEW",
                "POST_WIRE",
                "POST_CUTCELL",
                "POST_CUTLINK",
            ]:
                one[v] = int(z[live, INDEX[v]].sum())
                one[v + "_all"] = int(z[:, INDEX[v]].sum())
            survival.append(one)
    for name, table in [
        ("panel_cluster", by),
        ("mechanism", across),
        ("joint", pairs),
        ("traits", traits),
        ("fork", mix),
        ("habitat", survival),
    ]:
        full = list(dict.fromkeys(y for x in table for y in x))
        write_csv(
            criterion / (name + ".csv"),
            [{col: r.get(col) for col in full} for r in table],
        )
    print(
        "tables", len(by), len(across), len(pairs), len(traits), len(mix), len(survival)
    )


if __name__ == "__main__":
    stats(Path(sys.argv[1]).resolve())
