"""Frozen primary statistics. All rows are retained, cluster is the unit of inference."""

from docket130 import *
from terminal130 import filepart, K, X
from review130 import load_small
from pairs4 import nearest, ClusterSample
import csv


def tab(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def by_group(values):
    assert len(values) % 16 == 0 and values.ndim == 1
    return values.reshape(16, -1).sum(axis=1, dtype="i8")


def gather(root, local, panel, fixture):
    spec = load(root / "request.json")["panels"][panel]
    rule = read(root, panel, fixture)
    p = spec["seats"]
    n = len(rule["world"])
    profiles = {}
    for arm in arms(panel):
        cases = [load_small(local, panel, arm, j) for j in range(0, n, spec["step"])]
        a, b, c = [np.concatenate(items, axis=0) for items in zip(*cases)]
        for i, role in enumerate(ROLES if arm == "main" and p > 1 else (arm,)):
            focus = (rule["focal"] + i) % p
            ix = np.arange(n)
            assert role not in profiles
            if role in ORDER:
                eq(rule["ids"][arms(panel).index(arm), ix, focus] % 10, ORDER.index(role))
            profiles[role] = (a[ix, focus], b[ix, :, focus], c[ix, :, focus])
    return rule, profiles


def fixed_diff(num, den):
    return [nearest(int(n), int(d)) if d else None for n, d in zip(num, den)]


def comfort(world, data):
    end = world["stops"][0] // 24
    eq(world["stops"], np.broadcast_to(end[None] * 24, world["stops"].shape))
    assert {48, 64, 128, 160} <= set(end)

    def section(role, col, start=128, finish=160):
        return data[role][1][:, (end > start) & (end <= finish), K[col]].sum(axis=1, dtype="i8")

    def survives(w):
        return data[w][0][:, M["dead"]] == 0

    valid = survives("complex") & survives("simple")
    matched = survives("turn") & survives("noprune")
    N = by_group(valid)
    J0 = by_group(matched)
    diff = by_group((section("complex", "occupied") - section("simple", "occupied")) * valid)
    size = by_group((section("noprune", "occupied") - section("turn", "occupied")) * matched)
    charge = size + by_group((section("noprune", "own") - section("turn", "own")) * matched)
    before = by_group(matched * section("turn", "occupied", 48, 64))
    after = by_group(matched * section("turn", "occupied"))
    small = by_group(matched * section("noprune", "occupied"))
    cut = by_group(matched * section("turn", "remove", 64))
    shrink = fixed_diff(40 * (2 * before - after), J0 * 32 * 24)
    eq(section("noprune", "remove", 64), 0)
    eq(section("noprune", "occupied", 48, 64), section("turn", "occupied", 48, 64))
    for w in data:
        eq(data[w][0][:, M["ticks"]][survives(w)], 160 * 24)
    finite = all(x is not None for x in shrink)
    report = dict(
        scale_counts=N.tolist(),
        pair_counts=J0.tolist(),
        paid_ticks=32 * 24,
        growth_integral=diff.tolist(),
        preswitch_cell_integral=before.tolist(),
        after_cell_integral=after.tolist(),
        no_prune_cell_integral=small.tolist(),
        charge_advantage_ticks=charge.tolist(),
        post_prunes=cut.tolist(),
        shrink_nanobytes=shrink,
        decreases=finite and sum(shrink) > 0,
        mean_reduction=sum(shrink) / (16e9) if finite else None,
        alive={q: int(np.sum(survives(q))) for q in data},
        recovered=int(cut.sum()) > 0,
    )
    result = [
        ("comfort_scale", fixed_diff(diff, N * 32 * 24), "cells"),
        ("comfort_space", fixed_diff(40 * size, J0 * 32 * 24), "bytes"),
        ("comfort_energy", fixed_diff(charge, J0 * 32 * 24 * 60), "cal/tick"),
    ]
    return result, report


def decision(root, local, evidence, out):
    baseline = load(local / "evidence.json")
    fixture = baseline["fixture"]
    checked = load(evidence)
    assert (
        checked["source"] == sha(local / "evidence.json")
        and checked["mismatches"] == 0
        and checked["fixture"] == fixture
    )
    assert baseline["bank"] == digest(bank(root, fixture))
    out.mkdir()
    audit = ClusterSample(16, 200000, 130417, 22)
    tests = {}

    def claim(key, values, units, scale):
        assert key not in tests and len(values) == 16
        if any(x is None for x in values):
            tests[key] = dict(available=False, units=units, scale=int(scale), raw=values, passes=False)
            return
        tests[key] = dict(available=True, units=units, **audit.test(values, int(scale)))

    stats = {}
    n_by_group = {}
    indices = []
    plan = {}
    panel_ledger = []
    splits = None
    for i, name in enumerate(PANEL):
        rule, matches = gather(root, local, name, fixture)
        n_by_group[name] = len(rule["world"]) // 16
        stats[name] = {}
        for role, (a, b, c) in matches.items():
            assert len(a) == n_by_group[name] * 16
            value = a[:, M["surplus"]].astype("i8")
            eq(value, np.maximum(0, a[:, M["energy"]] - 43200))
            injury = a[:, M["pain"]].astype("i8")
            dollars = by_group(value)
            hurt = by_group(injury)
            live = by_group(a[:, M["dead"]] == 0)
            moves = by_group(a[:, M["steps"]])
            post = (
                by_group(
                    b[
                        :,
                        4:,
                        :,
                    ]
                    .take(K["revised"], axis=2)
                    .sum(axis=1)
                )
                if i < 6
                else np.zeros(16, dtype="i8")
            )
            if role == "noplan":
                eq(post, 0)
                eq(b[:, 4:, K["view"]], 0)
            if role == "bill":
                eq(post, 0)
            if role == "unwire":
                eq(b[:, 4:, K["pulses"]], 0)
                eq(b[:, 4:, K["credit"]], 0)
            if role == "stop":
                eq(b[:, 1:, K["divide"]], 0)
            if role in ("single", "unicell"):
                eq(a[:, M["mitosis"]], 0)
                eq(a[:, M["maxcount"]], 1)
            if role == "lone":
                eq(b[:, 4:, K["divide"]], 0)
                eq(b[:, 4:, K["remove"]], 0)
            stats[name][role] = dict(R=dollars, harm=hurt, survival=live, steps=moves, revise=post)
            for g in range(16):
                indices.append(
                    dict(
                        panel=name,
                        arm=role,
                        cluster=g,
                        n=n_by_group[name],
                        R_ticks=int(dollars[g]),
                        injury_ticks=int(hurt[g]),
                        survival=int(live[g]),
                        steps=int(moves[g]),
                        revise_post=int(post[g]),
                    )
                )
            panel_ledger.append(
                dict(
                    panel=name,
                    arm=role,
                    n=len(a),
                    R=value.mean() / 60,
                    survive=live.sum() / len(a),
                    injury=injury.mean() / 60,
                    steps=moves.sum() / len(a),
                    cells=a[:, M["rent"]].sum() / a[:, M["ticks"]].sum(),
                    hits_cap=(a[:, M["maxcount"]] == 44).mean(),
                    terminal=int(c[..., X["major4"]].sum()),
                    paid=int(c[..., X["taken"]].sum()),
                    reached=int((c[..., X["major4"]].sum(axis=1) > 0).sum()),
                    closed=int(c[..., X["denied"]].sum()),
                    late=int(a[:, M["depleted"]].sum()),
                    split=int(a[:, M["mitosis"]].sum()),
                    pruned=int(a[:, M["pruned"]].sum()),
                    reads=int(a[:, M["queries"]].sum()),
                    preplay_changes=int(a[:, M["revise"]].sum()),
                    revised_after=int(post.sum()),
                )
            )
        if name == "comfort":
            more, splits = comfort(rule, matches)
        del rule, matches
    arenas = ("solo", "pvp")

    def combine(field, role, key="R"):
        names = PANEL[:3] if field == "solo" else PANEL[3:6]
        assert len({n_by_group[p] for p in names}) == 1
        return sum(stats[p][role][key] for p in names)

    def difference(field, role):
        scale = n_by_group[PANEL[0 if field == "solo" else 3]] * 3 * 60
        claim(field + "_" + role, combine(field, "main") - combine(field, role), "cal", scale)

    for arena in arenas:
        for role in ("tuned", "unicell", "blank", "sham"):
            difference(arena, role)
    for arena in arenas:
        for role in ("stop", "unwire", "lone", "noplan"):
            difference(arena, role)
    for arena in arenas:
        scale = n_by_group[PANEL[0 if arena == "solo" else 3]] * 3 * 60
        claim(
            arena + "_injury", combine(arena, "noplan", "harm") - combine(arena, "main", "harm"), "cal", scale
        )
        rerouted = int(combine(arena, "main", "revise").sum())
        alive = int((combine(arena, "main", "survival") - combine(arena, "noplan", "survival")).sum())
        actions = int((combine(arena, "main", "steps") - combine(arena, "noplan", "steps")).sum())
        causal = rerouted > 0 and (
            tests[arena + "_noplan"]["passes"]
            or (tests[arena + "_injury"]["passes"] and alive >= 0 and actions >= 0)
        )
        plan[arena] = dict(
            post_change_reroute=rerouted, alive_delta=alive, actions_delta=actions, supported=causal
        )
    for key, q, units in more:
        claim(key, q, units, 10**9)
    claim(
        "comfort_R",
        stats["comfort"]["turn"]["R"] - stats["comfort"]["noprune"]["R"],
        "cal",
        60 * n_by_group["comfort"],
    )
    assert len(tests) == 22
    dual = all(tests[k]["passes"] for k in list(tests)[:8])
    saved = (
        all(tests[k]["passes"] for k in ["comfort_space", "comfort_energy", "comfort_R"])
        and splits["recovered"]
        and splits["decreases"]
        and splits["alive"]["turn"] >= splits["alive"]["noprune"]
    )
    verdict = dict(
        fixture=fixture,
        dual=dual,
        paired_tests=sum(t["passes"] for t in tests.values()),
        total=len(tests),
        planning=plan,
        scaling=tests["comfort_scale"]["passes"],
        economy=saved,
        wiring={a: tests[a + "_unwire"]["passes"] for a in arenas},
        growth={a: tests[a + "_stop"]["passes"] for a in arenas},
        lone={a: tests[a + "_lone"]["passes"] for a in arenas},
    )

    def row(j, name, k):
        return dict(
            id=j + 1,
            measure=name,
            units=k["units"],
            available=k["available"],
            **{
                c: k.get(c)
                for c in ("mean", "lower", "p_ge", "p", "p_corrected", "positive", "zero", "negative")
            },
            passes=k["passes"],
        )

    save(out / "verdict.json", verdict)
    save(out / "tests.json", tests)
    save(out / "comfort.json", splits)
    tab(out / "tests.csv", [row(i, k, v) for i, (k, v) in enumerate(tests.items())])
    tab(out / "clusters.csv", indices)
    tab(out / "panels.csv", panel_ledger)
    print("scored", len(tests), "fixture", fixture)
    if not fixture:
        print(verdict)


if __name__ == "__main__":
    decision(*map(Path, sys.argv[1:]))
