"""Frozen primary definitions. Each vector contains 16 independent paired founding-cluster contrasts."""

from design154 import *
from fractions import Fraction
import csv
from functools import lru_cache

Q = 10**9
ALPHA = 0.05
FAMILY = 62


def rat(num, den):
    return Fraction(int(num), int(den)) if den else None


def combine(vec):
    return sum(vec, Fraction(0)) / len(vec) if all(x is not None for x in vec) else None


def diff(a, b):
    return [
        x - y if x is not None and y is not None else None
        for x, y in zip(a, b, strict=True)
    ]


def tri(seq):
    return [combine(v) for v in zip(*seq, strict=True)]


def to_num(x):
    return None if x is None else float(x)


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class Tables:
    def __init__(self, root):
        self.dna, self.modes = deployment(root / "inputs")
        self.dna = self.dna.reshape(16, 10, NGENE)
        stores = [
            np.load(root / ("local" if c < 10 else "cloud/out") / f"c{c:02}.npz")
            for c in range(16)
        ]
        self.panels = {}
        self.hours = {}
        self.matched = {}
        for p in range(7):
            db = np.stack([s[f"p{p}"] for s in stores])
            troop = [plan(c, p, self.modes) for c in range(16)]
            roster = np.stack([x[1][:, 0] for x in troop])
            name = (roster[0] & 65535) % 10
            assert np.all((roster & 65535) % 10 == name)
            self.hours[p] = (
                LAPS[p] - np.stack([v[0][:, 0, 1] >> 8 for v in troop]) // 56
            )
            view = {}
            if seats(p) == 1:
                for i, k in enumerate(arms(p)):
                    view[k] = db[:, :, i, 0, :]
                if p < 3:
                    for k in RIVAL:
                        self.matched[p, k] = view["main"]
            else:
                rows, chairs = np.where(name == 0)
                assert np.array_equal(rows, np.arange(126))
                for i, k in enumerate(arms(p)):
                    view[k] = np.stack([piece[rows, i, chairs] for piece in db])
                for k in RIVAL:
                    r, s = np.where(name == AXES.index(k))
                    assert len(r) == len(set(r)) == 90
                    view[k] = np.stack([piece[r, 0, s] for piece in db])
                    self.matched[p, k] = view["main"][:, r]
            self.panels[p] = view
        for z in stores:
            z.close()

    def col(self, p, k, tag):
        return self.panels[p][k][..., INDEX[tag]]

    def summed(self, p, k, tag):
        return self.col(p, k, tag).sum(1, dtype=np.int64)

    def energy(self, p, k, matching=None):
        y = self.matched[p, matching] if matching else self.panels[p][k]
        return [
            rat(x, 240 * y.shape[1]) for x in y[:, :, INDEX["R"]].sum(1, dtype=np.int64)
        ]

    def battles(self, ps, k, matching=None):
        return tri([self.energy(p, k, matching) for p in ps])

    def opportunities(self, ps, k, den, num):
        parts = []
        for p in ps:
            n = self.summed(p, k, num)
            d = self.hours[p].sum(1) if den == "planned" else self.summed(p, k, den)
            parts.append([rat(u, v) for u, v in zip(n, d)])
        return tri(parts)

    def rent(self, a, b, field, scale=1):
        common = (self.col(6, a, "CASH") > 0) & (self.col(6, b, "CASH") > 0)

        def one(k):
            return [
                rat(x * scale, n * 24 * 56)
                for x, n in zip(
                    np.where(common, self.col(6, k, field), 0).sum(1), common.sum(1)
                )
            ]

        return one(a), one(b), common.sum(1)

    def targets(self, ps, k):
        out = []
        for p in ps:

            def col(y, label="main"):
                return self.col(p, label, y)

            if k == "flatten_grn":
                v = (col("SWITCH_DIFF") + col("POST_HETERO")) > 0
            elif k == "echo":
                v = col("POST_BUMP") + col("RETURNED") > 0
            elif k == "unhold":
                v = col("POST_PROTECTED") > 0
            elif k == "no_relax":
                v = col("POST_BUMP") + col("RETURNED") > 0
            elif k == "unbounded":
                v = col("POST_BOUNDED") > 0
            elif k == "all_near":
                v = col("POST_UNCOVER") > 0
            elif k == "unstable":
                v = col("POST_GUARD") > 0
            elif k == "freeze_edges_intact":
                v = col("POST_WIRE") > 0
            elif k in [
                "plastic_scrambled",
                "freeze_edges_scrambled",
                "specific",
                "repair",
            ]:
                arm = "freeze_edges_intact" if k in ("specific", "repair") else "main"
                v = col("TAG_MOVED", arm) > 0
                if k == "repair":
                    v &= col("POST_WIRE", "plastic_scrambled") > 0
            else:
                tag = dict(
                    single_spine="POST_MULTI",
                    unsynapse="POST_READ",
                    stop="ANY_MORE",
                    lone="POST_MULTI_CELL",
                    mute_silent="POST_QUIET",
                    pool_ctx="POST_RESID",
                    no_bootstrap="POST_BOOT",
                )[k]
                v = col(tag) > 0
            out.append(v.sum(1))
        return np.sum(out, 0)


class Family:
    def __init__(self):
        self.tests = []
        self.sign = 1 - 2 * (
            (np.arange(65536, dtype=np.int64)[:, None] >> np.arange(16)) & 1
        )
        self.draws = np.random.default_rng(154951).integers(0, 16, size=(200000, 16))

    def add(self, group, field, name, unit, x, y, exposure=None):
        assert len(x) == len(y) == 16
        d = diff(x, y)
        exposed = None if exposure is None else [int(v) for v in exposure]
        why = []
        if exposed is not None and sum(exposed) == 0:
            why.append("no_target")
        val = [None if n is None else int(round(n * Q)) for n in d]
        valid = sum(v is not None for v in val)
        if valid == 16:
            z = np.array(val, np.int64)
            assert np.abs(z).max() < 2**56
            tail = int(((self.sign @ z) >= z.sum()).sum())
            p = tail / 65536
            correction = min(1.0, FAMILY * p)
            lower = float(
                np.quantile(z[self.draws].sum(1), ALPHA / FAMILY, method="linear")
                / (16 * Q)
            )
            estimate = float(z.sum() / (16 * Q))
            if estimate <= 0:
                why.append("mean")
            if correction > ALPHA:
                why.append("p")
            if lower <= 0:
                why.append("lower")
        else:
            why.append("incomplete")
            p = correction = lower = tail = estimate = None
        self.tests.append(
            dict(
                group=group,
                field=field,
                name=name,
                unit=unit,
                pass_gate=not why,
                left=to_num(combine(x)),
                right=to_num(combine(y)),
                delta=estimate,
                lower=lower,
                p=p,
                p_corr=correction,
                tail=tail,
                wins=sum(v is not None and v > 0 for v in val),
                positive_exposure_clusters=None
                if exposed is None
                else sum(i > 0 for i in exposed),
                valid=valid,
                reason=",".join(why),
                contrasts=val,
                reference=[to_num(t) for t in y],
                treatment=[to_num(t) for t in x],
                targets=exposed,
            )
        )

    def save(self, path):
        assert (
            len(self.tests) == 62
            and len({(q["group"], q["field"], q["name"]) for q in self.tests}) == 62
        )
        stats = dict(
            family=62,
            quantum=Q,
            alpha=ALPHA,
            seed=154951,
            paired_draws=200000,
            signs=65536,
            passed=sum(t["pass_gate"] for t in self.tests),
            tests=self.tests,
        )
        put(path / "tests.json", stats)
        write_csv(
            path / "gates.csv",
            [
                {
                    k: v
                    for k, v in t.items()
                    if k not in ["targets", "reference", "treatment", "contrasts"]
                }
                for t in self.tests
            ],
        )
        print(
            "family",
            len(self.tests),
            "pass",
            stats["passed"],
            "battle",
            sum(t["pass_gate"] for t in self.tests if t["group"] == "battle"),
        )


def score(root):
    if not (root / "audit.json").exists():
        raise RuntimeError("missing verification record")
    db = Tables(root)
    family = Family()
    for field, ps in [("solo", range(3)), ("pvp", range(3, 6))]:
        main = db.battles(ps, "main")
        for opponent in RIVAL:
            family.add(
                "battle",
                field,
                opponent,
                "cal",
                db.battles(ps, "main", opponent),
                db.battles(ps, opponent),
            )
        for arm in CUT:
            family.add(
                "fork",
                field,
                arm,
                "cal",
                main,
                db.battles(ps, arm),
                db.targets(ps, arm),
            )
        right = db.battles(ps, "freeze_edges_intact")
        wrong = db.battles(ps, "freeze_edges_scrambled")
        family.add(
            "tags", field, "specific", "cal", right, wrong, db.targets(ps, "specific")
        )
        family.add(
            "tags",
            field,
            "repair",
            "cal",
            diff(right, wrong),
            diff(main, db.battles(ps, "plastic_scrambled")),
            db.targets(ps, "repair"),
        )
        family.add(
            "memory",
            field,
            "per_lap",
            "fraction",
            db.opportunities(ps, "main", "planned", "HIT"),
            db.opportunities(ps, "single_spine", "planned", "HIT"),
            db.targets(ps, "single_spine"),
        )
        family.add(
            "memory",
            field,
            "opposite_b",
            "fraction",
            db.opportunities(ps, "main", "PAIRS", "GOOD"),
            [Fraction(1, 2)] * 16,
        )
    for tag, left, right, col, scale, unit in [
        ("complex_cells", "complex", "easy", "END_N", 1, "cells"),
        ("complex_links", "complex", "easy", "END_E", 1, "edges"),
        ("save_body", "noprune", "relax", "END_N", 82, "bytes"),
        ("save_links", "noprune", "relax", "END_E", 3, "bytes"),
    ]:
        x, y, exposure = db.rent(left, right, col, scale)
        if left == "noprune":
            common = (db.col(6, left, "CASH") > 0) & (db.col(6, right, "CASH") > 0)
            exposure = (
                common
                & (
                    db.col(
                        6,
                        "relax",
                        "POST_CUTCELL" if tag == "save_body" else "POST_CUTLINK",
                    )
                    > 0
                )
            ).sum(1)
        family.add("structure", "change", tag, unit, x, y, exposure)
    for label in ["noprune", "keep_edges"]:
        exposure = db.summed(6, "relax", "POST_CUTLINK")
        if label == "noprune":
            exposure = exposure + db.summed(6, "relax", "POST_CUTCELL")
        family.add(
            "structure",
            "change",
            label,
            "cal",
            db.energy(6, "relax"),
            db.energy(6, label),
            exposure,
        )
    family.save(root / "score")


if __name__ == "__main__":
    score(Path(sys.argv[1]).resolve())
