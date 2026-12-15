"""Preregistered addresses, policy roles and pinned checkpoints. No outcome-based sampling."""

from pathlib import Path
import json
from .upstream import BASE, digest

HERE = Path(__file__).resolve().parent
R = BASE / "results/native_embodied_brain_v4/phase8a"
MODEL = R.parent / "phase7d4/v4_7d4_models.pt"
MODEL_SHA = "432e375db6ab3ffbd9d7a723df13ed2eecf98f8dd7759ce97a3961313dfc0431"
PLAN_SHA = "635539985a66bce626f5d463f9f7507da23fc25be810bfdb8eefdcd59701932e"
FROZEN = R / "FROZEN.json"
START = R / "PRIMARY_STARTED.json"
LAYERS = ("PL", "PH", "SL", "SH", "QL", "QH")
AB = ("G3D", "G0", "Flat", "Static_VLA")
SEARCH = ("00", "03", "30", "33", "X03", "X33")
# arm -> (decision / source of its prior, take prior instead of search, online genome)
ARMS = dict(
    **{a: (a, False, a[-1]) for a in SEARCH[:4]},
    **{
        "0P0": ("00", True, "0"),
        "3P3": ("33", True, "3"),
        "X03": ("X03", False, "3"),
        "X33": ("X33", False, "3"),
        "03E0": ("03", False, "0"),
        "0P3": ("03", True, "3"),
        "X0P3": ("X03", True, "3"),
        "X3P3": ("X33", True, "3"),
    },
)
PRIMARY = tuple(ARMS)[:8]
MODES = ("primary", "replay1", "replay2")


def design():
    rows = {}
    for s in range(18100, 18124):
        flip = (s // 100 + s) % 2
        for group in LAYERS:
            kind, level = group
            hi = int(level == "H")
            offset = hi ^ flip
            i = dict(P=hi, S=2 + offset, Q=4 + offset + 2 * (((s - 18100) // 4) % 2))[
                kind
            ]
            key = f"{s}-{group}"
            if kind == "Q":
                mate = f"{18100 + ((s - 18100) ^ 4)}-{group}"
                suffix = f"peg_q{i - 4}"
            else:
                other = dict(P="S", S="P")[kind]
                mate = f"{s}-{other}{level}"
                mode = (
                    "push_to_release",
                    "push_to_release",
                    "interlock_side_pos",
                    "interlock_side_neg",
                )[i]
                suffix = f"dr_{mode}_{i}"
            base = s * 1000 + i * 31
            rows[key] = dict(
                name=f"SuiteC_eval_s{s}_{suffix}",
                seed=s,
                layer=group,
                i=i,
                donor=mate,
                first=base + 1,
                planner=base + 2,
                second=base + 3,
                layout=s * 10000 + i * 97 + 55,
            )
    for k, d in rows.items():
        other = rows[d["donor"]]
        assert other["donor"] == k and d["donor"] != k
        assert d["layer"][1] == other["layer"][1]
        assert (d["i"] < 4) == (other["i"] < 4)
        assert (
            (d["i"] ^ other["i"]) == 2
            if d["i"] >= 4
            else (d["i"] // 2 != other["i"] // 2)
        )
    pairs = [[k, d["donor"]] for k, d in rows.items() if k < d["donor"]]
    assert len(pairs) == 72 and len({k for pair in pairs for k in pair}) == 144
    jobs = {f"C{i:02}": pair for i, pair in enumerate(pairs)}
    jobs.update({f"AB{s}": s for s in range(18200, 18210)})
    return {
        "targets": rows,
        "jobs": jobs,
        "arms": {a: list(v) for a, v in ARMS.items()},
        "ab": list(AB),
        "real": 2496,
        "shadows": 6048,
        "workers": 16,
    }


def fingerprint():
    plan = digest(R / "EVAL_PLAN.md")
    sha = digest(MODEL)
    assert plan == PLAN_SHA and sha == MODEL_SHA
    return dict(
        plan=plan,
        checkpoint=sha,
        panel=design(),
        upstream=digest(R / "upstream.before.json"),
        executable={
            p: digest(HERE / p)
            for p in [
                "__init__.py",
                "panel.py",
                "upstream.py",
                "evaluation.py",
                "runner.py",
            ]
        },
    )


def verify():
    frozen = json.loads(FROZEN.read_text())
    assert all(frozen[k] == v for k, v in fingerprint().items())
    return frozen
