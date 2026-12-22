"""Use the same input and permutation sequence for the frozen genes as at preflight."""

import runtime
from pathlib import Path
import inspect
import numpy as np
import gates
import diagnose
from pipeline import check, dump


def paired():
    # Keep the original signed code intact. Consume the original preflight draws
    # before replacing only the gene matrix. No test or tolerance changes.
    fn = inspect.getsource(gates.gates)
    orig = 'genes = blindgenes()[:, 0] if champ else rng.normal(0, 0.45, (4, 208)).astype("f")'
    assert fn.count(orig) == 1
    revised = fn.replace(
        orig,
        """rng.normal(0, 0.45, (4, 208))
    genes = blindgenes()[:, 0]""",
    )
    env = dict(vars(gates))
    exec(compile(revised, "paired_input_gate", "exec"), env)
    return env["gates"](True)


def independent():
    rng = np.random.default_rng(71234)
    reference = {}
    for n in (6, 8, 12):
        x = rng.normal(size=(128, 68)).astype("f").astype("d")
        sensors = (0.2 * x[:, 3 * n + np.r_[1, 2, 4:10]]).astype("f").astype("d")

        def normalized(z):
            m = z[0].copy()
            v = np.zeros(8)
            rel = []
            for t, u in enumerate(z):
                if t < 112:
                    d = u - m
                    m += 0.0005 * d
                    v += 0.005 * (d * d - v)
                r = (u - m) / (np.sqrt(v) + 1.0e-4)
                rel.append(np.sign(r) * np.log1p(abs(r)))
            return np.array(rel)

        b = normalized(sensors)
        for mult in [0.1, 10.0]:
            reference[f"{n}_{mult}"] = float(
                np.linalg.norm(normalized(sensors * mult) - b) / np.linalg.norm(b)
            )
        for _ in range(64):
            rng.permutation(n)
    return reference


def sidecheck(report):
    ref = independent()
    for k in "BD":
        for item, value in ref.items():
            assert abs(report["arms"][k]["scale"][item] - value) < 1.0e-12
    failures = {k: v for k, v in ref.items() if v >= 0.02}
    return dict(
        unpaired_scale_pass=not failures,
        threshold=0.02,
        failures=failures,
        independent=ref,
    )


if __name__ == "__main__":
    import json

    check("frozen", "initial", "native", "training")
    diag = json.loads(Path("raw/diagnostic.json").read_text())
    dump("raw/original_scale.json", sidecheck(diag))
    report = paired()
    pre = json.loads(Path("raw/pre.json").read_text())
    for a in "ABCD":
        assert report["arms"][a]["scale"] == pre["arms"][a]["scale"]
    dump("raw/champion.json", report)
