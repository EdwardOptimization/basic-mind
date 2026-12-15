"""Local independent audit of the two receipts. No simulator and no GPU required."""
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np
import torch
from .meta_export import META, INPUT, public_code
from .collect import CACHE, FULL, sha
from .v4_7d4_trainer import unpack_brain
from .v4_7d4_brain_agent import local_response, local_offset, fast_zero
from .genome import decode, install, ZERO, LOCI


def read(path):
    return json.loads(path.read_text())


def bootstrap():
    protocol = read(META / "PROTOCOL.json")
    assert sha(INPUT / "inputs.sha256") == protocol["inputs"]
    for row in (INPUT / "inputs.sha256").read_text().splitlines():
        value, path = row.split()
        assert value == sha(INPUT / path)
    for name, signature in read(INPUT / "exposures.json")["source"].items():
        assert signature == sha(CACHE / name)
    assert (INPUT / "operators.py").read_text() == public_code()
    for name in ("meta_worker.py", "genome.py"):
        assert sha(INPUT / name) == sha(Path(__file__).with_name(name))
    sys.path.insert(0, str(INPUT))
    import meta_worker as w
    import operators as op
    sys.path.pop(0)
    assert Path(w.__file__).parent.resolve() == INPUT.resolve()
    return protocol, w, op


def safe(p):
    return torch.load(p, map_location="cpu", weights_only=True)


@torch.inference_mode()
def compare_live(w, op, gene):
    """Same causal input stream drives float32 wake and the vectorized search surrogate."""
    agent = unpack_brain(safe(CACHE / FULL / "learner.pt")["agent"])
    install(agent.core, gene)
    core = agent.core
    sd = safe(INPUT / "policy_and_dynamics.pt")["core"]
    deployed = w.core_from_state({k: v.double() for k, v in sd.items()})
    tape = safe(CACHE / "shared/contacts.pt")
    g = torch.from_numpy(decode(gene)).double()[None]
    scalars = tuple(g.split(1, -1))
    mx, mh, steps = 0., 0., 0
    for i in (0, 4):
        theta = tape["design"][i, 1]
        items = tape["x"][i, 2]
        h = tuple(torch.zeros(k) for k in (48, 48, 1))
        state = fast_zero()
        ht = tuple(k[None].double() for k in h)
        mem = tuple(torch.from_numpy(k[None]).double() for k in state)
        for t, x in enumerate(items):
            a, hf, hs, latch, _ = core.control(x, *h, theta)
            h = hf, hs, latch
            u = np.clip(a.numpy() + local_offset(a.numpy(), x.numpy(), hf.numpy(), state, 1., core.g), -1., 1.)
            y = x[None].double()
            chunk, h1, h2, h3, _ = deployed.control_genes(y, *ht, theta[None].double(), g)
            ht = h1, h2, h3
            stream = (chunk + op.local_offset(chunk, y, h1, mem, 1., scalars, 1., torch)).clamp(-1., 1.)
            mx = max(mx, float(np.abs(u - stream[0].numpy()).max()))
            steps += 1
            if t + 1 < len(items):
                nxt = items[t+1]
                state = local_response(x.numpy(), u, nxt.numpy(), hf.numpy(), state,
                                       core.response.numpy(), 1., .88, 1., core.g)
                mem = op.local_response(y, stream, nxt[None].double(), h1, mem, deployed.response,
                                        1., .88, 1., scalars, torch)
                mh = max(mh, *(float(np.abs(t0 - t1[0].numpy()).max())
                               for t0, t1 in zip(state, mem, strict=True)))
    count = sum(x.numel() for x in core.parameters())
    nb = sum(x.numel() * x.element_size() for x in core.parameters())
    assert mx < 1e-4 and mh < 1e-3, (mx, mh)
    return dict(command_linf=mx, private_linf=mh, steps=steps, core_scalars=count,
                core_bytes=nb, scalars_per_gene=count/len(gene), bytes_per_byte=nb/gene.nbytes)


def validate(stage=None, write=False):
    torch.set_num_threads(1)
    proto, w, op = bootstrap()
    receipts, champions, files = {}, {}, {}
    for part, lineage in proto["device_shards"].items():
        base = META / part
        info = read(base / "device.json")
        assert info["lineages"] == lineage and info["input_hash"] == proto["inputs"]
        assert info["generation_count"] == w.GENERATIONS and info["population"] == w.P
        assert info["population_rolls"] == 1 + 68 * len(lineage)
        receipts[part] = info
        for n in lineage:
            path = base / f"line{n:02d}.npz"
            prog = w.verify_generation(path)
            if n in champions:
                np.testing.assert_array_equal(champions[n], prog)
            champions[n], files[n] = prog, path
    assert sorted(champions) == list(range(w.ISLANDS))
    assert "5080" in receipts["local"]["device"] and "A100" in receipts["cloud"]["device"]
    overlap = min(x["end"] for x in receipts.values()) - max(x["start"] for x in receipts.values())
    assert overlap > 0
    left, right = META / "local", META / "cloud"
    common = {}
    for n in proto["common"]:
        with np.load(left / f"line{n:02d}.npz") as a, np.load(right / f"line{n:02d}.npz") as b:
            for k in ("population", "fitness", "champion"):
                np.testing.assert_array_equal(a[k], b[k])
            common[str(n)] = dict(decision_disagreements=0, genomes=int(a["fitness"].size),
                                  linf=float(abs(a["returns"] - b["returns"]).max()))
    x, y = [np.load(d / "probe.npy", allow_pickle=False) for d in (left, right)]
    np.testing.assert_array_equal(w.selection(x), w.selection(y))
    if stage is not None:
        stage.mkdir(exist_ok=False)
        for p in files.values():
            (stage / p.name).write_bytes(p.read_bytes())
        print("Two-device consensus", common, overlap, flush=True)
        return
    receipt = read(META / "final/device.json")
    assert receipt["input_hash"] == proto["inputs"] and receipt["population_rolls"] == 17
    table = np.load(META / "final/tournament.npz", allow_pickle=False)
    np.testing.assert_array_equal(table["codes"], np.stack([ZERO, *[champions[i] for i in sorted(champions)]]))
    assert table["returns"].shape == (16, 13, 5)
    assert np.isfinite(table["returns"]).all()
    scores = w.selection(table["returns"].mean(0))
    np.testing.assert_array_equal(table["fitness"], scores)
    i = int(np.argmax(scores[1:])) + 1
    assert i == int(table["chosen"])
    winner = table["codes"][i]
    assert winner.dtype == np.int8 and winner.nbytes == 32
    mult = w.ISLANDS * 68 * w.P
    results = dict(gene=winner.tolist(), winner_lineage=i-1, default_return=int(scores[0]),
                   chosen_return=int(scores[i]), scores=scores.tolist(), scale=w.SCALE,
                   return_by_family_and_search_rate=table["returns"].mean(0).tolist(),
                   inputs=proto["inputs"], common=common, probe_linf=float(abs(x-y).max()),
                   overlapping_job_seconds=overlap, programs=w.P*w.GENERATIONS*w.ISLANDS,
                   unique_panel_evaluations=mult, model_transition_steps=mult*w.T*w.N*w.M,
                   devices=receipts, decoded=decode(winner).tolist(), G0=compare_live(w, op, ZERO),
                   G3D=compare_live(w, op, winner))
    gene_file, json_file = META / "G3D.i8", META / "evolution.json"
    if write:
        with gene_file.open("xb") as stream:
            stream.write(winner.tobytes())
        with json_file.open("x") as stream:
            json.dump(results, stream, indent=2, allow_nan=False)
        with (META / "loci.csv").open("x") as stream:
            csv.writer(stream).writerows([["name","initial","radius","signed_int8","expressed"],
                *[(*k,int(q),float(x)) for k, q, x in zip(LOCI,winner,decode(winner),strict=True)]])
    assert gene_file.read_bytes() == winner.tobytes()
    assert read(json_file) == results
    print("Audited selection, full training-only replay of all parent choices", results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    validate(args.stage, args.write)
