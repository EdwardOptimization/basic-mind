"""Replay a sealed sensory stream with the independent C++17 observer. Standard library only."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import zlib

ROOT = Path(__file__).resolve().parent
RECORD = 96 * 4 + 2528


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest_bytes(b):
    return hashlib.sha256(b).hexdigest()


def verify():
    data = json.loads((ROOT / "files.json").read_text())
    for name, stamp in data.items():
        check(name == Path(name).name, "unsafe filename")
        check(digest_bytes((ROOT / name).read_bytes()) == stamp, "integrity: " + name)
    check((ROOT / "v5.i8").stat().st_size == 6144, "bank size")
    return len(data)


def build(tmp, compiler="g++"):
    exe = Path(tmp) / "observer"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O3",
            "-pedantic-errors",
            "-Wall",
            "-Wextra",
            str(ROOT / "shadow.cc"),
            "-o",
            str(exe),
        ],
        check=True,
    )
    return exe


def encode(rows):
    return struct.pack("<4sI", b"BMG5", len(rows)) + b"".join(struct.pack("<iiIiiii", *row) for row in rows)


def graph_frames(blob):
    # Decode the C++ verified image. A new serial number is assigned after
    # every allocation, even when an address is reused in the same tick.
    layout = json.loads((ROOT / "layout.json").read_text())["fields"]
    serial = {1: 1}
    total = 1
    for tick in range(len(blob) // RECORD):
        offset = tick * RECORD
        frame = dict(zip(layout, struct.unpack_from("<96i", blob, offset), strict=True))
        pos = offset + 384
        money, age, yolk, mask = struct.unpack_from("<iHHQ", blob, pos)
        if frame["recycle"]:
            del serial[frame["recycle"]]
        if frame["baby"]:
            total += 1
            serial[frame["baby"]] = total
        nodes = []
        edges = []
        for k in range(1, 33):
            if not (mask >> (k - 1)) & 1:
                continue
            index = pos + 288 + (k - 1) * 70
            (
                skin,
                peer,
                strain,
                visits,
                tried,
                ligand,
                receptor,
                carrier,
                asym,
                pulse,
                value,
                hops,
                seen,
                born,
            ) = struct.unpack_from("<8B3bBHH", blob, index + 24)
            nodes.append(
                dict(
                    id=k,
                    serial=serial[k],
                    texture=skin,
                    ligand=ligand,
                    receptor=receptor,
                    relay=carrier,
                    pulse=pulse,
                    yield_value=value,
                    pressure=strain,
                    depth=hops,
                    born=born,
                    seen=seen,
                )
            )
            for j in range(3):
                source, lock, power, idle, *scores = struct.unpack_from("<4B6b", blob, index + 40 + 10 * j)
                if source:
                    edges.append(
                        dict(
                            source=source,
                            target=k,
                            slot=j + 1,
                            code=lock,
                            strength=power,
                            idle=idle,
                            response=scores,
                        )
                    )
        check(len(nodes) == len(serial) == blob[pos + 16] and len(edges) == blob[pos + 24], "graph size")
        yield dict(
            tick=tick + 1,
            age=age,
            energy_ticks=money,
            yolk_ticks=yolk,
            actor=frame["active"],
            action=frame["act"] - 1,
            born=frame["baby"],
            retired=frame["recycle"],
            built=frame["hook"],
            pruned=frame["trimmed"],
            incident=frame["dropped"],
            source=frame["origin"],
            received_slot=frame["spine"],
            path=frame["height"],
            redirect=bool(frame["redirect"] and frame["act"]),
            preview_reads=frame["reads"],
            nodes=nodes,
            edges=edges,
        )


def replay(exe, tmp, seed, data, export=None, graph=None):
    check(0 <= seed < 16 and len(data) >= 8, "seed or length")
    tag, n = struct.unpack_from("<4sI", data)
    check(tag == b"BMG5" and 0 < n <= 8192 and len(data) == 8 + 28 * n, "bad history")
    path = Path(tmp) / "input.bin"
    out = Path(tmp) / "output.bin"
    path.write_bytes(data)
    if out.exists():
        out.unlink()
    result = subprocess.check_output(
        [str(exe), str(ROOT / "v5.i8"), str(seed), str(path), str(out)], text=True
    )
    blob = out.read_bytes()
    check(len(blob) == n * RECORD, "record count")
    if export:
        with Path(export).open("xb") as f:
            f.write(blob)
    if graph:
        with Path(graph).open("x", encoding="utf-8") as output:
            for frame in graph_frames(blob):
                print(json.dumps(frame, separators=(",", ":")), file=output)
    keys = [
        "actions",
        "mitosis",
        "apoptosis",
        "previews",
        "energy_ticks",
        "cells",
        "connections",
        "snips",
        "retired_edges",
        "edges",
        "received",
        "multihop",
    ]
    summary = dict(zip(keys, map(int, result.split()), strict=True))
    return {**summary, "ticks": n, "sha256": digest_bytes(blob)}


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compiler", default="g++")
    p.add_argument("--trace", type=Path, help="external history in BMG5 format")
    p.add_argument("--seed", type=int, default=0, choices=range(16))
    p.add_argument("--case", type=int, help="replay one packaged history by index")
    p.add_argument("--out", type=Path, help="new binary output file, one case only")
    p.add_argument("--graph", type=Path, help="new JSON Lines graph file, one verified life")
    opt = p.parse_args()
    check(sys.byteorder == "little" and sys.version_info >= (3, 10), "little endian, Python 3.10+ required")
    count = verify()
    with tempfile.TemporaryDirectory(prefix="mg5_") as tmp:
        exe = build(tmp, opt.compiler)
        if opt.trace:
            check(opt.case is None, "--case conflicts with --trace")
            print(
                json.dumps(
                    replay(exe, tmp, opt.seed, opt.trace.read_bytes(), opt.out, opt.graph), sort_keys=True
                )
            )
            return
        samples = json.loads((ROOT / "index.json").read_text())
        traces = zlib.decompress((ROOT / "sensory.z").read_bytes())
        if opt.case is not None:
            check(0 <= opt.case < len(samples), "unknown case")
            samples = [samples[opt.case]]
        check(
            len(samples) == 1 or (opt.out is None and opt.graph is None), "use --case or --trace with --out"
        )
        covered = set()
        totals = dict.fromkeys(
            "ticks actions mitosis apoptosis previews connections snips retired_edges received multihop".split(),
            0,
        )
        for item in samples:
            a, n, seed = item["start"], item["length"], item["seed"]
            result = replay(exe, tmp, seed, traces[a : a + n], opt.out, opt.graph)
            check(result["sha256"] == item["sha256"], "frame/pool mismatch at " + str(a))
            covered.add(seed)
            for k in totals:
                totals[k] += result[k]
        if opt.case is not None:
            print(json.dumps(result, sort_keys=True))
        else:
            check(len(covered) == 16 and len(samples) == 128, "coverage")
            print(
                json.dumps(
                    dict(files=count, cases=len(samples), seeds=len(covered), **totals, differences=0),
                    sort_keys=True,
                )
            )


if __name__ == "__main__":
    run()
