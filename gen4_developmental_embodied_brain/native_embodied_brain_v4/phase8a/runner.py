"""One launch per arm matrix, exclusive start marker and disjoint atomic shards."""

import argparse
from datetime import datetime, timezone
import json
import multiprocessing as mp
import os
import platform
import time

import mujoco
import numpy as np
import torch
from native_embodied_brain_v4.phase7d4.checkpoint import safe
from .panel import R, MODEL, MODES, FROZEN, START, digest, fingerprint, verify
from .evaluation import Run


def now():
    return datetime.now(timezone.utc).isoformat()


def encode(data):
    return (
        json.dumps(
            data,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            default=lambda x: x.tolist(),
            separators=(",", ":"),
        )
        + "\n"
    ).encode()


def lock(path, data):
    with path.open("xb") as f:
        f.write(encode(data))
    path.chmod(0o444)


def freeze():
    assert not START.exists() and not FROZEN.exists()
    pin = fingerprint()
    blob = safe(MODEL)
    assert not MODEL.stat().st_mode & 0o222
    meta = dict(
        **pin,
        time=now(),
        python=platform.python_version(),
        torch=torch.__version__,
        numpy=np.__version__,
        mujoco=mujoco.__version__,
        gene=blob["gene"].tolist(),
        tensors=Run(blob).check,
    )
    lock(FROZEN, meta)
    print("Locked", digest(FROZEN), meta["tensors"])


def worker_init(folder, protocol):
    global backend, targets, destination
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    backend = Run(safe(MODEL))
    assert backend.check == protocol["tensors"]
    targets = protocol["panel"]["targets"]
    destination = folder


def execute(task):
    key, assignment = task
    data, tape = backend.run(key, assignment, targets)
    dst = destination / key
    tmp = destination / ("." + key)
    tmp.mkdir()
    np.savez_compressed(tmp / "tape.npz", **tape)
    lock(tmp / "metrics.json", data)
    (tmp / "tape.npz").chmod(0o444)
    tmp.rename(dst)
    return key, dict(
        worker=os.getpid(),
        digest=digest(dst / "metrics.json"),
        tape=digest(dst / "tape.npz"),
    )


def launch(mode):
    proto = verify()
    assert not torch.cuda.is_initialized()
    info = dict(
        mode=mode,
        frozen=digest(FROZEN),
        parent=os.getpid(),
        time=now(),
        workers=16,
        threads_per_worker=1,
    )
    if mode == "primary":
        lock(START, info)
    else:
        assert json.loads(START.read_text())["frozen"] == info["frozen"]
        assert (R / MODES[MODES.index(mode) - 1] / "DONE.json").is_file()
    folder = R / mode
    folder.mkdir()
    lock(folder / "START.json", info)
    t = time.monotonic()
    print(now(), mode, "16 CPU workers", info)
    entries = {}
    with mp.get_context("fork").Pool(
        16, initializer=worker_init, initargs=(folder, proto)
    ) as pool:
        jobs = sorted(
            proto["panel"]["jobs"].items(),
            key=lambda pair: (pair[0].startswith("AB"), pair[0]),
        )
        for k, v in pool.imap_unordered(execute, jobs, chunksize=1):
            entries[k] = v
            print(
                now(),
                len(entries),
                "/",
                len(jobs),
                k,
                "sealed",
                round(time.monotonic() - t, 1),
            )
    assert set(entries) == set(proto["panel"]["jobs"])
    assert len({v["worker"] for v in entries.values()}) == 16
    lock(folder / "DONE.json", dict(**info, finish=now(), entries=entries))
    print(now(), "completed", mode)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("freeze", *MODES), required=True)
    mode = parser.parse_args().mode
    assert __debug__ and os.environ.get("CUDA_VISIBLE_DEVICES", "") == ""
    torch.set_num_threads(1)
    if mode == "freeze":
        freeze()
    else:
        launch(mode)


if __name__ == "__main__":
    main()
