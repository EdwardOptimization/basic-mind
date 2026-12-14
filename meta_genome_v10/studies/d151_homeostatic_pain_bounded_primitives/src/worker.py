"""Single worker, no lease or supervision privileges."""

import os, sys, json, subprocess, hashlib, tarfile, traceback, time
from pathlib import Path


def run_once(job):
    root = Path("/content") / job
    root.mkdir(exist_ok=False)
    with tarfile.open(str(root) + ".tgz") as f:
        f.extractall(root, filter="data")
    output = root / "out"
    output.mkdir()
    request = json.loads((root / "request.json").read_text())
    assert request["script"] in [
        "probe151.py",
        "evolve152.py",
        "grid153.py",
        "final154.py",
    ]
    subprocess.run(["sha256sum", "-c", "--quiet", "input.sha256"], cwd=root, check=True)
    n = min(os.cpu_count() or 2, 12)
    env = dict(
        os.environ,
        OMP_NUM_THREADS=str(n),
        OMP_THREAD_LIMIT=str(n),
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONPATH="",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_DYNAMIC="FALSE",
    )
    with (output / "worker.log").open("x") as log:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-B",
                "src/" + request["script"],
                str(root),
                "request.json",
                "out",
            ],
            cwd=root,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
        )
        print("V10_WORKER", job, time.time(), flush=True)
        while True:
            try:
                code = proc.wait(timeout=20)
                break
            except subprocess.TimeoutExpired:
                print(
                    "progress",
                    job,
                    (output / "worker.log").read_text()[-260:],
                    flush=True,
                )
    if code:
        print((output / "worker.log").read_text()[-3600:], flush=True)
    (output / "return.txt").write_text(str(code) + "\n")
    filename = str(root) + "_out.tgz"
    with tarfile.open(filename, "w:gz", compresslevel=1) as f:
        for item in sorted(output.rglob("*")):
            if item.is_file() and item.suffix not in (".so", ".o", ".a", ".cubin"):
                f.add(item, arcname=str(item.relative_to(output)))
    h = hashlib.sha256()
    with open(filename, "rb") as f:
        for i, part in enumerate(iter(lambda: f.read(16 * 2**20), b"")):
            name = filename + f".{i:04d}"
            with open(name, "xb") as target:
                target.write(part)
            h.update(part)
            print("V10_PART", f"{i:04d}", hashlib.sha256(part).hexdigest(), flush=True)
    print("V10_OUTPUT", h.hexdigest(), code, flush=True)


run_once(JOB)
