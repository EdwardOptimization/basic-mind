"""Offline v3 observer. Only Python stdlib and a C++17 compiler are required."""

import ctypes as C
import gzip, hashlib, json, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OFFER = (
    "initial parents active dormant heap after_rent code mask address lead runner motor flags "
    "gate gate2 built evicted woke slept sibling removed_slot_plus_one freed new_parents build_cost "
    "queries borrowed destination confidence hazard expected gain delta "
    "destination2 confidence2 hazard2 expected2 gain2 delta2 after_preview after_motion death require"
).split()
PAID = "slept tickets compressed energy heap active dormant pending death".split()
if len(OFFER) != 42 or len(PAID) != 9 or not __debug__:
    raise RuntimeError("ABI mismatch, execute without -O")


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    book = json.loads((HERE / "manifest.json").read_text())
    if book["body"] != 964 or book["gene"] != 284:
        raise RuntimeError("unexpected layout")
    for filename, h in book["files"].items():
        if checksum(HERE / filename) != h:
            raise ValueError("digest " + filename)
    return book


def build(work):
    if sys.byteorder != "little":
        raise RuntimeError("requires little endian")
    path = Path(work).resolve() / "observer.so"
    if path.exists():
        raise FileExistsError(path)
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-shared",
            "-Wall",
            "-Werror",
            "-Wno-unknown-pragmas",
            str(HERE / "shadow.cc"),
            "-o",
            str(path),
        ],
        check=True,
    )
    lib = C.CDLL(str(path))
    p = C.c_void_p
    j = C.c_int
    for name, res, params in [
        ("init", p, [p]),
        ("release", None, [p]),
        ("reset", None, [p]),
        ("sample", j, [p, p, p]),
        ("accept_outcome", j, [p, j, j, j, p]),
        ("snapshot", j, [p, p]),
    ]:
        f = getattr(lib, name)
        f.argtypes = params
        f.restype = res
    return lib


def check(code):
    if code <= -10:
        raise RuntimeError("two implementations disagree, discard observer", code)
    if code:
        raise ValueError(
            {
                -1: "dead or no request outstanding",
                -2: "outcome missing",
                -3: "contact limit",
                -4: "reading out of range",
                -5: "action mismatch, discard divergent records",
                -6: "invalid receipt phase",
                -7: "outcome range",
                -8: "food cannot follow a zero motion",
            }[code]
        )


def integer(x, a, b):
    if type(x) is not int or x < a or x > b:
        raise ValueError("expected bounded integer")
    return x


def gene(seed=0):
    i = integer(seed, 0, 15)
    return (HERE / "v3_all.bin").read_bytes()[284 * i : 284 * (i + 1)]


class Observer:
    def __init__(self, lib, program):
        if not isinstance(program, bytes) or len(program) != 284:
            raise ValueError("expected 284 B")
        self.lib = lib
        self.handle = self.lib.init(C.c_char_p(program))
        if not self.handle:
            raise ValueError("failed to create body, check signed int8 range")

    @property
    def ptr(self):
        if self.handle is None:
            raise RuntimeError("closed")
        return self.handle

    def reset(self):
        self.lib.reset(self.ptr)

    def close(self):
        if self.handle is not None:
            self.lib.release(self.ptr)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.close()

    def sample(self, raw, tie):
        if len(raw) != 3:
            raise ValueError("expected three simultaneous readings")
        x = (C.c_uint32 * 4)(*[integer(v, 0, 2**24 - 1) for v in raw], integer(tie, 0, 2**32 - 1))
        result = (C.c_int * 42)()
        check(self.lib.sample(self.ptr, x, result))
        return dict(zip(OFFER, result))

    def finish(self, executed, actual):
        receipt = (C.c_int * 9)()
        due = actual is not None
        y = integer(actual, -192, 72) if due else 0
        check(self.lib.accept_outcome(self.ptr, integer(executed, 0, 5), y, int(due), receipt))
        return dict(zip(PAID, receipt))

    def snapshot(self):
        z = (C.c_uint8 * 964)()
        check(self.lib.snapshot(self.ptr, z))
        return bytes(z)


def fails(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError("invalid input accepted")


def replay(lib):
    with gzip.open(HERE / "samples.json.gz", "rt") as f:
        data = json.load(f)
    n = 0
    for i, group in enumerate(data):
        with Observer(lib, gene(i)) as reader:
            for run in group:
                reader.reset()
                for raw, tie, u, y, v in run:
                    n += 1
                    p = reader.sample(raw, tie)
                    if list(p.values()) != u:
                        raise AssertionError((i, n, "proposal", p, u))
                    if p["death"]:
                        assert v is None
                        break
                    ans = reader.finish(p["require"], y)
                    if list(ans.values()) != v:
                        raise AssertionError((i, n, "receipt", ans, v))
    assert len(data) == 16 and all(len(group) == 8 for group in data)
    with Observer(lib, gene()) as reader:
        original = reader.snapshot()
        fails(reader.finish, 0, 0)
        fails(reader.sample, [0, 0, 1 << 24], 0)
        fails(reader.sample, [1, 2], 4)
        fails(reader.sample, [0, 1, 2], -1)
        p = reader.sample([1, 1, 1], 10)
        cmd = p["require"]
        before = reader.snapshot()
        fails(reader.sample, [0, 0, 0], 42)
        fails(reader.finish, cmd, 0)
        fails(reader.finish, (cmd + 2) % 6, None)
        assert reader.snapshot() == before
        reader.finish(cmd, None)
        second = reader.sample([3, 3, 3], 4)["require"]
        fails(reader.finish, second, None)
        fails(reader.finish, second, 73)
        reader.finish(second, 0)
        reader.reset()
        assert reader.snapshot() == original
        fails(Observer, lib, b"0")
        fails(Observer, lib, b"\xff" * 283 + b"\x7f")
    with Observer(lib, bytes(284)) as reader:
        for step in range(1000):
            p = reader.sample([1, 1, 1], step)
            if p["death"]:
                break
            cmd = p["require"]
            if step % 2 and (cmd == 0 or first == 0):
                fails(reader.finish, cmd, 1)
            if not step % 2:
                first = cmd
            reader.finish(cmd, 0 if step % 2 else None)
        assert p["death"] in (1, 2, 3, 4)
        fails(reader.sample, [1, 1, 1], 1)
    return n


def main():
    book = verify()
    assert (
        len((HERE / "v3_all.bin").read_bytes()) == 16 * 284 and gene() == (HERE / "v3_seed0.bin").read_bytes()
    )
    with tempfile.TemporaryDirectory() as temp:
        lib = build(temp)
        n = replay(lib)
    if book["calls"] != n:
        raise RuntimeError("sample count")
    print(
        "PASS 16 programs, 128 histories,", n, "action boundaries, dual state images, misuse and death guards"
    )


if __name__ == "__main__":
    main()
