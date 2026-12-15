"""Portable C++17 contact replay. Python standard library only. No terrain or simulator imports."""

from pathlib import Path
import sys, os, hashlib, struct, time, json, tempfile, zlib, ctypes as ct, subprocess

HERE = Path(__file__).resolve().parent
GENE = 160


def replay(path):
    dec = zlib.decompressobj()
    raw = dec.decompress(Path(path).read_bytes())
    if not dec.eof or dec.unused_data or len(raw) < 9:
        raise ValueError("unframed input")
    if not raw.startswith(b"CMXS\1") or sys.byteorder != "little":
        raise ValueError("stream version or byte order")
    count = struct.unpack_from("<I", raw, 5)[0]
    pos = 9
    genes = (HERE / "c10.i8").read_bytes()
    if len(genes) != 16 * GENE:
        raise ValueError("gene size")
    full = hashlib.sha256()
    coverage = set()
    sizes = 0
    with tempfile.TemporaryDirectory() as tmp:
        so = str(Path(tmp) / "observer.so")
        subprocess.run(
            [
                os.environ.get("CXX", "g++"),
                "-std=c++17",
                "-O2",
                "-fPIC",
                "-shared",
                str(HERE / "shadow.cc"),
                "-o",
                so,
            ],
            check=True,
        )
        fn = ct.CDLL(so).shadow
        fn.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_int, ct.c_void_p, ct.c_void_p]
        fn.restype = ct.c_int
        for q in range(count):
            if pos + 40 > len(raw):
                raise ValueError("incomplete record header")
            c, panel, number, n = struct.unpack_from("<BBHI", raw, pos)
            pos += 8
            expected = raw[pos : pos + 32]
            pos += 32
            obs = raw[pos : pos + 64 * n]
            pos += 64 * n
            if n < 1 or n >= 65535 or len(obs) != n * 64 or c >= 16:
                raise ValueError("record")
            fields = ct.create_string_buffer(n * 576)
            pools = ct.create_string_buffer(n * 2044)
            error = fn(genes[c * GENE : (c + 1) * GENE], obs, n, fields, pools)
            if error:
                raise RuntimeError((q, c, panel, number, error))
            h = hashlib.sha256(fields)
            h.update(pools)
            if h.digest() != expected:
                raise ValueError(("mismatch", q, c, panel, number))
            coverage.add((c, panel, number))
            sizes += n
            full.update(expected)
            del pools, fields
    if not count or len(coverage) != count or pos != len(raw):
        raise ValueError("coverage")
    return dict(
        streams=count,
        positions=sizes,
        differences=0,
        receipts=full.hexdigest(),
        input=hashlib.sha256(raw).hexdigest(),
    )


if __name__ == "__main__":
    start = time.monotonic()
    result = replay(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "dev.z")
    result["seconds"] = round(time.monotonic() - start, 4)
    print(json.dumps(result, sort_keys=True))
