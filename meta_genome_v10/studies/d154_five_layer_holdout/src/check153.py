"""Independent negative tests for portable replay, no simulator required."""

from pathlib import Path
import sys, subprocess, json, zlib, tempfile, struct, hashlib


def check(obs, stream="dev.z", n=64):
    obs = Path(obs).resolve()
    source = obs / stream
    blob = zlib.decompress(source.read_bytes())
    assert blob[:5] == b"M10S\x01" and struct.unpack_from("<I", blob, 5)[0] == n
    assert len((obs / "v10.i8").read_bytes()) == 1920
    versions = {}
    with tempfile.TemporaryDirectory() as name:
        raw = bytearray(blob)
        assert len(raw) >= 69
        for case, index in [
            ("modified digest", 17),
            ("modified input coin", 53),
            ("invalid termination", 65),
        ]:
            x = raw.copy()
            x[index] ^= 2
            path = Path(name) / "counterexample.z"
            path.write_bytes(zlib.compress(x, 1))
            r = subprocess.run(
                [sys.executable, "-IB", str(obs / "mg10_shadow.py"), str(path)],
                capture_output=True,
                text=True,
            )
            assert r.returncode and (
                "mismatch" in r.stderr if index != 65 else "RuntimeError" in r.stderr
            ), r.stderr
            versions[case] = r.stderr.strip().splitlines()[-1]
        for case, trial in [
            ("wrong format", b"M10x" + blob[4:]),
            ("trailing byte", blob + b"\0"),
            ("incomplete last stream", blob[:-1]),
        ]:
            path.write_bytes(zlib.compress(trial, 1))
            r = subprocess.run(
                [sys.executable, "-IB", str(obs / "mg10_shadow.py"), str(path)],
                capture_output=True,
                text=True,
            )
            assert r.returncode and "ValueError" in r.stderr, r.stderr
            versions[case] = r.stderr.strip().splitlines()[-1]
        for case, corrupted in [
            ("truncated compressed input", source.read_bytes()[:-4]),
            (
                "concatenated compressed inputs",
                source.read_bytes() + source.read_bytes(),
            ),
        ]:
            path.write_bytes(corrupted)
            r = subprocess.run(
                [sys.executable, "-IB", str(obs / "mg10_shadow.py"), str(path)],
                capture_output=True,
                text=True,
            )
            assert r.returncode and "ValueError" in r.stderr
            versions[case] = r.stderr.strip().splitlines()[-1]
    return dict(input=hashlib.sha256(blob).hexdigest(), negative=versions)


if __name__ == "__main__":
    print(json.dumps(check(sys.argv[1]), indent=2))
