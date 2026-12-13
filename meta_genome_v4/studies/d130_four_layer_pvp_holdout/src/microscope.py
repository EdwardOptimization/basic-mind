"""Single-file viewer for already committed BMG4 records, without an environment."""

from pathlib import Path
import sys, base64, hashlib, zlib, json, struct, tempfile, subprocess
from lab import J

HERE = Path(__file__).resolve().parent


def make(out, caption, items):
    encoded = []
    for title, note, payload in items:
        assert 0 < len(payload) <= 8192 * 2296 and len(payload) % 2296 == 0
        encoded.append(
            dict(
                title=title,
                note=note,
                sha=hashlib.sha256(payload).hexdigest(),
                z=base64.b64encode(zlib.compress(payload, 6)).decode("ascii"),
            )
        )
    model = json.dumps(
        dict(caption=caption, items=encoded), ensure_ascii=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    text = (
        (HERE / "microscope.html")
        .read_text()
        .replace("/*FIELDS*/", json.dumps(J))
        .replace("/*EXAMPLES*/", model)
    )
    with Path(out).open("x") as stream:
        stream.write(text)


def sample_compiled(root, out):
    package = root / "observer"
    cases = json.loads((package / "index.json").read_text())
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        cmd = [
            "g++",
            "-std=c++17",
            "-O3",
            "-pedantic-errors",
            str(package / "shadow.cc"),
            "-o",
            str(tmp / "shadow"),
        ]
        subprocess.run(cmd, check=True)
        data = zlib.decompress((package / "sensory.z").read_bytes())

        def examples():
            for i in [6, 2, 7, 3, 4, 0, 5, 1] + [s * 8 + 6 for s in range(1, 16)]:
                item = cases[i]
                at = item["start"]
                trace = tmp / "in.bin"
                trace.write_bytes(data[at : at + item["length"]])
                target = tmp / f"{i}.bin"
                subprocess.run(
                    [str(tmp / "shadow"), str(package / "v4.i8"), str(item["seed"]), str(trace), str(target)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
                b = target.read_bytes()
                assert hashlib.sha256(b).hexdigest() == item["sha256"]
                lab = "单机" if item["party"] == 1 else "四人"
                yield (
                    f"{lab} · 簇 {item['seed']:02d} · 样例 #{i}",
                    f"世界 {item['world']}　座位 {item['seat']}",
                    b,
                )

        make(
            out,
            "开发检查原记录。默认定位到本生第一次预演改选，若无则定位到第一次分裂或首拍。选择圆点查看同一时刻的局部账本。",
            examples(),
        )


if __name__ == "__main__":
    sample_compiled(*map(Path, sys.argv[1:]))
