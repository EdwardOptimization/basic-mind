from pathlib import Path
import hashlib


def fileset():
    return sorted(
        str(f)
        for f in Path(".").rglob("*")
        if f.is_file()
        and f.parts[0]
        not in [
            "torchinductor_quyaonan",
            ".mpl",
            "__pycache__",
            "checksums.sha256",
            "preview.png",
        ]
    )


if __name__ == "__main__":
    Path("checksums.sha256").write_text(
        "".join(
            hashlib.sha256(Path(f).read_bytes()).hexdigest() + "  " + f + "\n"
            for f in fileset()
        )
    )
