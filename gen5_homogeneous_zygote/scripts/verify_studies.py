"""Verify the public study subset and optionally reconstruct one frozen source set."""

import argparse
import csv
import hashlib
from pathlib import Path
import re

from plot_payback import draw

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "docs" / "studies"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def local(name):
    p = (ROOT / name).resolve()
    require(ROOT in p.parents and p.is_file(), f"Invalid archive member {name}")
    return p


def check_artifacts():
    seen = set()
    with (INDEX / "artifacts.sha256").open(encoding="utf-8") as stream:
        for line in stream:
            expected, name = line.rstrip("\n").split("  ", 1)
            require(name not in seen, f"Duplicate path {name}")
            seen.add(name)
            digest = hashlib.sha256()
            with local(name).open("rb") as f:
                for block in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(block)
            require(expected == digest.hexdigest(), f"Hash mismatch for {name}")
    require(
        (INDEX / "payback.svg").read_text(encoding="utf8") == draw(),
        "Regenerate payback.svg",
    )
    print(f"Checked {len(seen)} public file hashes and the 23-point plot")
    return seen


def check_links(names):
    count = 0
    for name in sorted(names):
        if not name.endswith(".md"):
            continue
        p = local(name)
        for link in re.findall(r"\]\(([^()\n]+)\)", p.read_text(encoding="utf8")):
            if link.startswith(("https://", "http://", "#")):
                continue
            target = (p.parent / link.partition("#")[0]).resolve()
            require(
                ROOT in target.parents and target.exists(),
                f"Missing link in {name}: {link}",
            )
            count += 1
    print(f"Checked {count} relative links in the study notes and reports")


def variants(names):
    with (INDEX / "variants.csv").open(newline="", encoding="utf8") as stream:
        data = list(csv.DictReader(stream))
    groups = {}
    sources = {}
    for r in data:
        p = local(r["source"])
        if p not in sources:
            sources[p] = hashlib.sha256(p.read_bytes()).hexdigest()
        require(r["source"] in names and sources[p] == r["sha256"], f"Bad source {p}")
        dest = groups.setdefault((r["phase"], r["variant"]), {})
        name = r["file"]
        require(
            Path(name).name == name == p.name and name not in dest,
            f"Bad filename {name}",
        )
        dest[name] = p
    require((len(data), len(groups)) == (1475, 124), "Incomplete source inventory")
    print(
        f"Verified {len(data)} materialized file identities in {len(groups)} phase/variant pairs"
    )
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extract",
        metavar=("PHASE", "VARIANT", "NEW_DIRECTORY"),
        nargs=3,
        help="Copy only files from the selected build manifest to a new directory",
    )
    args = parser.parse_args()
    names = check_artifacts()
    check_links(names)
    groups = variants(names)
    if args.extract:
        phase, variant, folder = args.extract
        if (phase, variant) not in groups:
            parser.error("See docs/studies/variants.csv for exact case-sensitive names")
        dest = Path(folder)
        dest.mkdir(exist_ok=False)
        for name, src in groups[phase, variant].items():
            with (dest / name).open("xb") as stream:
                stream.write(src.read_bytes())
        print(f"Extracted {phase}/{variant} to {dest}")


if __name__ == "__main__":
    main()
