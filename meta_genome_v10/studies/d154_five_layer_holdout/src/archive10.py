"""Hash directory contents independently of activity timestamps. Never relax modes or write to prior archives."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
import argparse, os, re, hashlib


def file_hash(file):
    with file.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def entries(root):
    todo = []
    for dirpath, dirs, files in os.walk(root):
        for name in [*dirs, *files]:
            p = Path(dirpath) / name
            if p.is_symlink() or not (p.is_file() or p.is_dir()):
                raise ValueError(("not an ordinary archived file", p))
        for name in files:
            p = Path(dirpath) / name
            rel = "./" + p.relative_to(root).as_posix()
            if rel == "./SHA256SUMS":
                continue
            if any(t in rel for t in ("\\", "\r", "\n")):
                raise ValueError(("unportable checksum name", rel))
            todo.append((p, rel))
    return sorted(todo, key=lambda pair: os.fsencode(pair[1]))


def collect(root, workers=4):
    todo = entries(root)
    if not todo:
        raise ValueError("empty archive")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = pool.map(file_hash, (file for file, key in todo))
        return "".join(
            f"{h}  {key}\n" for (_, key), h in zip(todo, results, strict=True)
        ).encode()


def verify(root, mode, workers):
    dest = root / "SHA256SUMS"
    if mode == "readonly":
        paths = [root, *root.rglob("*")]
        bad = [str(p) for p in paths if p.stat().st_mode & 0o222]
        if bad:
            raise ValueError(("writable", bad[:10]))
    if mode == "create":
        payload = collect(root, workers)
        with dest.open("xb") as h:
            h.write(payload)
        print(
            "created",
            len(payload.splitlines()),
            len(payload),
            file_hash(dest),
            flush=True,
        )
        return
    expected = dest.read_bytes()
    current = collect(root, workers)
    if current != expected:
        changes = sorted(set(current.splitlines()) ^ set(expected.splitlines()))
        raise ValueError(("file set or checksum", len(changes), changes[:8]))
    print(
        "verified",
        root.name,
        len(current.splitlines()),
        file_hash(dest),
        mode,
        flush=True,
    )


class Reference(HTMLParser):
    def __init__(self):
        super().__init__()
        self.href = []

    def handle_starttag(self, tag, attrs):
        if tag in {"a", "img", "link", "script", "source"}:
            pairs = dict(attrs)
            for key in ["href", "src"]:
                if key in pairs and pairs[key]:
                    self.href.append(pairs[key])


def links(root):
    files = 0
    refs = 0
    issues = []
    for item, name in entries(root):
        if item.suffix.lower() not in (".md", ".html"):
            continue
        if any(
            k in name.split("/")
            for k in ("src", "src2", "analysis_tools", "probe_src", "witness_fix")
        ):
            continue
        files += 1
        doc = item.read_text()
        if item.suffix.lower() == ".md":
            refs_here = re.findall(r"\[[^\]\n]*\]\(([^)\n]+)\)", doc)
        else:
            obj = Reference()
            obj.feed(doc)
            refs_here = obj.href
        for target in refs_here:
            t = target.split("#")[0]
            if not t or t.startswith(("data:", "https://", "http://", "blob:")):
                continue
            refs += 1
            # Verbatim historical snapshots keep their original relative references.
            anchor = (
                Path(os.environ["D"])
                if name in ("./PREVIOUS.md", "./NORTH_STAR_SNAPSHOT.md")
                and os.environ.get("D")
                else item.parent
            )
            if t.startswith("/") or not (anchor / t).exists():
                issues.append((name, target))
    print("local references", refs, "documents", files, "unresolved", len(issues))
    if issues:
        raise ValueError(issues[:20])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("action", choices=["links", "create", "verify", "readonly"])
    ap.add_argument("--workers", type=int, default=4, choices=range(1, 31))
    arg = ap.parse_args()
    if arg.action == "links":
        links(arg.root.resolve())
    else:
        verify(arg.root.resolve(), arg.action, arg.workers)
