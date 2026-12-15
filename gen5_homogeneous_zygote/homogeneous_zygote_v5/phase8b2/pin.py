"""Read-only workspace snapshot. No upstream Python imports."""
import hashlib, json, re, stat, subprocess, sys
from pathlib import Path
SRC = Path(__file__).resolve().parent
ROOT = SRC.parents[1]
OUT = ROOT / "results/homogeneous_zygote_v5/phase8b2"
DOC = ROOT / "docs/V5_PHASE8B2_HANDOFF.md"
HEAD = "d6877a7242db3c76de4208c81eaed63fedf76141"


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(p, obj, exclusive=False):
    with open(p, "x" if exclusive else "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def snapshot():
    pub = ROOT / "release/basic-mind"
    def git(*args):
        return subprocess.check_output(["git", "--no-optional-locks", "-C", pub, *args], text=True).strip()
    head = git("rev-parse", "HEAD")
    assert head == HEAD
    out = dict(public=dict(head=head, tree=git("rev-parse", "HEAD^{tree}"),
                          status=git("status", "--porcelain", "--untracked-files=no")),
               north_star=sha(ROOT / "docs/NORTH_STAR_V2_DIGITAL_GENOME.md"))
    assert not out["public"]["status"]
    contents = {}
    def key(p):
        return str(p.relative_to(ROOT))
    def record(p):
        if key(p) not in contents:
            contents[key(p)] = sha(p)
        return contents[key(p)]
    fast = Path("fast_track/embodied_cell_evolution")
    cmg = [ROOT/fast/f"development/cmg{i}" for i in range(1,11)]
    v4 = "native_embodied_brain_v4"
    for folder in cmg + [ROOT/v4, ROOT/"results"/v4]:
        assert folder.is_dir()
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                record(p)
    checked = {}
    for p in sorted((ROOT/"results"/v4).glob("*/SHA256SUMS")):
        lines = p.read_text().splitlines()
        for line in lines:
            digest, path = line.split(maxsplit=1)
            assert record(ROOT/path) == digest, path
        checked[p.parent.name] = len(lines)
    assert checked == dict(phase7d=102, phase7d2=231, phase7d3=298, phase7d4=378, phase8a=551)
    out["v4_verified"] = checked
    prev = OUT.parent/"phase8b"
    archive = prev/"SHA256SUMS"
    old = archive.read_text().splitlines()
    assert len(old)==99
    for line in old:
        want,name = line.split(maxsplit=1)
        assert record(ROOT/name)==want,name
    out["phase8b"]=dict(checked=len(old),manifest=record(archive))
    for folder in (prev,SRC.parent/"phase8b"):
        for p in sorted(folder.rglob("*")):
            assert not p.stat().st_mode & 0o222
            if p.is_file(): record(p)
    out["sha256"] = contents
    # Historical large tapes: manifest fingerprints plus a full recursive stat index.
    hist = {}
    seq = set()
    for folder in sorted((ROOT/"results"/fast).glob("development_d*")):
        day = int(re.match(r"development_d(\d+)", folder.name)[1])
        if day > 194:
            continue
        seq.add(day)
        h = hashlib.sha256()
        man = folder/"SHA256SUMS"
        count = 0
        for p in sorted(folder.rglob("*")):
            st = p.lstat()
            h.update(f"{key(p)}\0{st.st_mode}\0{st.st_mtime_ns}\0{st.st_size}\n".encode())
            if stat.S_ISREG(st.st_mode):
                count += 1
                if not man.exists():
                    record(p)
        hist[folder.name] = dict(entries=count, stat=h.hexdigest(), mode=oct(folder.stat().st_mode & 511),
                                 manifest=sha(man) if man.is_file() else None)
    assert seq == set(range(1,195)), sorted(set(range(1,195))-seq)
    out["archive"] = hist
    return out


if __name__ == "__main__":
    label, = sys.argv[1:]
    assert label in ("before","after")
    state = snapshot()
    if label == "after":
        assert state == json.loads((OUT/"upstream.before.json").read_text())
    dump(OUT/f"upstream.{label}.json", state, True)
    print(state["public"], state["v4_verified"], len(state["sha256"]), len(state["archive"]))
