"""Read-only workspace snapshot. No upstream Python imports."""
import hashlib, json, re, stat, subprocess, sys
from pathlib import Path
SRC = Path(__file__).resolve().parent
ROOT = SRC.parents[1]
OUT = ROOT / "results/homogeneous_zygote_v5/phase11a"
DOC = ROOT / "docs/V5_PHASE11A_HANDOFF.md"
HEAD = "10e7cd8ae691693b49218733b29a423194ac55a3"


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
    out["quarantine"]="No filesystem traversal in either external assay"
    out["conjecture"]=record(ROOT/"docs/minimal_digital_genome/CONJECTURE.zh-CN.md")
    manifest=OUT.parent/"phase9a"/"SHA256SUMS"
    assert record(manifest)=="6182e61f6f44263db5aa6b0856679aab6fcfa941743317b99611558de2b51145"
    rows=manifest.read_text().splitlines()
    for row in rows:
        h,name=row.split(maxsplit=1)
        assert record(ROOT/name)==h,name
    out["phase9a"]=dict(checked=len(rows),manifest=record(manifest))
    prev2=OUT.parent/"phase8b2"
    old2=(prev2/"SHA256SUMS").read_text().splitlines()
    assert len(old2)==105
    for line in old2:
        want,name=line.split(maxsplit=1)
        assert record(ROOT/name)==want,name
    out['phase8b2']=dict(checked=len(old2),manifest=record(prev2/'SHA256SUMS'))
    prev3=OUT.parent/"phase8b3"
    old3=(prev3/"SHA256SUMS").read_text().splitlines()
    assert len(old3)==85
    for line in old3:
        want,name=line.split(maxsplit=1)
        assert record(ROOT/name)==want,name
    out['phase8b3']=dict(checked=len(old3),manifest=record(prev3/'SHA256SUMS'))
    prev4=OUT.parent/'phase8b4'
    old4=(prev4/'SHA256SUMS').read_text().splitlines()
    assert len(old4)==94
    for line in old4:
        want,name=line.split(maxsplit=1)
        assert record(ROOT/name)==want,name
    out['phase8b4']=dict(checked=len(old4),manifest=record(prev4/'SHA256SUMS'))
    prev5=OUT.parent/'phase8b5'
    old5=(prev5/'SHA256SUMS').read_text().splitlines()
    assert len(old5)==97
    for line in old5:
        want,name=line.split(maxsplit=1)
        assert record(ROOT/name)==want,name
    out['phase8b5']=dict(checked=len(old5),manifest=record(prev5/'SHA256SUMS'))
    prev6=OUT.parent/'phase8b6'
    old6=(prev6/'SHA256SUMS').read_text().splitlines()
    assert len(old6)==105
    for line in old6:
        want,name=line.split(maxsplit=1)
        assert record(ROOT/name)==want,name
    out['phase8b6']=dict(checked=len(old6),manifest=record(prev6/'SHA256SUMS'))
    prev7=OUT.parent/"phase8b7"
    old7=(prev7/"SHA256SUMS").read_text().splitlines()
    assert len(old7)==108
    for line in old7:
        want,name=line.split(maxsplit=1)
        assert record(ROOT/name)==want,name
    out["phase8b7"]=dict(checked=len(old7),manifest=record(prev7/"SHA256SUMS"))
    oldrun=OUT.parent/"phase8b8"
    lines=(oldrun/'SHA256SUMS').read_text().splitlines()
    assert len(lines)==116
    for line in lines:
        want,name=line.split(maxsplit=1)
        assert record(ROOT/name)==want,name
    out['phase8b8']=dict(checked=len(lines),manifest=record(oldrun/'SHA256SUMS'))
    history9=OUT.parent/'phase8b9'
    lines=(history9/'SHA256SUMS').read_text().splitlines()
    assert len(lines)==135
    for line in lines:
        want,name=line.split(maxsplit=1)
        assert record(ROOT/name)==want,name
    out['phase8b9']=dict(checked=len(lines),manifest=record(history9/'SHA256SUMS'))
    hist10=OUT.parent/'phase8b10'
    items=(hist10/'SHA256SUMS').read_text().splitlines()
    assert len(items)==124
    for row in items:
        checksum,file=row.split(maxsplit=1)
        assert record(ROOT/file)==checksum
    out['phase8b10']=dict(checked=len(items),manifest=record(hist10/'SHA256SUMS'))
    for folder in [hist10,SRC.parent/'phase8b10',history9,SRC.parent/'phase8b9',oldrun,SRC.parent/'phase8b8',prev7,SRC.parent/'phase8b7',prev6,SRC.parent/'phase8b6',prev5,SRC.parent/'phase8b5',prev2,prev3,prev4,SRC.parent/'phase8b2',SRC.parent/'phase8b3',SRC.parent/'phase8b4']:
        assert all(not x.stat().st_mode & 0o222 for x in [folder,*folder.rglob('*')])
    hist11=OUT.parent/'phase8b11'
    items=(hist11/'SHA256SUMS').read_text().splitlines()
    assert len(items)==135
    for row in items:
        h,name=row.split(maxsplit=1)
        assert record(ROOT/name)==h,name
    out['phase8b11']=dict(checked=len(items),manifest=record(hist11/'SHA256SUMS'))
    for family in (hist11,SRC.parent/'phase8b11'):
        assert all(not x.stat().st_mode&0o222 for x in [family,*family.rglob("*")])
        for x in sorted(family.rglob('*')):
            if x.is_file():record(x)
    hist12=OUT.parent/'phase8b12'
    items=(hist12/'SHA256SUMS').read_text().splitlines()
    assert len(items)==139
    for row in items:
        h,name=row.split(maxsplit=1)
        assert record(ROOT/name)==h,name
    out["phase8b12"]=dict(checked=len(items),manifest=record(hist12/"SHA256SUMS"))
    for family in (hist12,SRC.parent/'phase8b12'):
        assert all(not x.stat().st_mode&0o222 for x in [family,*family.rglob("*")])
        for x in sorted(family.rglob('*')):
            if x.is_file():record(x)
    s8c=OUT.parent/'phase8c'
    manifest=s8c/'SHA256SUMS'
    assert record(manifest)=='9b34cbb497f2e0734d58a39d6632d35c20ed0f4a7cbdc958631eca2e7e21a6a1'
    rows=manifest.read_text().splitlines()
    assert len(rows)==116
    for row in rows:
        h,name=row.split(maxsplit=1)
        assert record(ROOT/name)==h,name
    out['phase8c']=dict(checked=len(rows),manifest=record(manifest))
    for folder in (s8c,SRC.parent/'phase8c'):
        for node in [folder,*folder.rglob('*')]:
            assert not node.is_symlink() and not node.stat().st_mode&0o222
            if node.is_file():record(node)
    last = OUT.parent/"phase9b"/"SHA256SUMS"
    assert record(last)=="c8b8f5f9bd666c435adebe14eb24adf2f1230c34d3ef97f3c0659605014d505b"
    rows = last.read_text().splitlines()
    assert len(rows)==112
    for row in rows:
        h,name=row.split(maxsplit=1)
        assert record(ROOT/name)==h,name
    out["phase9b"]=dict(checked=len(rows),manifest=record(last))
    last=OUT.parent/"phase9c"/"SHA256SUMS"
    assert record(last)=="98bdc1c4c51369ee1fecd3b4b1a6558e322a1256a05e07b55b68788c60251bc2"
    rows=last.read_text().splitlines()
    for row in rows:
        h,name=row.split(maxsplit=1)
        assert record(ROOT/name)==h,name
    out["phase9c"]=dict(checked=len(rows),manifest=record(last))
    last=OUT.parent/"phase10a"/"SHA256SUMS"
    assert record(last)=="af01732850ffb3817bdd9c51d34611277a8e80866f3a20e9c0521b18ad96f703"
    rows=last.read_text().splitlines()
    assert len(rows)==92
    for row in rows:
        h,name=row.split(maxsplit=1)
        assert record(ROOT/name)==h,name
    out["phase10a"]=dict(checked=len(rows),manifest=record(last))
    last=OUT.parent/"phase10b"/"SHA256SUMS"
    assert record(last)=="ba66250138473af5b1d0a72baf8689046dae7012def62112ea4f5d7b0430bd2c"
    rows=last.read_text().splitlines()
    assert len(rows)==101
    for row in rows:
        h,name=row.split(maxsplit=1)
        assert record(ROOT/name)==h,name
    out["phase10b"]=dict(checked=len(rows),manifest=record(last))
    last=OUT.parent/"phase10c"/"SHA256SUMS"
    assert record(last)=="9db00a4fccce89200871ce9de23df43c89dc5f582a9d467bec1614aacf7afc42"
    rows=last.read_text().splitlines()
    for row in rows:
        h,name=row.split(maxsplit=1)
        assert record(ROOT/name)==h,name
    out["phase10c"]=dict(checked=len(rows),manifest=record(last))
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
