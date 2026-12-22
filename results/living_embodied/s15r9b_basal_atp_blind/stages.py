import runtime
from pathlib import Path
import json,sys
import integrity as p
import design as d
assert __debug__ and Path.cwd()==p.root
copies='brain.hpp life.hpp world.hpp native.cpp tests.cpp build.sh gpu_engine.py warp_brain.py streams.py atlas.py runtime.py reference.hpp raw/quad.xml raw/crawler.xml'.split()
upstream=copies+['LOCK.md','LOCK.initial.md','gates.py','pipeline.py','analysis.py']
def originals():
    for path in copies:
        assert p.hashfile(path)==p.hashfile(p.parent/path)
    assert p.hashfile('original/gates.py')==p.hashfile(p.parent/'gates.py')
    assert p.hashfile('original/tests.cpp')==p.hashfile('tests.cpp')
    assert json.loads(Path('original/source_hashes.json').read_text())=={k:p.hashfile(p.parent/k) for k in upstream}
def lock():
    assert not Path('raw/hex12.xml').exists()
    p.genes(write=True)
    p.dump('original/source_hashes.json',{k:p.hashfile(p.parent/k) for k in upstream})
    originals()
    p.dump('raw/family.json',d.tests)
    p.dump('raw/lock.json',dict(utc=p.utc(),fp32=p.digests,groups=d.groups,flags=d.flags,seeds=d.seeds,
                               arenas=d.arenas,windows=d.windows))
    p.seal('sources',copies+['original/gates.py','original/tests.cpp','original/source_hashes.json',
                      'integrity.py','stages.py','design.py','gates.py','exam.py','inference.py'])
    p.seal('frozen',['sources.sha256','LOCK.initial.md','original/LOCK.md','raw/lock.json','raw/family.json']+
                    [f'raw/arm{a}.{s}' for a in 'ABC' for s in ('npz','f32')])
def champion(replay=False):
    p.check('sources','frozen')
    originals()
    if not replay:assert not Path('raw/hex12.xml').exists()
    import gates
    start=p.utc()
    g=gates.gates()
    if not replay:
        p.dump('raw/champion.json',dict(start=start,finish=p.utc(),gate=g))
    assert g['passed'] and not g['failures'] and list(g['arms'])==list('ABC'),g['failures']
    for a,v in g['arms'].items():
        assert len(v['parity'])==6 and len(v['scaling'])==30 and v['blind_ticks']==690
        print(a,{k:max(r[k] for r in v['parity'].values()) for k in ['action','ATP_total','ATP_active']},flush=True)
    if replay:
        assert g==json.loads(Path('raw/champion.json').read_text())['gate']
    else:p.seal('champion',['frozen.sha256','raw/champion.json'])
def unlock():
    p.check('sources','frozen','champion')
    originals()
    p.genes()
    gate=json.loads(Path('raw/champion.json').read_text())['gate']
    assert gate['passed'] and not gate['failures'] and list(gate['arms'])==list('ABC') and gate['ticks']==256
    src=p.root.parent/'s15r8_purehebb_nobetafloor/raw/hex12.xml'
    dest=Path('raw/hex12.xml')
    assert not dest.exists()
    start=p.utc()
    with dest.open('xb') as f:f.write(src.read_bytes())
    assert p.hashfile(src)==p.hashfile(dest)
    p.dump('raw/stage2.json',dict(start=start,finish=p.utc(),source=str(src),sha256=p.hashfile(dest)))
    p.seal('stage2',['champion.sha256','raw/hex12.xml','raw/stage2.json'])
if __name__=='__main__':
    {'lock':lock,'champion':champion,'unlock':unlock,'recheck':lambda:champion(True)}[sys.argv[1]]()
