"""Walk C++ source ASTs via the C interface of libclang. All SDK paths are read-only."""
from pathlib import Path
import os, tempfile, re, ctypes as t, ctypes.util, json, ast, shutil
from pin import SRC
I=t.c_int; V=t.c_void_p; U=t.c_uint; C=t.c_char_p


class Cursor(t.Structure):
    _fields_=[("kind",U),("xdata",I),("data",V*3)]


class Str(t.Structure):
    _fields_=[("data",V),("private",U)]


class Loc(t.Structure):
    _fields_=[("data",V*2),("n",U)]


def library():
    paths=[os.environ.get('LIBCLANG_PATH'),t.util.find_library('clang')]
    paths+=sorted((Path.home()/"miniforge3/envs").glob("*/lib/libclang.so*"),reverse=True)
    paths+=sorted((Path.home()/'miniforge3/pkgs').glob('libclang*/lib/libclang.so*'),reverse=True)
    paths+=sorted(Path("/usr/lib").glob("llvm-*/lib/libclang.so*"),reverse=True)
    for name in paths:
        if not name: continue
        try:return t.CDLL(str(name))
        except OSError:pass
    raise RuntimeError("Please point LIBCLANG_PATH to libclang.so")


def inspect(legacy):
    split=1
    kernel="legacy.hpp" if legacy else "kernel.hpp"
    dll=library()
    visit=t.CFUNCTYPE(U,Cursor,Cursor,V)
    def bind(name,res,*args):
        fn=getattr(dll,'clang_'+name)
        fn.restype=res;fn.argtypes=args
        return fn
    index=bind("createIndex",V,I,I)(0,0)
    parse=bind("parseTranslationUnit",V,V,C,t.POINTER(C),I,V,U,U)
    spelling=bind("getCursorSpelling",Str,Cursor)
    cstr=bind("getCString",C,Str)
    free=bind("disposeString",None,Str)
    kind_name=bind("getCursorKindSpelling",Str,U)
    root=bind("getTranslationUnitCursor",Cursor,V)
    walk=bind("visitChildren",U,Cursor,visit,V)
    def text(obj):
        val=(cstr(obj) or b"").decode("utf8","replace")
        free(obj)
        return val
    source=bind("getCursorLocation",Loc,Cursor)
    expansion=bind("getExpansionLocation",None,Loc,t.POINTER(V),t.POINTER(U),t.POINTER(U),t.POINTER(U))
    filename=bind("getFileName",Str,V)
    forbidden=set("fiber tone assimilation backward grad optimizer optim qpos qvel ctrl cfrc_ext site_xpos xpos xmat mj_step mjData mjModel success damaged progress_metric is_fragile body_mode mode label role phase task stage latch hidden Scene Patch Matter Animal Group fpos walls see sense motion kind judge reward seed_id seed_value domain classid genotype_id pass ds da wirecode round lap switch_rate trial flash soft hard acid angle reset movepos truth target hinge torque stiffness friction peak WorldModel DreamPlanner u_hold h_slow h_fast".split())
    forbidden.update("stress last relief approach muscle_flicker Junction Crossing regraft impulse cable routing flow_rate shaft valve age id_stage pressure_target".split())
    fields={}; functions={}; reads=[]
    results={}
    with tempfile.TemporaryDirectory() as folder:
        unit=Path(folder)/"online.cc"
        unit.write_text('#include "match.hpp"\n\n')
        args=[b'-std=c++17',f'-DLEGACY={legacy}'.encode(),("-I"+str(SRC)).encode(),b'-I/usr/lib/gcc/x86_64-linux-gnu/13/include']
        tu=parse(index,str(unit).encode(),(C*len(args))(*args),len(args),None,0,0)
        assert tu
        issues=[]
        for k in range(bind("getNumDiagnostics",U,V)(tu)):
            diag=bind("getDiagnostic",V,V,U)(tu,k)
            if bind("getDiagnosticSeverity",I,V)(diag)>=3:
                issues.append(text(bind("getDiagnosticSpelling",Str,V)(diag)))
            bind("disposeDiagnostic",None,V)(diag)
        assert not issues,issues
        class Range(t.Structure):
            _fields_=[("data",V*2),("begin",U),("end",U)]
        extent=bind("getCursorExtent",Range,Cursor)
        start=bind("getRangeStart",Loc,Range)
        end=bind("getRangeEnd",Loc,Range)
        checked={'tidal2d.hpp',kernel,'body.hpp','match.hpp','base.hpp'}
        source_bytes={SRC/f:(SRC/f).read_bytes() for f in checked}
        def code_offset(location):
            val=U()
            expansion(location,None,None,None,t.byref(val))
            return val.value
        def bytes_here(node,base):
            span=extent(node)
            return source_bytes[base][code_offset(start(span)):code_offset(end(span))].decode()
        def examine(node,parent,_):
            file=V(); expansion(source(node),t.byref(file),None,None,None)
            if not file.value:return 1
            base=Path(text(filename(file)))
            if base not in source_bytes: return 1
            k=text(kind_name(node.kind));s=text(spelling(node))
            entry=results.setdefault(base.name,dict(nodes=0,functions=[],branches=0,violations=[],calls=[]))
            entry["nodes"]+=1
            if k in ("FunctionDecl","CXXMethod","FunctionTemplate","ConversionFunction"):
                entry["functions"].append(s)
            if k in ("IfStmt","SwitchStmt","ConditionalOperator"):
                entry["branches"]+=1
            if k=="CallExpr":entry["calls"].append(s)
            if k=="FieldDecl":
                fields.setdefault(text(spelling(parent)),[]).append((s,bytes_here(node,base).split(",")[-1].strip()))
            if k=="FunctionDecl": functions[s]=bytes_here(node,base)
            if k=="DeclRefExpr" and base.name=="tidal2d.hpp" and s=="u":
                reads.append(code_offset(source(node)))
            if base.name not in ("base.hpp",kernel):return 2
            if k=="VarDecl" and not re.search(r"\b(?:constexpr|const)\b",bytes_here(node,base)) and ("static " in bytes_here(node,base) or text(spelling(parent))=="tide"):
                entry["violations"].append([s,"controller memory"])
            if s in forbidden or k in ("CXXDynamicCastExpr","AsmStmt","CXXReinterpretCastExpr"):
                entry["violations"].append([s,k])
            if k in ("BinaryOperator","ConditionalOperator","IfStmt"):
                b=bytes_here(node,base)
                if re.search(r'\bp\.n\s*(?:>=|==|!=|<=)\s*\d|\bp\.n\s*[<>]\s*(?!1\b)\d|\d+\s*(?:<=?|>=?|==|!=)\s*p\.n\b', b):
                    entry["violations"].append(["literal tissue gate",b])
            if k=="ArraySubscriptExpr":
                code=bytes_here(node,base)
                if re.search(r"\b(?:f\.x|lane|pre|post|copy|aff)\s*\[\s*[0-9]",code):
                    entry["violations"].append(["numbered channel",code])
            return 2
        walk(root(tu),visit(examine),None)
        bind("disposeTranslationUnit",None,V)(tu)
    bind("disposeIndex",None,V)(index)
    assert checked==set(results)
    for name,data in results.items():
        data['calls']=sorted(set(data['calls']))
        data['functions']=sorted(data['functions'])
        assert data["nodes"]>50 and not data["violations"],data
        src=(SRC/name).read_text()
    def names(tag):return [x[0] for x in fields[tag]]
    assert names('Pool')=='z copy rng muscular sensory n divisions deaths bonded pruned created lost frac recycled'.split(),fields['Pool']
    assert names('Cell')==('s alpha carry quad activity dend noise na degree no ca_max last_ca aff out in'+('' if legacy else ' charge axial')+' flow_ema synthesis net refractory'+(' ac bout mus recent pre oscillator' if split else '')).split()
    assert names('Edge')==('src w mu trace rw rm'+(' weight elig rem'+('' if legacy else ' phase_rem'))).split()
    assert names('Motor')==['lane'] and names('Transit')==['sensed','fired']
    assert names('Sense')==['x','noise','quantum']
    src=(SRC/kernel).read_text()
    pool=re.sub(r'\s+','',src.split('struct Pool{')[1].split('};')[0])
    assert pool=='Cellz[CAP];Motorcopy;Urng;intmuscular;Usensory;intn,divisions,deaths,bonded,pruned,created,lost,frac,recycled;'
    assert not re.search(r'\b(?:fiber|tone|assimilation|stress|relief|approach|muscle_flicker|Crossing|Junction|regraft|impulse|Scene|Matter|Animal|u_hold|task|calories|mujoco|AdamW|backward)\b|\bf\.(?:x|noise|quantum)\b',src)
    assert re.findall(r'#include\s+"([^"]+)"',src)==['base.hpp']
    assert set(results[kernel]['functions'])==set('squash receptor used_sites terminal slot aperture attach germ accumulate integrate remove_cell peripheral upkeep weakest strength dock divide_cell develop synchronize exchange tick'.split()+(['appose','sprout','contacts','contract']+([] if legacy else ['resistance','reduce_current']))),results[kernel]
    assert len(reads)==1,reads
    world=(SRC/'tidal2d.hpp').read_text()
    assert world[reads[0]:].startswith('u[i],1,a.mass)')
    assert not re.search(r'(regraft|midlife|\b384\b|T\s*/\s*2|\.copy|\.lane|throat|\bMID\b)',world)
    for name in ('see','uptake','transfer','confine','occlude','tide_step','coast'):
        fragment=functions[name]
        assert not re.search(r'\b(?:mode|env|seed|ecology|load|basis|eps_index)\b|\bj\s*(?:==|!=|>=|<=|<|>)\s*\d|\.b\[\d+',fragment),fragment
    assert 'eps' not in functions['see']
    if not legacy:
        assert 'corr=bound' not in functions['contacts']
        assert functions['integrate'].count('reduce_current(')==2
        assert 'drive[i]+=gain*a' in functions['contacts'] and 'phase_rem' in functions['contacts']
    assert 'pos(a.e-BIRTH)' in functions['finish'] and 'k.cap,Intact' in functions['scalar_match']
    for key in ['afferent','efferent']:
        assert 'step%' in functions[key] and 'stock' not in functions[key]
    for name in ['terminal.hpp','contacts.hpp','conduit.hpp','socket.hpp']:assert not (SRC/name).exists()
    transport=(SRC/'tidal2d.hpp').read_text()
    assert not re.search(r'\b(?:SHELL|ACID|coat|film|wear|depth|germ|Pool|DNA|tick|thrust|regraft|reset)\b',transport)
    assert len(re.findall(r'\bu\b',transport))==2 and 'scale(u[i],1,a.mass)' in transport
    assert set('transfer tide_step uptake occlude confine coast'.split()).issubset(results['tidal2d.hpp']['functions'])
    assert not re.search(r'\b(?:u|motor|drive|policy|clock|T|step|reward|genome)\b',functions['uptake'])
    assert src.count('sprout(')==2 and 'ligand*trace' in functions['accumulate']
    assert '/98304' not in src and 'net+net*ab(net)/128' in functions['integrate']
    assert 'energy_density' in functions['develop'] and 'dynamic' in functions['develop']
    assert 'BUNDLES_BODY=8' in (SRC/'base.hpp').read_text() and 'DNA' not in transport
    return dict(legacy=legacy,nodes={k:d['nodes'] for k,d in results.items()},fields={k:names(k) for k in ('Cell','Edge','Pool','Transit')},motor_reads=len(reads),violations=[])
def audit():return [inspect(0),inspect(1)]
if __name__=='__main__':print(json.dumps(audit(),sort_keys=True))
