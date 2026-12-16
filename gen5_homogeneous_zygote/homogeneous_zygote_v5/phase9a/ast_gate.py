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


def audit():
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
    results={}
    with tempfile.TemporaryDirectory() as folder:
        unit=Path(folder)/"online.cc"
        unit.write_text('#include "socket.hpp"\n\n')
        args=[b'-std=c++17',("-I"+str(SRC)).encode(),b'-I/usr/lib/gcc/x86_64-linux-gnu/13/include']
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
        checked={'kernel.hpp','terminal.hpp','contacts.hpp','socket.hpp','base.hpp'}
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
        assert data["nodes"]>100 and not data["violations"],data
        src=(SRC/name).read_text()
        assert set(data["calls"]) <= {"", "receptor","terminal","used_sites","__builtin_popcount","channel","root","sq","Cell", "Edge","Motor","ab","hi","lo","pos","mix","roll","squash","attach","accumulate","bound","normsig","plastic","send","activity_gate","synchronize","exchange","develop","peripheral","upkeep","divide_cell","integrate","remove_cell","operator=","operator[]","Crossing","Junction","innervate","response","route","contract","discharge","thrust","impulse","norm","limit","sample_flux","dot","norm2","operator+","operator-","scale","cardinal","tick","germ","lookup","__builtin_sqrtf","V","Sense"},data['calls']
        assert not re.search(r'(torch|V4_|brain_v4|(?:cmg|phase7)\d|AdamW|CEM|Walsh|u_hold|h_fast|h_slow|backward|\.optim\b|world2d|Scene|mujoco)',src)
        assert not re.search(r'\b(?:fiber|tone|assimilation|scene|cable|food|stimulus|flow_rate|wear|strain|slit|calories|regraft|permute|command_delay|delay_s|delay_a)\b',src,flags=re.I)
        if name=='kernel.hpp':assert not re.search(r'\bf\.(?:noise|x|quantum)\b',src)
        allowed={'kernel.hpp':['terminal.hpp'],'socket.hpp':['contacts.hpp'],'contacts.hpp':['kernel.hpp'],'terminal.hpp':['base.hpp'],'base.hpp':['stdint.h','poisson.inc','poisson.inc']}
        assert re.findall(r'#include\s+["<]([^">]+)[">]',src)==allowed[name]
    assert {'response','innervate','route'}<=set(results['terminal.hpp']['functions'])
    assert {'impulse','contract','discharge'}<=set(results['contacts.hpp']['functions'])
    assert {'germ','tick','develop','receptor','send','integrate','remove_cell'}<=set(results["kernel.hpp"]["functions"])
    for p in SRC.rglob('*.py'):
        for n in ast.walk(ast.parse(p.read_text())):
            if isinstance(n,(ast.Import,ast.ImportFrom)):
                names=[a.name for a in n.names]+[getattr(n,'module','') or '']
                assert not any(re.search(r'brain_v4|torch|fast_track|phase7|phase8a',s) for s in names)
    return results


if __name__=="__main__":
    print(json.dumps(audit(),sort_keys=True,indent=2))
