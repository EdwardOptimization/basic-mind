import importlib.util,subprocess
from pathlib import Path
from pin import SRC
MJ=Path(importlib.util.find_spec("mujoco").origin).parent
LIB=MJ/"libmujoco.so.4.0.0"
FLAGS=["-std=c++17","-O3","-ffp-contract=off","-fno-fast-math","-fopenmp","-Wall","-Wextra","-Wno-deprecated-declarations","-Wno-missing-field-initializers"]
def build(tag,tmp,san=False):
    exe=Path(tmp)/tag
    args=["g++",*FLAGS]
    if san: args+=["-O1","-g","-no-pie","-fno-omit-frame-pointer","-fsanitize=address,undefined","-fno-sanitize-recover=all"]
    args += [str(SRC/(tag+".cpp"))]
    if tag=="examine":
        args += ["-I"+str(MJ/"include"),"-Wl,-rpath,"+str(MJ),str(LIB),"-lcrypto"]
    subprocess.run(args+["-o",str(exe)],check=True)
    return exe
if __name__=='__main__':
    import sys
    build(*sys.argv[1:])
