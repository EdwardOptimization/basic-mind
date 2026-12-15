"""Compile to a disposable directory. No build cache in sealed sources."""
from pathlib import Path
import subprocess
import mujoco
from pin import SRC


def build(tag,directory,checked=False):
    assert mujoco.__version__=="4.0.0"
    mj=Path(mujoco.__file__).resolve().parent
    out=Path(directory)/tag
    opt=["-O3","-ffp-contract=off","-fno-fast-math","-fopenmp"]
    if checked:
        opt=["-O1","-g","-no-pie","-fno-omit-frame-pointer","-fsanitize=address,undefined","-fno-sanitize-recover=all"]
    cmd=["g++","-std=c++17",*opt,"-Wall","-Wextra","-Wno-deprecated-declarations",
         "-I",str(mj/"include"),"-I",str(SRC),str(SRC/(tag+".cpp")),
         "-Wl,-rpath,"+str(mj),str(mj/"libmujoco.so.4.0.0"),"-lcrypto","-o",str(out)]
    subprocess.run(cmd,check=True)
    return out


if __name__=="__main__":
    import sys
    build(sys.argv[1],sys.argv[2],"--sanitize" in sys.argv)
