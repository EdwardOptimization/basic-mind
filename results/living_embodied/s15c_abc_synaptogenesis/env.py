import os,sys
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
sys.dont_write_bytecode=True
assert __debug__
Path('tmp').mkdir(exist_ok=True)
os.environ.update(TMPDIR=str(Path('tmp').resolve()),MPLCONFIGDIR=str(Path('tmp/mpl').resolve()),XDG_CACHE_HOME=str(Path('tmp').resolve()),OMP_NUM_THREADS='32',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
