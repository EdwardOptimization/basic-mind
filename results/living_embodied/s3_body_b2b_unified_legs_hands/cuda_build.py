"""Numerically stable FP32 evaluation of (1-decay)*w via one fused multiply-add."""
from pathlib import Path
src=Path('body.hpp').read_text()
term='(1-R(.001)*g(70))*spin[c][m]'
assert src.count(term)==1
src=src.replace(term,'__fmaf_rn(-R(.001)*g(70),spin[c][m],spin[c][m])')
for name,content in [('body.hpp',src),('meter.hpp',Path('meter.hpp').read_text()),('gpu.cu',Path('gpu.cu').read_text())]:
 Path('.cache',name).write_text(content)
