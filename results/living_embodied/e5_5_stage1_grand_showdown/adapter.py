from run import *
for name in ('inputs','locked','exam','frozen','transfer'):check(name)
xml,b,mask=transfer()
d,n=50,12
widths=[(h,p) for h in range(16,513,16) for p in range(16,513,16) if
 (d+1)*h+(h+1)*h+(h+1)*n+(d+n+1)*p+(p+1)*p+(p+1)*d+2*d==Path(b).stat().st_size//4]
assert widths==[(128,128)]
q=Path('native');q.mkdir(exist_ok=True)
for f in ('core.hpp','engine.hpp','world.hpp','params.hpp','stage.cpp','build.sh'):
 s=Path(f).read_text()
 if f=='core.hpp':
  l=s.index('  Layer<D + N, 64>');r=s.index('struct Latent')
  s=s[:l]+'  static constexpr int W = N==12 ? 128 : 64;\n'+s[l:r].replace('64','W')+s[r:]
 if f=='build.sh':s=s.replace('stage.cpp','native/stage.cpp').replace('stage.so','exam.so')
 (q/f).write_text(s)
for f in ('run.py','exam.py','evolve.py'):
 s=Path(f).read_text().replace('./stage.so','./exam.so').replace('from run import','from final_run import')
 Path('final_'+f).write_text(s)
