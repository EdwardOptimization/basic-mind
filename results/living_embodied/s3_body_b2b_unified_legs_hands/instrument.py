from pathlib import Path
src='#include <cstdio>\n'+Path('gpu.cu').read_text()
src=src.replace('if(a.overflow[i])m.fail=1;', '''if(a.overflow[i]){
   if(!m.fail)printf("overflow world %d n %d tick %d flags %d iter %d ne %d nc %d\\n",i,n,w.tick,a.overflow[i],a.it[i],a.ne[i],a.nc[0]);
   m.fail=1;
 }''')
src=src.replace('if(last&&w.tick==a.steps)m.finish','if(last&&w.tick==a.steps&&m.fail)printf("bad world %d dof %d peak it %f ne %f nc %f\\n",i,n,m.it,m.ne,m.nc);\n if(last&&w.tick==a.steps)m.finish')
Path('.cache/gpu.cu').write_text(src)
