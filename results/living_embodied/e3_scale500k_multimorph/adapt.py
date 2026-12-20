from pathlib import Path
def edit(f,changes):
 p=Path(f);s=p.read_text()
 for a,b in changes:
  assert a in s,a
  s=s.replace(a,b)
 p.write_text(s)
edit('native.cpp',[
 ('"raw/quad.xml"','MODEL_PATH'),('"raw/net.bin"','NET_PATH'),
 ('damaged ? int(c[0])','(damaged || (N==6 && t>=3000)) ? int(c[0])'),
 ('out+=39','out+=D+1'),('wx+41*t','wx+(D+3)*t'),('t>=3000&&t<15000?10','t>=3000&&(N==6||t<15000)?10'),
 ('in+=39,noise+=144,out+=441','in+=D+1,noise+=N*J,out+=N+1+3*N*J'),('in[38]','in[D]'),('out[8]=b.gate','out[N]=b.gate'),('i<144','i<N*J'),('out[9+3*i]','out[N+1+3*i]'),('out[10+3*i]','out[N+2+3*i]'),('out[11+3*i]','out[N+3+3*i]'),
 ('gx = d->qpos[0] + goals','if(spawned>=2048) abort();\n    gx = d->qpos[0] + goals')])
edit('controller.cu',[
 ('D=38,H=128,N=8','N=MOTOR_COUNT,D=3*N+14,H=128'),
 ('[144]','[N*J]'),('ex[38],err[38],mag[38],response[8],prev[8],base[8]','ex[D],err[D],mag[D],response[N],prev[N],base[N]'),
 ('a.q+15*i','a.q+(7+N)*i'),('a.vel+14*i','a.vel+(6+N)*i'),('a.quat+40*i','a.quat+4*(N+2)*i'),('j<8','j<N'),('k<8','k<N'),('x[8+','x[N+'),('x[16+j]','x[2*N+j]'),('a.ctrl[8*i','a.ctrl[N*i'),('a.gear[48*i','a.gear[6*N*i'),('a.damp[14*i','a.damp[(6+N)*i'),('a.force[60*i','a.force[6*(N+2)*i'),('a.tau[i*14','a.tau[i*(6+N)'),
 *[(f'x[{i}]',f'x[D-{38-i}]') for i in (24,34,35,36,37)],
 *[(f'x[{i}+j]',f'x[D-{38-i}+j]') for i in (25,28,31,38)],
 ('j<38','j<D'),('k<38','k<D'),('a.wx+185*','a.wx+(D+3+N*J)*'),('x[46]','x[D+N]'),('y[38]','y[D]'),('t*39+k','t*(D+1)+k'),('t>=3000&&t<E?a.cfg','t>=3000&&(t<E||N==6)?a.cfg'),
 ('layer<38,','layer<D,'),('layer<128,8,','layer<128,N,'),('46+1','D+N+1'),('65*38','65*D'),('sc[38+k]','sc[D+k]'),('wx[41+idx]','wx[D+3+idx]'),('layer<46,','layer<D+N,'),('64,38,false','64,D,false'),('tick*39+38','tick*(D+1)+D'),
 ('a.record+441*tick','a.record+(N+1+3*N*J)*tick'),('r[8]=s.gate','r[N]=s.gate'),('r[9+3*j]','r[N+1+3*j]'),('r[10+3*j]','r[N+2+3*j]'),('r[11+3*j]','r[N+3+3*j]'),('a->B,144,','a->B,N*J,')])
edit('sim.py',[
 ('lib = ct.CDLL("./" + os.environ.get("E1_NATIVE", "native.so"))','''N=int(os.environ.get("BODY",8))
D=3*N+14
lib=ct.CDLL(f"./native{N}.so")'''),
 ('T, 41','T, D+3'),(':38]',':D]'),('38:]','D:]'),('T, 38','T, D'),('T, 8, 18','T, N, 18'),('T, 32','T, 2*N+16'),('3000,77','3000,2*D+1'),('    out = np.empty((B, S, 22))','    if N==6: assert set(cfg[:,0]) <= {2,8,10,32,40}\n    out = np.empty((B, S, 22))')])
edit('gpu.py',[
 ('import sim','''import importlib
from pathlib import Path
N=int(Path(__file__).stem[-1])
sim=importlib.import_module(f"sim{N}")
D=3*N+14
W=N+1+54*N'''),
 ("'./kernels.so'",'f"./kernels{N}.so"'),('"raw/net.bin"','"raw/net.bin" if N==8 else "raw/crawler.bin"'),('(38,128)','(D,128)'), ('(128,8)','(128,N)'),('(46,64)','(D+N,64)'),('(64,38)','(64,D)'),('==76','==2*D'),('T,144','T,N*18'),('16500,441','16500,W'),("'raw/quad.xml'","'raw/quad.xml' if N==8 else 'raw/crawler.xml'"),('B,10,4','B,N+2,4'),
 ('assert len(cfg)==S','assert len(cfg)==S\n  if N==6:assert set(cfg[:,0])<={2,8,10,32,40}')])
