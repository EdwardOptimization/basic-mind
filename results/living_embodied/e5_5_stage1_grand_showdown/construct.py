from pathlib import Path
def src(p):return Path('../e5_1_2a_multislot_and_readout/'+p).read_text()
def old(p):return Path('../e5_4_coherent_bout_evodna/'+p).read_text()
def save(p,s):Path(p).write_text(s)
s=old('stage.cpp').split('#define MOTOR_COUNT')[0].replace('#include "decay.hpp"','#define WIDTH 18')
for n in (8,6,12):
 s+=f'''#define MOTOR_COUNT {n}
#define FN(x) x##{n}
namespace N{n} {{
#include "engine.hpp"
}}
#undef FN
#undef MOTOR_COUNT
'''
save('stage.cpp',s)
s=src('world.hpp').replace('int init()','int FN(init)(const char *MODEL_PATH,const char *NET_PATH)').replace('int ok = fread(&net, sizeof(net), 1, f);','int ok = fread(&net, sizeof(net), 1, f) && fgetc(f)==EOF;')
save('world.hpp',s)
s=src('core.hpp').replace('F scores[D]','F quick[D]{}, qlevel=0;\n  F scores[D]').replace('F h = 0, k = 0;', 'F h = 0, k = 0; qlevel=0;').replace('F score = scores[j] =','''if(directional) {
        quick[j]+=(b>=quick[j]?g[0]:min(1.f,4*g[0]))*(b-quick[j]);
        qlevel=max(qlevel,quick[j]/(g[1]+mag[j]+g[2]*net.scale[j]*net.err[j]));
      }
      F score = scores[j] =''').replace('const F *g) {\n    if (!valid)', 'const F *g,bool directional) {\n    if (!valid)')
q=old('bout.hpp')
q=q[q.index('    F total'):q.index('    for(int i=0;i<N;i++)u[i]')].replace('g[6]','4.f').replace('int hold=int(g[5]);','int hold=HOLD;').replace('up>g[7]','x[3*N]>0').replace('sense.level','sense.qlevel').replace('g[4]:g[3]', '.034f:.045f').replace('evidence','run')
s=s.replace('  int route(bool pure) {','''  F drive[N]{},carry[N]{},level=0;
  void direction(const F *x){
'''+q+'''  }
  int route(bool pure) {''').replace('    if (sense.level <','    if(mode>=2){if(!gate)return -1;} else {\n    if (sense.level <').replace('    ready = true;', '    ready = true;}').replace('    if (mode == 2 && used)\n      return 0;','')
s=s.replace('sense.step(x, net, g);','''if(mode==4){for(int i=0;i<N;i++)u[i]=base[i]=tanhf(y[i]);return;}
    sense.step(x, net, g,mode>=2);
    if(mode>=2)direction(x);''').replace('    gate = id < 0 ?', '    if(mode>=2){if(id<0)gate=0;}else gate = id < 0 ?').replace('    if (mode && gate == 0)','    if(mode==4)return;\n    if (mode && gate == 0)').replace('    if (gate == 0)\n      return;', '    if (gate == 0 || mode==3)\n      return;')
s=s[:s.index('          if constexpr (J == 20)')]+s[s.index('          pre[i][j]'):]
save('core.hpp',s)
s=src('stage.cpp')
s=s[s.index('#include "world.hpp"'):].replace('Gain, Crawler','Gain, Crawler, Transfer').replace('"crawler"}','"crawler","transfer"}').replace('int batch(', 'int FN(batch)(').replace('int nofork, const double','int nofork, int transfer_mask, const double').replace('test == Gain      ? 0','test == Transfer ? transfer_mask : test == Gain ? 0').replace('t < 300 || test == Crawler','t < 300')
s=s.replace('    double start = now();','''    Bank shadow[4];
    if(all && arm)memcpy(shadow,b.slot,sizeof shadow);
    double start = act ? now() : 0;''').replace('double dt = now() - start;', 'double dt = act ? now() - start:0;').replace('    start = now();', '    if(act)start = now();').replace('    dt = (dt', '    if(act)dt = (dt').replace('    if (all)\n      all->push_back(dt);','''    if(all && arm)for(int j=0;j<4;j++)if(pure || !awake || j!=b.id)
      assert(!memcmp(&shadow[j],&b.slot[j],sizeof(Bank)));
    if (act)all->push_back(dt);''').replace('s.writes += !pure && awake;', 's.writes += !pure && awake && arm!=3;').replace('!pure && damaged ? &all : nullptr','&all')
s=s.replace('     z + k','     z + k')
s=s.split('#include "train.hpp"')[0]+src('train.hpp').replace('int train(', 'int FN(train)(').replace('P, 1,','P, 2,').replace('(l < 10 || N == 6)','l < 10').replace('stats[8].sum / 1.5','(stats[4].sum + stats[5].sum) / 3.0').replace('N == 6 ? 0 : ','').replace('p[11] = a.b.used;','p[11] = a.b.used; assert(a.t==16500);')
save('engine.hpp',s)
