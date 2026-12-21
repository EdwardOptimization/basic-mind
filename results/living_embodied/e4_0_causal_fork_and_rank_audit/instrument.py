from pathlib import Path
b=Path('../e3_scale500k_multimorph')
core=(b/'core.hpp').read_text()
act=core[core.index('  void action('):core.index('  void update(')]
upd=core[core.index('  void update('):core.rindex('};')]
fork=act.replace('void action(', 'void fork_action(').replace('F *base) {','F *base, bool freeze, F amp) {').replace('encode(h, z, pure)','encode(h, z, freeze)').replace('sigma * r','amp * sigma * r')
write=upd.replace('void update(', 'void frozen_write(').replace('mean += g[17] * td;', '// mean frozen for credit and rate')
Path('instrument.hpp').write_text(core[:core.rindex('};')]+fork+write+'};\n')
world=(b/'native.cpp').read_text().split('// A silent trajectory')[0]
world=world.replace('#include "core.hpp"','#include "instrument.hpp"')
world=world.replace('  ~World()', '''  World(const World &o) : m(mj_copyModel(nullptr,o.m)), d(mj_makeData(m)), goals(o.goals),
     spawned(o.spawned),gx(o.gx),gy(o.gy) {
      mj_copyData(d,m,o.d);
      copy_n(o.prev,N,prev);
  }
  ~World()''')
Path('world.hpp').write_text(world)
