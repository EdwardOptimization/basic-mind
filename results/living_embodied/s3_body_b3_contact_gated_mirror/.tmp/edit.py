from pathlib import Path
def change(f,*pairs):
 s=Path(f).read_text()
 for a,b in pairs:
    assert a in s,a
    s=s.replace(a,b)
 Path(f).write_text(s)
change('body.hpp',('return acc>0?x/std::sqrt(acc/R(t)):0;', 'if(acc>0 && acc/R(t)==0)return (x/std::sqrt(acc))*std::sqrt(R(t));return acc>0?x/std::sqrt(acc/R(t)):0;'),
('p[72]','p[76]'),('EACH(i,72)','EACH(i,76)'),('obs[9],des[9],dq[C],load[C]','obs[C][15],des[C][15],dq[C],load[C],prevLoad[C],posture[C],mean[C],m2[C]'),
('[C][4]','[C][5]'),('inv[C][9]','inv[C][15]'),('iu,io,id','iu,io[C],id[C]'),('[C][11]','[C][17]'),
('load[c]=rms','prevLoad[c]=load[c];load[c]=rms'),
('u[c]=norm2(r,4);','r[4]=posture[c]*r[0];u[c]=norm2(r,5);'),
('''for(int m=0;m<9;m++){
    obs[m]=y[m%3]*(m<3?1:s[m/3-1]);
    des[m]=z[m%3]*(m<3?1:next[m/3-1]);
   }''','''for(int c=0;c<n;c++){
    R q=sense[3+2*n+c],delta=q-mean[c];
    mean[c]+=delta/R(tick+1);
    R dev=q-mean[c];
    m2[c]+=delta*dev;
    R var=m2[c]/R(tick+1);
    R qnow=var>0?dev/std::sqrt(var):(m2[c]>0?(dev/std::sqrt(m2[c]))*std::sqrt(R(tick+1)):0);
    for(int m=0;m<15;m++){
     obs[c][m]=y[m%3]*(m<3?1:m<9?s[m/3-1]:m<12?prevLoad[c]:posture[c]);
     des[c][m]=z[m%3]*(m<3?1:m<9?next[m/3-1]:m<12?load[c]:qnow);
    }
    posture[c]=qnow;
    io[c]=1/std::sqrt(R(.5)+norm2(obs[c],15));
    id[c]=1/std::sqrt(R(.5)+norm2(des[c],15));
   }'''),
('''    io=1/std::sqrt(R(.5)+norm2(obs,9));
    id=1/std::sqrt(R(.5)+norm2(des,9));
''',''),('q<4','q<5'),('m<9;m++','m<15;m++'),('obs[m]','obs[c][m]'),('des[m]','des[c][m]'),
('h*io;','h*io[c];'),('n*12','n*15'),('i/12,j=i/4%3,q=i%4','i/15,j=i/5%3,q=i%5'),('][c],4)','][c],5)'),
('9*n','15*n'),('i/9,m=i%9','i/15,m=i%15'),('w=clip(w+rate*io*cell(obs[c][m]*io,','rate*=m<9?1:2*g(m<12?74:75);\n     w=clip(w+rate*io[c]*cell(obs[c][m]*io[c],'),('h*id:','h*id[c]:'),('spin[c][9]','spin[c][15]'),('spin[c][10]','spin[c][16]'),('m<11','m<17'),('2*g(53):m==9','2*g(53):m<15?2*g(m<12?72:73):m==15'),('cap=m<9','cap=m<15'),('trace=m<9','trace=m<15'),('m<9?des[c][m]:m==9','m<15?des[c][m]:m==15'))
change('meter.hpp',('fwd[j][c],4','fwd[j][c],5'),('(sum/3+std::cbrt(prod))/2','R(.25)*(sum/3)+R(.75)*std::cbrt(prod)'))
for f in ['gpu.cu','native.cpp']:
 change(f,('3+2*C','3+3*C'),('3+2*n','3+3*n'),('+72*','+76*'))
change('gpu.cu',('=a.load[i*(6+n)+6+c];','=a.load[i*(6+n)+6+c];in[3+2*n+c]=q[7+c];'))
change('native.cpp',('=d->qfrc_constraint[6+c];','=d->qfrc_constraint[6+c];y[3+2*n+c]=d->qpos[7+c];'))
for f in ['engine.py','host.py']:
 change(f,('//2','//3'),(',72)',',76)'))
change('host.py',('3+p,3+n+p','3+p,3+n+p,3+2*n+p'))
change('protocol.py',('dim=32','dim=36'),('dim==32','dim==36'),('dim=72','dim=76'),('np.full(40,o.cfg.init_sigma)','np.full(40,.03)'),('    o.vel=np.r_[np.zeros(40),o.vel]','''    o.vel=np.r_[np.zeros(40),o.vel]
    o.cfg.min_sigma=np.r_[np.full(40,.005),np.full(36,o.cfg.min_sigma)]
    o.cfg.max_sigma=np.r_[np.full(40,.08),np.full(36,o.cfg.max_sigma)]'''))
change('gate.py',('obs[m]*io','obs[c][m]*io[c]'),('n*12','n*15'),('9*n','15*n'),('192,72','192,76'),("['permutation']<1e-14","['permutation']==0"),('sec*75','sec*100'))
s=Path('gate.py').read_text()
s=s[:s.index(' src=')]+s[s.index(' par='):]
s=s[:s.index(" if r['minutes']")]+""" assert r['minutes']<=65
 Path('results/gate.json').write_text(json.dumps(r,indent=2)+'\\n')
 print(r)
"""
Path('gate.py').write_text(s)
change('evolve.py',('<=80','<=65'),('range(1,76)','range(1,101)'),(',72)',',76)'))
change('selection.py',('25,35,45,55,65,75','25,40,55,70,85,100'),('limit=75','limit=100'),(',72)',',76)'),('8201','38201'),('8209','38209'),('8208','38208'),('B2b','B3'))
