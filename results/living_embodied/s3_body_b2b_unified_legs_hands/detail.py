from pathlib import Path
file=Path('.cache/gpu.cu')
s=file.read_text().replace(']))m.fail=1;','])){if(!m.fail)printf("nonfinite %d t %d\\n",i,w.tick);m.fail=1;}')
s=s.replace('if(x!=0||a.gear[6*(i*n+c)]!=0)m.fail=1;', 'if(x!=0||a.gear[6*(i*n+c)]!=0){if(!m.fail)printf("gear %d t %d %f %f\\n",i,w.tick,x,a.gear[6*(i*n+c)]);m.fail=1;}')
s=s.replace('if(!a.fixture)w.m.add(b,t,n,z,a.q+i*(7+n),in);','''if(!a.fixture){bool ok=!w.m.fail;w.m.add(b,t,n,z,a.q+i*(7+n),in);
   if(ok&&w.m.fail)printf("meter %d t %d v %g q %g surp %g act %g\\n",i,t,norm2(in,3),norm2(a.q+i*(7+n),7),b.surp,norm2(b.act,n));}''')
file.write_text(s)
s=file.read_text().replace('w.tick++;','''if(t<=2&&!isfinite(norm2(b.act,n))){
  for(int k=0;k<n;k++)if(!isfinite(b.act[k]))printf("channel %d t %d k %d dq %g load %g dq2 %g load2 %g raw %g %g spin %g %g\\n",i,t,k,b.dq[k],b.load[k],b.sum[3+k],b.sum[3+n+k],in[3+k],in[3+n+k],b.spin[k][9],b.spin[k][10]);
 }
 w.tick++;''')
file.write_text(s)
s=file.read_text().replace('for(int k=0;k<n;k++)if(!isfinite(b.act[k]))','''for(int j=0;j<3;j++)printf("sensor %d t %d j %d raw %g sum %g mean %g value %g\\n",i,t,j,in[j],b.sum[j],b.sum[j]/(t+1),b.y[j]);
 for(int k=0;k<n;k++)if(!isfinite(b.act[k]))''')
file.write_text(s)
