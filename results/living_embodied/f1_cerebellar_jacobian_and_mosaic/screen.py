import csv,sys,numpy as np
def read(f):return list(csv.DictReader(open('results/'+f+'.csv')))
def screen(f):
 data=read(f);tm=read(f+'_timing')
 for profile,h,test in sorted(set((r['profile'],r['H'],r['test']) for r in data)):
  def part(x):return [r for r in x if (r['profile'],r['H'],r['test'])==(profile,h,test)]
  rr=part(data)
  if len(rr)<88:continue
  a=[r for r in rr if r['branch']=='live']
  z=[r for r in a if int(r['start'])<60]; end=[r for r in a if r['start']=='300']
  act=[sum(int(r['active']) for r in a if r['seed']==e['seed'] and 60<=int(r['start'])<300)/120 for e in end]
  print(profile,h,test,'false',sum(int(r['opened']) for r in z),sum(int(r['active']) for r in z),'ev',round(max(float(r['evidence']) for r in z),3),'active%',np.round(act,1),'repair',[int(e['last_ms']) if float(e['end_up'])>0 else -1 for e in end],'p99',round(max([0]+[float(r['p99_ms']) for r in part(tm)]),4))
if __name__=='__main__':
 for f in sys.argv[1:]:screen(f)
