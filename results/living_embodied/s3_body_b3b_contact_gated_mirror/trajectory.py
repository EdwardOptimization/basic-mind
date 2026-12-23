"""All lines, unselected populations. Changes confound two new worlds with unfreezing."""
from gate import *
import csv, io
def curves(stop=100):
 rows=[]
 for g in range(1,stop+1):
    a=unpack(f'raw/g{g:02d}.npz')
    f=synergy(a['s'])
    assert hashlib.sha256(f.tobytes()).digest()==a['fitness'].tobytes()
    rows.append(np.column_stack([f.mean(1),f.max(1),a['s'].mean(2).T]))
 return np.array(rows)
def render(x):
 tables={}
 buf=io.StringIO()
 w=csv.writer(buf,lineterminator='\n')
 w.writerow(['generation','line','mean','best','S_leg','S_hand'])
 for g,r in enumerate(x,1):
    for name,v in zip(names,r):w.writerow([g,name,*v])
 tables['trajectory']=buf.getvalue()
 buf=io.StringIO()
 w=csv.writer(buf,lineterminator='\n')
 w.writerow(['line','metric','g25','g26','delta','prev_delta_min','prev_delta_max','below_previous_min','g27','g30','g100'])
 for i,name in enumerate(names):
    for k,metric in enumerate(['mean','best','S_leg','S_hand']):
        y=x[:,i,k];d=np.diff(y);lo=d[:24].min()
        w.writerow([name,metric,y[24],y[25],d[24],lo,d[:24].max(),int(d[24]<lo),y[26],y[29],y[-1]])
 tables['cliff']=buf.getvalue()
 return tables
def write(replay=False):
 for key,text in render(curves()).items():
    f=Path('results/'+key+'.csv')
    if replay:assert f.read_text()==text
    else:f.write_text(text)
if __name__=='__main__':write()
