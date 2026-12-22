import runtime, csv,json,numpy as np
from formal import bodies
from analysis import table
def diagnose(verify=False):
    rows=[]
    with open('results/summary.csv') as f:summary={(x['scope'],x['variant']):x for x in csv.DictReader(f)}
    for cap in [0,4,8,16,32,64]:
        key='D'+str(cap)
        values=[]
        for b in bodies:
            with np.load(f'raw/core_{b}_{key}.npz') as z:
                tr=z['trace']
                a=tr[:,-7200:,3].reshape(32,36,200)[:,:,20:]
                k=z['blocks'][:,-36:,1]
                assert np.all(abs(k)<=a.mean(2)+1e-10)
                t=np.argmax(tr[:,:,0]==cap,axis=1)
                assert np.all(tr[:,-1,0]==cap)
                values.append([a.sum(),k.sum()*180,t.mean()/50,np.sum(tr[:,:,3].mean(1)>=.90)])
        total=np.sum(values,axis=0)
        rows.append(dict(variant=key,avg_seconds_full=total[2]/3,stable_lives=int(total[3]),U_scored=total[0]/(96*36*180),
             K_given_upright=total[1]/total[0],K_read_signed=float(summary['all',key]['K_read_signed'])))
    table('stability',rows,verify)
    return rows
if __name__=='__main__':print(diagnose())
