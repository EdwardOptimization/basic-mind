from panels import *
from inference import test,holm
from pin import dump
TR=[0,3,4,5,6,18,19,20,22]
def score(raw):
    rows=[];scores={}
    for i,panel in enumerate(('solo','pvp')):
        a=raw[i];v=a['R'][0]
        scores[panel]={ACTIONS[t]:dict(R=float(y['R'].mean()),positive=int((y['R']>0).sum()),acid=int(y['acid'].sum()),hard=int(y['hard'].sum())) for t,y in zip(TR,a)}
        for j,t in enumerate(TR[1:],1):rows.append(test(panel+'/'+ACTIONS[t],'spectrum',v-a['R'][j]))
    holm(rows)
    return dict(scores=scores,passed=sum(t['pass'] for t in rows),n=len(raw[0][0]),tests=rows)
def run(lib,dna,n):
    v=[]
    for team in (1,4):
        z=tasks(dna,1816000000+team*50000,n,[3,4],team,TR,(16,))[:,0]
        v.append(evaluate(lib,z,verbose=True))
    return np.stack(v)
if __name__=='__main__':
    import sys
    path=Path(sys.argv[1]);dna=np.fromfile(sys.argv[2],np.uint8)
    a=run(path/'trial1.so',dna,int(sys.argv[3]))
    np.savez_compressed(path/'spectrum.npz',raw=a)
    j=score(a);dump(path/'spectrum.json',j)
    print(j['scores'],j['passed'])
