from analysis import *
def curves():
    src=list(csv.DictReader(open('results/evolution.csv')))
    assert len(src)==600
    r=[]
    for l,h in [(1,1),(1,5),(21,25),(46,50),(71,75),(75,75)]:
        for arm in 'ABCD':
            for rep in ['both','0','1']:
                subset=[x for x in src if l<=int(x['gen'])<=h and (rep=='both' or x['rep']==rep) and x['arm']==arm]
                r.append(dict(start=l,end=h,arm=arm,rep=rep,**{k:np.mean([float(x[k]) for x in subset]) for k in ['U','K_p1','K_p2','signed','score','active']}))
    write('windows',r)
    sel=json.loads(Path('results/selection.json').read_text())
    panel=np.load('raw/evolution.npz')
    rows=[]
    for a,n in enumerate('ABCD'):
        for j,s in enumerate(sel['scores'][a]):
            g,i=panel['origin'][a,j//4]
            d=panel['candidates'][a,j//4,j%4]
            rows.append(dict(arm=n,candidate=j,rep=j//4,source='mean' if j%4!=3 else 'individual',gen=[55,65,75,g][j%4],index='' if j%4!=3 else i,score=s,selected=int(j==sel['selected'][a]),DNA_SHA256=hashlib.sha256(d.tobytes()).hexdigest()))
    write('health',rows)
if __name__=='__main__':curves()
