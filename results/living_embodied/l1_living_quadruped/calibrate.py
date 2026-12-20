from train_base import *
from pathlib import Path
def calibrate(folder):
    for scale in [1.05,1.1,1.15,1.2,1.3,1.4,.95,.9,.8]:
        b=Birth().eval()
        b.load_state_dict(t.load(folder+'/raw/innate_base.pt',map_location='cpu'))
        with t.no_grad():
            for p in b.actor[4].parameters():p.mul_(scale)
        res=gate(b,json.load(open(folder+'/results/base_gate.json'))['step'])
        res['scale']=scale
        a,p,h,i=[np.mean(y,0) for y in res['rows'].values()]
        print(scale,*a,*h[:3],i[0],res['passed'],flush=True)
        Path(folder+f'/results/cal_{scale}.json').write_text(json.dumps(res,indent=2))
        if res['passed'] and h[0]>=100 and h[2]>=.95:
            t.save(b.state_dict(),'raw/innate_base.pt')
            t.save({k:w for k,w in b.state_dict().items() if k.startswith(('actor','gru','id'))},'raw/static_rma.pt')
            json.dump(res,open('results/base_gate.json','w'),indent=2)
            break
if __name__=='__main__':
    import sys
    calibrate(sys.argv[1])
