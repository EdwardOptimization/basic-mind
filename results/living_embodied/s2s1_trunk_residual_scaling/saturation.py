from analysis import *
rows=[]
for body in bodies:
    ref=np.load(f'raw/blind_{body}_D64.npz')
    a=ref['trace'][:,:,0]
    for m in ladder['D']:
        other=np.load(f'raw/blind_{body}_D{m}.npz')
        final=other['trace'][:,-1,0]
        same=(ref['blocks']==other['blocks']).all((1,2))
        same_tr=(ref['trace']==other['trace']).all((1,2))
        if m>=8: assert same.all() and same_tr.all()
        rows.append(dict(body=body,M=m,min=int(min(final)),avg=final.mean(),max=int(max(final)),sat=int((final==m).sum()),equal_blocks_D64=int(same.sum()),equal_trace_D64=int(same_tr.sum()),ever_grew_after_240s=int((other['trace'][:,11999,0]<final).sum())))
write('saturation',rows)
