from selection import *
import stats
seeds=range(69001,69033)

def authorize():
 validate('initial','champion','freeze','release')
 parity(json.loads(Path('results/post.json').read_text()))
 assert all(Path('raw/'+k+'.bin').stat().st_size==352 for k in names)
 return champions()

def exam(bodies,replay=False):
 d=authorize()
 validate('exam')
 for body,n in bodies.items():
    data={}
    for key,mode,size,T in [('plastic',0,6,7200),('neutral',10,6,5700),('noheal',1,6,7200),('heavy',0,6,5700),('slope',0,6,5700),
        ('noplastic',3,3,5700),('wrong',4,3,5700),('double',5,3,7200),('off',9,3,5700),
        ('cut',8,3,5700),('sham',6,3,5700)]:
        model=body+('_'+key if key in ('heavy','slope') else '')
        x,h=native(model,n,d[-size:],[a for a,s in lines][-size:],seeds,mode,steps=T)
        if mode!=6:assert (x[...,29]==12000).all()
        else:assert not x[...,29].any()
        data[key]=x;data['hash_'+key]=h
        print('exam',body,key,x.shape[:2],flush=True)
    assert np.array_equal(data['plastic'][...,[0,1,5,6,8,9,16,17,27]],data['neutral'][...,[0,1,5,6,8,9,16,17,27]])
    assert np.array_equal(data['plastic'][...,0:2],data['noheal'][...,0:2])
    assert np.array_equal(data['plastic'][...,5:18],data['noheal'][...,5:18])
    assert np.array_equal(data['plastic'][3:],data['double'])
    assert np.array_equal(data['cut'][...,20],data['sham'][...,20])
    assert not data['noplastic'][...,9].any()
    assert not data['off'][...,16:18].any()
    archive('raw/exam_'+body+'.npz',replay,**data)
 stats.write(bodies,replay)
if __name__=='__main__':
 from sealed import bodies
 exam(bodies)
