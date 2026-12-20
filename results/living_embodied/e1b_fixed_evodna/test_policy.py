"""Synthetic regression cases, no simulation or holdout access."""
from policy import init, ranking, advance, physical, score, propose, tournament, np

def test_ranking():
    a=np.zeros((48,4,22))
    a[:,:,6]=np.arange(48)[:,None]*100
    p=np.zeros((48,32,4))
    p[:,:,0]=np.arange(1,49)[:,None]/50
    order,loss,_=ranking(a,p)
    assert loss.min()>0
    np.testing.assert_array_equal(order,np.arange(48))
    state=init()
    eps=propose(np.random.default_rng(827))
    assert np.linalg.norm(advance(state,eps,order)[0])>0
    p[0]=0.
    assert ranking(a,p)[0][0]==0
    p[:]=0
    a[-1,0,4]=700
    assert ranking(a,p)[0][0]==46
    a[-1,0,4]=200
    assert ranking(a,p)[0][0]==47
    for field in (1,3,21):
        a[-1,0,field]=1
        assert ranking(a,p)[0][0]==46
        a[-1,0,field]=0

def test_falls():
    a=np.zeros((2,16,22))
    a[1,:,6]=100
    a[1,:2,10]=1
    a[1,:2,4]=700
    a[1,:2,7]=100
    assert (physical(a)[1,:2]==0).all()
    p=np.zeros((2,32,4))
    order,loss,_=tournament(a,a,p)
    assert order[0]==1 and loss[1]==0
    base=score(a).copy()
    for col in (6,7,13):
        b=a.copy()
        b[:,2:,col]+=100
        assert (score(b)>base).all()
    a[1,0,3]=1
    assert tournament(a,a,p)[0][0]==0

if __name__=='__main__':
    test_ranking()
    test_falls()
    print('PASS')
