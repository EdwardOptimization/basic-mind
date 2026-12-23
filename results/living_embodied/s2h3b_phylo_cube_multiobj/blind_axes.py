def generate():
    from pipeline import unlock,basis,np,itertools
    unlock()
    v=np.array(list(itertools.product((-1.,1.),repeat=3)))
    return np.vstack([basis,v/np.linalg.norm(v,axis=1,keepdims=True)])
