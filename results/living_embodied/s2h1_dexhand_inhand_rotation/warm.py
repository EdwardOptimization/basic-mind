from train import *
init()
with wp.ScopedStream(wp.Stream()):
    batches=[Batch(n) for n in (16,20)]
    for b in batches:
        b.reset(np.ascontiguousarray(PGPE().draw(1).transpose(1,2,0,3).reshape(W,72)),0)
        wp.synchronize(); t=time.perf_counter()
        for i in range(500):wp.capture_launch(b.graph)
        wp.synchronize()
        print('forecast',b.n,(time.perf_counter()-t)*18,memory(),b.err.numpy().max(0),flush=True)
