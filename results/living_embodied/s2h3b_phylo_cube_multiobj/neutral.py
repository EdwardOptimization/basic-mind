from physics import *
from streams import train_go,breakdown
import json
def score(w,z):
    k=2*(w*z).sum(-1)/((w*w).sum(-1)+(z*z).sum(-1)+1e-8)
    ids=np.abs(z).argmax(1)
    return np.stack([breakdown(k[:4800].reshape(12,400)[:,20:].mean(1),ids[:4800:400]),breakdown(k[4800:].reshape(18,150)[:,10:].mean(1),ids[4800::150])])
