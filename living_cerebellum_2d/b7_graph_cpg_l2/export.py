"""B6 inference entry point. Canonical adjacency layout for both orientations."""
from prior import *
class SymNorm(Sym):
    def forward(self,s,a,z,A):
        return super().forward(s,a,z,A.contiguous())
@t.no_grad()
def frozen(seed,k=3):
    assert k in [2,3]
    net=SymNorm().to(D)
    net.load_state_dict(t.load(weight(seed,k),map_location=D,weights_only=True))
    return net.eval().requires_grad_(False)
