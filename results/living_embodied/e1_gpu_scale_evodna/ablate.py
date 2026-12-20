from isolate import guard

guard()
from sim import *

d = np.load("raw/evo_dna.npz")["dna"]
path = {"dense.so": "dense", "stateless.so": "stateless", "native.so": "full"}[
    os.environ["E1_NATIVE"]
]
np.save("raw/ablation_" + path + ".npy", run(d, range(1, 17))[0])
