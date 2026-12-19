from run_m2 import *

with t.no_grad():
    net = init(1)
    for seed in (1, 2):
        for name in names[-2:]:
            run(name, seed, net, True)
