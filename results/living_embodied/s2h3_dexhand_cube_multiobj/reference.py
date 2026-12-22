from pipeline import *
def replay(path,tag):
    import gates
    x=np.load(path)
    gates.fixture=lambda n:x['x'+str(n)].copy()
    dna=expand(np.load('raw/champions.npz')['dna'])
    gates.check(dna,tag)
if __name__=='__main__':
    import gates
    check('initial','training','native','champion')
    gates.init();replay('raw/math.npz','gate0_champs')
