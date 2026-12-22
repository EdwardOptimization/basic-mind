from reference import *
def double_check():
    import precision,gates,warp_reference
    assert precision.generate()==Path('warp_reference.py').read_text()
    gates.Brain=warp_reference.Brain
    replay('raw/champion_math.npz','fp64_champs')
    replay('raw/math.npz','fp64_initial_input')
if __name__=='__main__':
    import gates
    check('initial','native','training','champion')
    gates.init();double_check()
