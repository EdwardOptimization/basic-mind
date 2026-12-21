from final_run import *
import json
def models():
 check('inputs');check();check('exam');check('frozen');check('transfer')
 w=json.loads(Path('results/selection.json').read_text())['best']
 other='S1_r2' if w=='S1_r1' else 'S1_r1'
 dna='raw/EvoDNA-S1.npz'
 assert sha(dna)==sha('raw/'+w+'.npz')
 return [('S1',2,dna),('J18r1',1,ref),('E3',0,anchor),('Explore-Frozen',3,dna),('Frozen-Base',4,anchor),(other,2,'raw/'+other+'.npz')]
if __name__=='__main__':
 suite(4101,32,models(),'exam')
