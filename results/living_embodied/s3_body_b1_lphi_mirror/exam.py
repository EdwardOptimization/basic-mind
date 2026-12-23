from select_b1 import *
bodies={'quad':8,'crawler':6,'hex':12}
modes=['Plastic','NoHeal','NoPlastic','WrongIntent','DoubleScale','MirrorOff','MirrorOff_NoHeal','Heavy']
def trials(d,arms):
 for body,n in bodies.items():
    for label in modes:
        mode={'NoHeal':1,'NoPlastic':2,'WrongIntent':3,'DoubleScale':4,'MirrorOff_NoHeal':1}.get(label,0)
        off=label.startswith('MirrorOff')
        fname=body+('_heavy' if label=='Heavy' else '')
        x,h=native(fname,n,d[3:] if off else d,np.zeros(3,'i') if off else arms,range(700001,700033),mode,5700)
        print(body,label,'K',x[:,:,0].mean(1),'force checks',int(x[:,:,29].sum()),flush=True)
        yield f'raw/{body}_{label}.npz',x,h
def exam():
 d,arms=clearance()
 locked('models.sha256')
 for path,x,h in trials(d,arms):
    assert not Path(path).exists()
    np.savez_compressed(path,x=x,h=h)
if __name__=='__main__':exam()
