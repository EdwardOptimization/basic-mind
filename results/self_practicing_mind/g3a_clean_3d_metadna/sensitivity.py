"""Post hoc worst-case Holm adjustment for the invalid comparison."""
from analyze import *
df=pd.read_csv('results/contrasts.csv')
p=np.where(df.valid,np.maximum(df.p_t,df.p_w),1.)
df['holm_invalid_as_one']=holm(p)
assert np.array_equal(df.win,(df.holm_invalid_as_one<=.05)&(df.effect>0))
df.to_csv('results/holm_sensitivity.csv',index=False)
