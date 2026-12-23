from exam import *
d=samples()[:2].copy()
for body,n in train.items():
 a,h=native(body,n,d,[0,1],[8101,8102])
 b,g=run_case(body,n,d,[0,1],[8101,8102],'plastic')
 assert np.array_equal(a[...,:18],b[...,:18]) and np.array_equal(a[...,20:22],b[...,20:22])
 if n>=16:assert np.array_equal(h,g)
 c,_=run_case(body,n,d,[0,1],[8101,8102],'intact')
 np.testing.assert_allclose(c[...,[0,1,5,9,*range(10,16)]],a[...,[0,1,5,9,*range(10,16)]],atol=1e-14,rtol=0)
 print(body,'intact, damage cross-check PASS')
