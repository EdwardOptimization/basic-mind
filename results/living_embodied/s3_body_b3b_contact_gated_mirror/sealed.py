from exam import release
release()
import itertools,numpy as np
bodies=dict(quad=8,crawler=6,hex=12,Sphere16=16,RoundedCube20=20,Sphere24=24,RoundedCube24=24,UnseenBlock24=24)
directions=np.array(list(itertools.product((-1.,1.),repeat=3)))/np.sqrt(3)
