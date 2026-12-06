import numpy as np
from solver import solve
u,r,K,b=solve([[0,0,0],[2,0,0]],[[1,2,200e9,.001]],[[0,0,0],[10000,0,0]],[[1,1,1],[0,1,1]])
assert np.isclose(u[1,0],.0001) and np.isclose(b[0][3],10000) and np.isclose(r[0,0],-10000)
p=[[0,0,0],[4,0,0],[2,3,0],[2,1,3]]; f=np.array([[0,0,0]]*3+[[0,0,-10000]]); fixed=np.array([[True]*3]*3+[[False]*3]); u,r,K,b=solve(p,[[1,4,200e9,.001],[2,4,200e9,.001],[3,4,200e9,.001]],f,fixed)
assert np.allclose((r+f).sum(axis=0),0) and np.allclose(r[~fixed],0) and np.allclose(K,K.T) and all(x[3]<0 for x in b)
print('Testes aprovados. Deslocamento do nó 4 (mm):',u[3]*1000,'Esforços (kN):',[x[3]/1000 for x in b])
