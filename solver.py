import numpy as np

def solve(nodes,bars,loads,fixed):
    p=np.asarray(nodes,float); f=np.asarray(loads,float).reshape(-1); fixed=np.asarray(fixed,bool).reshape(-1)
    n=len(p); K=np.zeros((3*n,3*n)); elements=[]
    if not np.isfinite(p).all() or not np.isfinite(f).all(): raise ValueError('Dados não finitos.')
    for i,j,E,A in bars:
        i,j=int(i)-1,int(j)-1
        if not (0<=i<n and 0<=j<n) or i==j: raise ValueError('Conectividade inválida.')
        d=p[j]-p[i]; L=np.linalg.norm(d)
        if L<=0 or E<=0 or A<=0 or not np.isfinite([E,A]).all(): raise ValueError('Comprimento, E e A devem ser positivos.')
        q=np.r_[-d/L,d/L]; ix=np.r_[np.arange(3*i,3*i+3),np.arange(3*j,3*j+3)]
        k=E*A/L*np.outer(q,q); K[np.ix_(ix,ix)]+=k; elements.append((ix,q,L,E,A,k))
    free=np.flatnonzero(~fixed); u=np.zeros(3*n); Kr=K[np.ix_(free,free)]
    if len(free):
        if np.linalg.matrix_rank(Kr)<len(free): raise ValueError('Estrutura instável: verifique apoios e barras.')
        u[free]=np.linalg.solve(Kr,f[free])
    r=K@u-f; results=[]
    for ix,q,L,E,A,k in elements:
        strain=q@u[ix]/L; stress=E*strain; results.append((L,strain,stress,stress*A,k))
    return u.reshape(-1,3),r.reshape(-1,3),K,results
