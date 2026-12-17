"""Throwaway pilot, kept so its numbers can be reproduced. Not the project code.

Usage: ROOM=20 python pilot_rerun.py 400   (writes results/pilot_room20.json)
ig_biased = original evenly spaced sampler; ig = randomized stratified sampler.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"; os.environ["OMP_NUM_THREADS"]="1"; os.environ["MKL_NUM_THREADS"]="1"
import numpy as np, sys, time, json
from multiprocessing import Pool
from scipy.signal import fftconvolve
L=float(os.environ.get('ROOM','10'));R=.3;G=int(round(L*10));TM=4*L
class Est:
    def __init__(s,n,sig):
        s.n=n;s.sig=sig;t=L*(np.arange(n)+.5)/n
        s.x,s.y=(z.ravel() for z in np.meshgrid(t,t)); m=n*n
        s.p=np.full(m,100.);s.b=np.full(m,10.);s.vp=np.full(m,900.);s.vb=np.full(m,25.);s.c=np.zeros(m);s.lw=np.zeros(m)
        d=L/n;k=int(R/d+1e-9);g=np.arange(-k,k+1)*d
        s.K=((g[:,None]**2+g**2)<=R*R+1e-9).astype(float)
    def upd(s,q,z):
        h=1/(1+(q[0]-s.x)**2+(q[1]-s.y)**2)
        kp=h*s.vp+s.c;kb=h*s.c+s.vb;v=h*kp+kb+s.sig**2;r=z-s.p*h-s.b
        s.lw-=.5*(np.log(v)+r*r/v);s.p+=kp*r/v;s.b+=kb*r/v
        s.vp-=kp*kp/v;s.vb-=kb*kb/v;s.c-=kp*kb/v
        w=np.exp(s.lw-s.lw.max());s.w=w/w.sum()
    def best(s):
        m=fftconvolve(s.w.reshape(s.n,s.n),s.K,mode='same').ravel();i=m.argmax()
        return m[i],np.array([s.x[i],s.y[i]])
A=np.array([[.5*np.cos(a),.5*np.sin(a)] for a in np.arange(8)*np.pi/4]+[[0,0]])
def ig(e,q,idx=None):
    if idx is None: w=e.w;I=slice(None)
    else: I=idx;w=np.full(len(idx),1/len(idx))
    h=1/(1+(q[0]-e.x[I])**2+(q[1]-e.y[I])**2)
    mu=e.p[I]*h+e.b[I];v=np.maximum((e.vp[I]*h+2*e.c[I])*h+e.vb[I],0)+e.sig**2;sd=np.sqrt(v)
    lo=(mu-6*sd).min();hi=(mu+6*sd).max();N=int(min(600,np.ceil((hi-lo)/(.8*sd.min()))));d=(hi-lo)/N
    z=lo+(np.arange(N)+.5)*d
    f=np.exp(-.5*((z[:,None]-mu)/sd)**2)@(w/(np.sqrt(2*np.pi)*sd))
    return -d*np.sum(f*np.log(np.maximum(f,1e-300)))-.5*np.sum(w*np.log(2*np.pi*np.e*v))
def sub_fixed(e,rng,M=500):
    c=np.cumsum(e.w);c/=c[-1]
    return np.minimum(np.searchsorted(c,(np.arange(M)+rng.random(M))/M,side='right'),len(e.w)-1)
def sub(e,M=500):
    return np.minimum(np.searchsorted(np.cumsum(e.w),(np.arange(M)+.5)/M),len(e.w)-1)
def episode(a):
    seed,sig,pl=a;g=np.random.default_rng([seed,1]);ns=np.random.default_rng([seed,2]).standard_normal(int(10*L));pr=np.random.default_rng([seed,3])
    src=g.uniform(0,L,2);P=0
    while P<20:P=g.normal(100,30)
    b=g.normal(10,5);q=g.uniform(0,L,2);e=Est(G,sig);obs=[];dist=0;dec=None
    for k in range(int(10*L)):
        z=P/(1+((q-src)**2).sum())+b+sig*ns[k];obs.append((q.copy(),z));e.upd(q,z);m,c=e.best()
        if m>=.9:dec=(k+1,dist,np.hypot(*(c-src)),m);break
        ok=[i for i in range(9) if np.all(q+A[i]>=0) and np.all(q+A[i]<=L) and (i==8 or dist+.5<=TM+1e-9)]
        if pl in('ig','ig_biased'):
            idx=sub(e) if pl=='ig_biased' else sub_fixed(e,pr);i=max(ok,key=lambda i:ig(e,q+A[i],idx))
        else:
            dd=[np.hypot(*(q+A[i]-c)) for i in ok];i=ok[int(np.argmin(dd))]
            if pl=='greedyjit' and i==8:
                mv=[j for j in ok if j!=8] or [8];i=mv[pr.integers(len(mv))]
        if i!=8:dist+=.5
        q=q+A[i]
    out=dict(dec=dec,err=np.hypot(*(c-src)),dist=dist,n=k+1)
    return out
def agree(seed):
    g=np.random.default_rng(seed);e=Est(100,2.);src=g.uniform(0,L,2);q=g.uniform(1,9,2);r=[]
    for k in range(12):
        e.upd(q,100/(1+((q-src)**2).sum())+10+2*g.standard_normal())
        t=time.perf_counter();F=[ig(e,q+a) for a in A];t1=time.perf_counter();S=[ig(e,q+a,I) for I in[sub(e)] for a in A];t2=time.perf_counter()
        r.append((np.argmax(F)==np.argmax(S),(max(F)-F[int(np.argmax(S))])/max(F),t1-t,t2-t1));q=np.clip(q+A[g.integers(9)],0,L)
    return r
if __name__=='__main__':
    N=int(sys.argv[1]);out=[]
    with Pool(12) as p:
        for sig in(2.,4.):
            for pl in('greedyjit','ig_biased','ig'):
                o=p.map(episode,[(s+5000,sig,pl) for s in range(N)],chunksize=2)
                out.append(dict(room=L,sigma=sig,planner=pl,cap=TM,
                    success=[bool(x['dec'] and x['dec'][2]<=R) for x in o],
                    declared=[x['dec'] is not None for x in o],
                    distance=[float(x['dist']) for x in o],readings=[int(x['n']) for x in o]))
                print(L,sig,pl,np.mean(out[-1]['success']),flush=True)
    root=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','results')
    json.dump(out,open(os.path.join(root,f'pilot_room{L:.0f}.json'),'w'))
