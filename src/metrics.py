"""Reproduce the additional analyses using saved class predictions only. Python 3.10+, NumPy."""
from pathlib import Path
import numpy as np, csv
root=Path(__file__).resolve().parents[1]
base=root/'data'
out=root/'outputs'
R,B=30,10000
a,b=np.triu_indices(R,k=1)
def write(name,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)
def scores(p,y,g):
    ok=p==y
    assert ok.shape==(R,len(y))
    wr=(g[p]==g[y]) & ~ok
    c,w=ok.sum(0),wr.sum(0)
    n=np.bincount(y)
    pa=ok.mean(axis=1)
    flip=(ok[a]!=ok[b]).mean(axis=1)
    e=pa[a]*pa[b]+(1-pa[a])*(1-pa[b])
    kappa=1-flip/(1-e)
    detail=np.array([c/R*len(y)/(len(n)*n[y]),c*(R-c)/len(a),c*w/len(a)])*100
    assert np.isclose(flip.mean()*100,detail[1].mean())
    summary=dict(macro=detail[0].mean(),flip=detail[1].mean(),within=detail[2].mean(),kappa=kappa.mean(),
                 all_wrong=int(sum(c==0)),all_right=int(sum(c==R)))
    return summary,detail,kappa,ok.astype(float),np.where(ok,0,np.where(wr,1,2))
def jack(v):
    vals=[v[(a!=i)&(b!=i)].mean() for i in range(R)]
    h=np.std(vals,ddof=1)*(R-1)/np.sqrt(R)*2.045229642
    return v.mean()-h,v.mean()+h
def stratified_weights(y,seed):
    rng=np.random.default_rng(seed)
    W=np.zeros((B,len(y)),dtype=np.float64)
    for c in np.unique(y):
        ix=np.where(y==c)[0]
        W[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=B)
    assert np.all(W.sum(axis=1)==len(y))
    return W/len(y)
def changes(aa,bb):
    def code(s): return np.minimum(s[a],s[b])*3+np.maximum(s[a],s[b])
    u,v=code(aa),code(bb)
    assert not np.any((aa==0)&(bb==1)) and not np.any((aa==1)&(bb==0))
    new=(u!=1)&(v==1)
    lost=(u==1)&(v!=1)
    partial=((u==5)|(u==8))&new
    moved=(u==2)&new
    assert np.array_equal(new,moved|partial)
    return dict(added=new.sum(),removed=lost.sum(),from_CX=moved.sum(),from_WX=((u==5)&new).sum(),from_XX=((u==8)&new).sum(),partial_pct=100*partial.sum()/new.sum())
def acc_per_draw(ok,y):
    return 100*np.stack([ok[:,y==c].mean(axis=1) for c in np.unique(y)]).mean(0)
def main():
    out.mkdir(exist_ok=True)
    totals=[]; effects=[]; transitions=[]
    for d in ['validation','wild','doc']:
        data=np.load(base/f'{d}.npz',allow_pickle=False);y=data['y'];g=data['g']
        if d=='validation':
            for label in ['random','centroid','kcenter','kmeans']:
                summary,_,_,ok,_=scores(data[label],y,g)
                totals.append(dict(split=d,model='zs',setting=label,**summary))
            A=acc_per_draw(ok,y)
            gap=np.abs(A[a]-A[b]); flips=np.mean(ok[a]!=ok[b],axis=1)*100
            near=gap<.1
            write('close_pairs.csv',[dict(n=int(sum(near)),mean=flips[near].mean(),minimum=flips[near].min(),maximum=flips[near].max(),all_mean=flips.mean())])
            continue
        W=stratified_weights(y,2027 if d=='wild' else 2028)
        for model in ['zs','lp','tip']:
            ss=[]
            for key,label in [(model+'_random','random'),(model,'kmeans'),(model+'_crop','kmeans_crop')]:
                s=scores(data[key],y,g)
                totals.append(dict(split=d,model=model,setting=label,**s[0]))
                ss.append(s)
            tr=changes(ss[1][-1],ss[2][-1]);transitions.append(dict(split=d,model=model,**tr))
            assert np.isclose(100*(tr['added']-tr['removed'])/len(a)/len(y),ss[2][0]['within']-ss[1][0]['within'])
            for name,u,v in [('selection',ss[0],ss[1]),('correction',ss[1],ss[2])]:
                # Resample each query with all 30 predictions and the same weights across all settings.
                dif=v[1]-u[1]
                dist=W@dif.T
                for j,metric in enumerate(['macro','flip','within','kappa']):
                    if j==3:
                        lo,hi=jack(v[2]-u[2]); ql=qh=''
                    else:
                        ql,qh=np.quantile(dist[:,j],[.025,.975])
                        if j==0:
                            diff=acc_per_draw(v[3],y)-acc_per_draw(u[3],y)
                        elif j==1:
                            diff=((v[3][a]!=v[3][b]).mean(1)-(u[3][a]!=u[3][b]).mean(1))*100
                        else:
                            def within(s):return ((s[a]+s[b])==1).mean(1)
                            diff=(within(v[-1])-within(u[-1]))*100
                        lo,hi=jack((diff[a]+diff[b])/2 if j==0 else diff)
                    effects.append(dict(split=d,model=model,contrast=name,metric=metric,delta=v[0][metric]-u[0][metric],round_l95=lo,round_h95=hi,query_l95=ql,query_h95=qh))
    write('aggregates.csv',totals)
    write('effects.csv',effects)
    write('transitions.csv',transitions)
    persistence=[]
    for d in ['wild','doc']:
        data=np.load(base/f'{d}.npz')
        for model in ['zs','lp','tip']:
            for prev,next_ in [('_random',''),('','_crop'),('_random','_crop')]:
                x=(data[model+prev]!=data['y']).all(0)
                z=(data[model+next_]!=data['y']).all(0)
                persistence.append(dict(split=d,model=model,first=model+prev,second=model+next_,both=(x&z).sum(),exited=(x&~z).sum(),entered=(~x&z).sum(),before=x.sum(),after=z.sum()))
    write('persistent.csv',persistence)
if __name__=='__main__':main()

