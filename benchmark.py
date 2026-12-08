"""Enumerate all subsets using the primary outer partition."""
from itertools import combinations
import sys,zipfile,time
from analysis_ga import select
import pandas as pd
import numpy as np
from pathlib import Path
from analysis_ga import moments,predict
from sklearn.model_selection import KFold
def run(archive,out):
    out=Path(out)
    masks=pd.read_csv(out/'masks.csv').fillna('')
    history=[]
    with zipfile.ZipFile(archive) as z:
        for course,code in [('Mathematics','mat'),('Portuguese','por')]:
            d=pd.read_csv(z.open('student-'+code+'.csv'),sep=';')
            for stage,grades in [('Background',[]),('Period 1',['G1']),('Period 2',['G1','G2'])]:
                names=list(d.select_dtypes('number').drop(columns=['G1','G2','G3','absences']))+grades
                x=d[names].to_numpy(float);y=d.G3.to_numpy(float)
                for fold,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=42).split(x)):
                    inn=[moments(x,y,tr[a],tr[b]) for a,b in KFold(3,shuffle=True,random_state=17).split(tr)]
                    outer=moments(x,y,tr,te)
                    row=masks.query('course==@course and stage==@stage and fold==@fold and seed==42 and design=="CV"').iloc[0]
                    g=np.isin(names,row.variables.split('|'))
                    base=np.mean([np.abs(predict(m,g)-m[-1]).mean() for m in inn])
                    t=time.perf_counter()
                    ga=select(inn,len(names),100+fold)
                    ga_sec=time.perf_counter()-t
                    assert np.array_equal(g,ga)
                    t=time.perf_counter()
                    best={}
                    for k in range(len(names)+1):
                        allidx=np.array(list(combinations(range(len(names)),k)),dtype=int)
                        for idx in np.array_split(allidx,max(1,(len(allidx)+63)//64)):
                            losses=np.zeros(len(idx))
                            for gram,rhs,test,avg,target in inn:
                                beta=np.linalg.solve(gram[idx[:,:,None],idx[:,None,:]],rhs[idx][...,None])[...,0] if k else np.zeros((1,0))
                                est=np.einsum('tbi,bi->tb',test[:,idx],beta)+avg
                                losses+=np.abs(est.clip(0,20)-target[:,None]).mean(0)/3
                            i=losses.argmin()
                            for cost in [0,.02,.05,.1]:
                                score=losses[i]+k*cost
                                if cost not in best or score<best[cost][0]:best[cost]=(score,idx[i].copy())
                    print(course,stage,fold,ga_sec,time.perf_counter()-t,flush=True)
                    assert abs(base+.02*g.sum()-best[.02][0])<1e-8
                    for cost,(score,idx) in best.items():
                        bits=np.isin(np.arange(len(names)),idx)
                        err=np.abs(predict(outer,bits)-y[te])
                        history.append([course,stage,fold,cost,len(idx),score,base+cost*g.sum()-score,err.mean(),len(te),'|'.join(np.array(names)[bits])])
    pd.DataFrame(history,columns='course stage fold cost size objective gap mae count variables'.split()).to_csv(out/'timed_exact.csv',index=False)
if __name__=='__main__':run(*sys.argv[1:])
