import io, zipfile, sys, json
from collections import Counter
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def moments(x,y,tr,te):
    a=x[tr]
    mu=a.mean(0)
    sd=a.std(0)
    sd[sd==0]=1
    z=(a-mu)/sd
    return z.T@z+10*np.eye(z.shape[1]),z.T@(y[tr]-y[tr].mean()),(x[te]-mu)/sd,y[tr].mean(),y[te]

def predict(m,bits):
    gram,rhs,test,avg,_=m
    return np.clip(avg+test[:,bits]@np.linalg.solve(gram[np.ix_(bits,bits)],rhs[bits]),0,20)

def select(inner,p,seed):
    rng=np.random.default_rng(seed)
    pop=[rng.random(p)<.35 for _ in range(24)]
    cache={}
    def loss(b):
        k=tuple(b)
        if k not in cache:
            cache[k]=np.mean([np.abs(predict(m,b)-m[-1]).mean() for m in inner])+.02*b.sum()
        return cache[k]
    for _ in range(15):
        pop.sort(key=loss)
        children=pop[:2]
        while len(children)<24:
            a,b=[min([pop[i] for i in rng.integers(24,size=3)],key=loss) for _ in range(2)]
            child=np.where(rng.random(p)<.5,a,b)^(rng.random(p)<1/p)
            children.append(child)
        pop=children
    return min(pop,key=loss)

def run(df,grades):
    names=list(df.select_dtypes('number').drop(columns=['G3','absences']+([] if grades else ['G1','G2'])))
    x=df[names].to_numpy(float)
    y=df.G3.to_numpy(float)
    preds=np.zeros((3,len(y)))
    masks=[]
    for i,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=42).split(x)):
        inner=[moments(x,y,tr[a],tr[b]) for a,b in KFold(3,shuffle=True,random_state=17).split(tr)]
        bits=select(inner,len(names),100+i)
        masks.append(list(np.array(names)[bits]))
        m=moments(x,y,tr,te)
        preds[:,te]=[np.full(len(te),np.median(y[tr])),predict(m,np.ones(len(names),bool)),predict(m,bits)]
    return dict(names=names,masks=masks,metrics=[[mean_absolute_error(y,v),mean_squared_error(y,v)**.5,r2_score(y,v)] for v in preds])
if __name__=='__main__':
    with zipfile.ZipFile(sys.argv[1]) as outer,zipfile.ZipFile(io.BytesIO(outer.read('student.zip'))) as data:
        results={}
        for subject in ['mat','por']:
            df=pd.read_csv(data.open('student-'+subject+'.csv'),sep=';')
            for grades in [False,True]:
                results[subject+str(grades)]=run(df,grades)
    print(json.dumps(results,indent=2))
