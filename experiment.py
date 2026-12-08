"""Usage: python experiment.py student.zip output_directory"""
import sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from analysis_ga import moments, predict, select

def study(data, course, output):
    predictions, masks = [], []
    base = list(data.select_dtypes('number').drop(columns=['absences','G1','G2','G3']))
    y = data.G3.to_numpy(float)
    for stage, names in [('Background',base),('Period 1',base+['G1']),('Period 2',base+['G1','G2'])]:
        x=data[names].to_numpy(float)
        for design,seed in [('CV',42),('CV',73),('CV',109),('School',42)]:
            splits = KFold(5,shuffle=True,random_state=seed).split(x) if design=='CV' else [(np.where(data.school!=s)[0],np.where(data.school==s)[0]) for s in ['GP','MS']]
            for fold,(tr,te) in enumerate(splits):
                inner=[moments(x,y,tr[a],tr[b]) for a,b in KFold(3,shuffle=True,random_state=17).split(tr)]
                m=moments(x,y,tr,te)
                bits=select(inner,len(names),100+fold)
                model={'Median':np.full(len(te),np.median(y[tr])),'Ridge':predict(m,np.ones(len(names),bool)),'GA':predict(m,bits)}
                if stage!='Background':
                    model['Persistence']=data.iloc[te]['G1' if stage=='Period 1' else 'G2'].to_numpy(float)
                masks.append(dict(course=course,stage=stage,design=design,seed=seed,fold=fold,n=int(bits.sum()),variables='|'.join(np.array(names)[bits])))
                for method,values in model.items():
                    predictions.extend(dict(course=course,stage=stage,design=design,seed=seed,fold=fold,row=int(idx),school=data.school.iloc[idx],actual=y[idx],method=method,estimate=v) for idx,v in zip(te,values))
    return predictions,masks
def main(archive,dest):
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    preds=[];masks=[]
    with zipfile.ZipFile(archive) as z:
        for course,code in [('Mathematics','mat'),('Portuguese','por')]:
            d=pd.read_csv(z.open('student-'+code+'.csv'),sep=';')
            pp,mm=study(d,course,dest);preds.extend(pp);masks.extend(mm)
    pd.DataFrame(preds).to_csv(dest/'predictions.csv',index=False)
    pd.DataFrame(masks).to_csv(dest/'masks.csv',index=False)
if __name__=='__main__':main(*sys.argv[1:])
