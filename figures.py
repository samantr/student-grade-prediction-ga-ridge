"""Run after experiment.py and exact.py: python figures.py student.zip out"""
import sys,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
stages=['Background','Period 1','Period 2']
courses=['Mathematics','Portuguese']
colors=['#325b87','#c5682d','#267b71','#765394']
def main(archive,out):
    out=Path(out)
    with zipfile.ZipFile(archive) as z: data={c:pd.read_csv(z.open('student-'+s+'.csv'),sep=';') for c,s in zip(courses,['mat','por'])}
    p=pd.read_csv(out/'predictions.csv')
    p['error']=p.estimate-p.actual;p['ae']=p.error.abs()
    a=p.query('design=="CV" and seed==42')
    m=pd.read_csv(out/'masks.csv').fillna('')
    e=pd.read_csv(out/'exact.csv')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.labelcolor':'#263645','figure.facecolor':'white'})
    def pair():
        return plt.subplots(1,2,figsize=(8,3.6),layout='constrained')
    def save(f,n):
        f.savefig(out/f'figure{n}.png',dpi=(900 if n in (2,5,6) else 600));plt.close(f)
    f,axs=pair()
    for ax,(c,d) in zip(axs,data.items()):
        v=d.G3.value_counts().reindex(range(21),fill_value=0)
        ax.bar(v.index,100*v/len(d),color=colors[0]);ax.set(title=c,xlabel='Final grade',ylabel='Course records (%)',ylim=(0,20),xticks=[0,5,10,15,20])
    save(f,1)
    f,axs=plt.subplots(1,2,figsize=(6.6,3),layout='constrained')
    for ax,(c,d) in zip(axs,data.items()):
        ct=pd.crosstab(d.G2,d.G3).reindex(index=range(21),columns=range(21),fill_value=0)
        im=ax.imshow(ct.T,origin='lower',cmap='Blues',norm=PowerNorm(.5,vmin=0,vmax=65),extent=(-.5,20.5,-.5,20.5))
        ax.plot([0,20],[0,20],':',color='#bb4d13',lw=1.3);ax.set(title=c,xlabel='Period 2 grade',ylabel='Final grade',xticks=[0,5,10,15,20],yticks=[0,5,10,15,20])
    f.colorbar(im,ax=axs,label='Records');save(f,2)
    f,axs=pair()
    for ax,c in zip(axs,courses):
        for j,method in enumerate(['GA','Ridge','Persistence','Median']):
            q=a.query('course==@c and method==@method').groupby('stage').ae.mean().reindex(stages)
            ax.plot(range(3),q,marker=['o','s','^','x'][j],ls=['-','--','-.',':'][j],c=colors[j],label=method)
        ax.set(title=c,xticks=range(3),xticklabels=stages,ylabel='MAE (grade points)',ylim=(0,3.7));ax.legend(fontsize=8)
    save(f,3)
    f,axs=pair()
    for ax,c in zip(axs,courses):
        for j,s in enumerate(stages):
            g=np.sort(a.query('course==@c and stage==@s and method=="GA"').ae)
            ax.step(g,np.arange(1,len(g)+1)/len(g),where='post',color=colors[j],label=s)
        ax.set(title=c,xlabel='Absolute error (points)',ylabel='Proportion at or below error',xlim=(0,12),ylim=(0,1.03));ax.legend(fontsize=8)
    save(f,4)
    f,axs=plt.subplots(1,2,figsize=(6.6,4.4),layout='constrained')
    names=['age','Medu','Fedu','traveltime','studytime','failures','famrel','freetime','goout','Dalc','Walc','health','G1','G2']
    for ax,c in zip(axs,courses):
        mat=np.array([[sum(v in mask.split('|') for mask in m.query('design=="CV" and course==@c and stage==@s').variables) for s in stages] for v in names],float)
        mat[-2:,0]=np.nan;mat[-1,1]=np.nan
        ax.imshow(mat,cmap='GnBu',vmin=0,vmax=15,aspect='auto')
        for (i,j),val in np.ndenumerate(mat):
            ax.text(j,i,'—' if np.isnan(val) else str(int(val)),ha='center',va='center',color='white' if val>=9 else '#132632',fontsize=10)
        ax.set(title=c,xticks=range(3),xticklabels=['Bkgd.','P1','P2'],yticks=range(len(names)),yticklabels=names)
    save(f,5)
    f,axs=plt.subplots(1,2,figsize=(6.6,3),layout='constrained')
    for ax,c in zip(axs,courses):
        for j,s in enumerate(stages):
            g=e.query('course==@c and stage==@s').groupby('cost')['size'].mean()
            ax.plot(g.index,g,marker=['o','s','^'][j],ls=['-','--',':'][j],color=colors[j],label=s)
        ax.set(title=c,xlabel='Penalty per field (grade points)',ylabel='Mean subset size',ylim=(0,8),xticks=[0,.02,.05,.10]);ax.legend(fontsize=8)
    save(f,6)
    f,axs=pair()
    for ax,c in zip(axs,courses):
        for j,(design,site) in enumerate([('CV',None),('School','GP'),('School','MS')]):
            g=p.query('course==@c and seed==42 and design==@design and method=="GA"')
            if site:g=g[g.school==site]
            ax.bar(np.arange(3)+(j-1)*.25,g.groupby('stage').ae.mean().reindex(stages),width=.24,color=colors[j],label=site or 'Pooled CV')
        ax.set(title=c,xticks=range(3),xticklabels=stages,ylabel='MAE (grade points)',ylim=(0,4));ax.legend(fontsize=8)
    save(f,7)
if __name__=='__main__':main(*sys.argv[1:])
