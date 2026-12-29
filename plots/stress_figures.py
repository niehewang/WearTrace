"""Draw utility and reporting perturbations from per-source and aggregate metrics."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from panel_figures import plt, Line2D, Patch, grid, export, sets, ink, gray

def utility(data,folder):
    points=pd.read_csv(data/'utility_attribution.csv')
    children=['orig','q8','q4','ft','n10','p30','p50','distill']
    short=['Base','Q8','Q4','FT','Noise','P30','P50','KD']
    x=np.arange(8)
    fig,axes=plt.subplots(2,2,figsize=(7.1,3.81),dpi=170)
    fig.subplots_adjust(left=.071,right=.99,top=.866,bottom=.075,wspace=.126,hspace=.31)
    for i,(ax,(key,name)) in enumerate(zip(axes.flat,sets.items())):
        q=points[points.dataset==int(key)]
        ax.set(xlim=(-.32,7.35),ylim=(-.01,1.052),xticks=x,xticklabels=short,yticks=[0,.25,.50,.75,1])
        ax.set_yticklabels(['0','.25','.50','.75','1'])
        ax.set_title(name,pad=3.5,fontweight='bold')
        ax.tick_params(axis='x',length=0,pad=3)
        if i%2==0:ax.set_ylabel('Score',labelpad=2)
        ax.axvspan(6.57,7.35,facecolor='#f6f0e8',zorder=-2)
        grid(ax)
        ax.axhline(.5,color=gray,lw=.7,ls=(0,(2,3)))
        for col,label,c,marker in [('auc','Matched AUROC','#145d99','o'),('macro','Balanced accuracy','#b9522b','s')]:
            g=q.pivot(index=['arch','owner'],columns='child',values=col)[children].to_numpy()
            assert g.shape==(16,8) and np.isfinite(g).all()
            low,high=np.quantile(g,[.25,.75],axis=0)
            ax.fill_between(x,low,high,facecolor=c,alpha=.19)
            ax.plot(x,g.T,color=c,ls='-',lw=.41,alpha=.22)
            ax.plot(x,g.mean(axis=0),lw=1.45,ls='-',color=c,marker=marker,ms=4,mec='white',mew=.44,label=label)
    h,_=ax.get_legend_handles_labels()
    h.extend([Line2D([],[],color=gray,lw=.62,label='Single source'),
              Patch(facecolor='#c6d5df',label='Middle 50%')])
    fig.legend(handles=h,ncol=4,columnspacing=1.35,loc='upper center',bbox_to_anchor=(.51,1.015),handlelength=1.55)
    export(fig,folder,'utility_attribution')

def stress(data,folder):
    """Matched ROC curves. Linear ties and both sides of each jump are retained."""
    frame=pd.read_csv(data/'matched_roc.csv',float_precision='round_trip')
    delta=pd.read_csv(data/'firmware_stress_pp.csv',float_precision='round_trip').set_index(['method','scenario'])
    specs=[('optimal_diff','WearTrace','#00756F','-','o'),('fbi','FBI','#2461AC',(0,(5,1.25)),'s'),
           ('it','IT','#CA571E',(0,(3,1,1,1)),'^'),('akh','AKH','#8452A4',(0,(1.4,1.2)),'D'),
           ('sac','SAC','#946600',(0,(4,1.1,1.2,1.2)),'v')]
    panels=[('nominal','Nominal'),('offset','10° rotation'),('jitter','Phase swap'),('counter','Counter filter')]
    fig,axes=plt.subplots(1,4,figsize=(7.1,2.48),dpi=165)
    fig.subplots_adjust(left=.062,right=.986,wspace=.109,top=.771,bottom=.163)
    ref=frame.loc[frame.scenario=='nominal'].groupby('method')[['auc','operating_tpr','operating_fpr']].first()
    assert len(frame)==1000
    for j,(ax,(key,title)) in enumerate(zip(axes,panels)):
        ax.set_title(title,pad=4.1,fontweight='bold',fontsize=9.55)
        ax.set(xlim=(-.014,1.012),ylim=(-.014,1.022),xticks=np.arange(0,1.01,.25),yticks=np.arange(0,1.01,.25))
        ax.set_xticklabels(['0','.25','.50','.75','1'])
        ax.set_yticklabels(['0','.25','.50','.75','1'])
        if j:ax.tick_params(axis='y',labelleft=False)
        else:ax.set_ylabel('True positive rate',labelpad=2.6)
        ax.set_axisbelow(True)
        ax.grid(color='#D8E0E7',lw=.4)
        ax.plot([0,1],[0,1],color='#708392',lw=.75,ls=(0,(2.5,2.1)))
        for rank,(m,name,color,style,marker) in enumerate(specs):
            q=frame.loc[(frame.scenario==key)&(frame.method==m)]
            x,y=q.fpr.to_numpy(),q.tpr.to_numpy()
            np.testing.assert_allclose(x,np.repeat(np.arange(25)/24,2),atol=1e-12)
            assert np.all(np.diff(y)>=0) and y[0]==0 and y[-1]==1
            area=((y[1:]+y[:-1])*np.diff(x)/2).sum()
            np.testing.assert_allclose(area,q.auc,atol=1e-12,rtol=0)
            values=q[['auc','operating_tpr','operating_fpr']].iloc[0].to_numpy()
            np.testing.assert_allclose(100*(values-ref.loc[m].to_numpy()),
                                       delta.loc[(m,key),['auc','tpr','fpr']].to_numpy(),atol=1e-11,rtol=0)
            if not rank:
                ax.fill_between(x,x,y,color='#DBF0EB',alpha=.61,lw=0,zorder=.4)
                ax.text(.944,.164,f'{area:.4f}',color=color,ha='right',fontsize=10.15,fontweight='bold')
                ax.text(.944,.05,'WT AUROC',color=color,ha='right',fontsize=8.7)
            ax.plot(x,y,color=color,ls=style,lw=1.58 if not rank else 1.13,zorder=8-rank,
                    marker=marker,ms=3.4,mfc=color,mec='white',mew=.35,markevery=[5+rank*2,21+rank*2,37+rank*2])
    handles=[Line2D([],[],lw=1.48 if m=='optimal_diff' else 1.16,color=c,ls=sty,
                             marker=k,ms=3.6,label=n) for m,n,c,sty,k in specs]
    handles.append(Line2D([],[],color='#708392',ls=(0,(2.5,2.1)),lw=.78,label='Chance'))
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.52,.997),ncol=6,
               handlelength=2.0,columnspacing=1.32,fontsize=9.05)
    fig.text(.525,.012,'False positive rate',ha='center',va='bottom',fontsize=9.2)
    export(fig,folder,'firmware_stress')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-values',dest='data',type=Path,required=True)
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    utility(args.data,args.folder)
    stress(args.data,args.folder)
