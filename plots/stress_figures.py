"""Draw utility and reporting perturbations from per-source and aggregate metrics."""
import argparse
import json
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
    frame=pd.read_csv(data/'firmware_stress_pp.csv')
    cfg=json.loads((data/'stress_figure_config.json').read_text(encoding='utf8'))
    methods=cfg['methods']
    names=[cfg['labels'][m] if m!='optimal_diff' else 'WT' for m in methods]
    fig,axes=plt.subplots(2,3,figsize=(7.1,2.92),gridspec_kw={'height_ratios':[1.52,1]},dpi=170)
    fig.subplots_adjust(left=.075,right=.99,bottom=.095,top=.814,wspace=.235,hspace=.16)
    x=np.arange(len(names))
    for j,(key,title) in enumerate([('offset','10° rotation'),('jitter','Phase swap'),('counter','Counter filter')]):
        q=frame.loc[frame.scenario==key].set_index('method').loc[methods]
        a,b=axes[:,j]
        for ax in [a,b]:
            ax.set_xlim(-.56,4.56)
            ax.axvspan(3.52,4.55,color='#eef2f8',lw=0,zorder=-2)
            ax.axhline(0,lw=.7,color=ink,zorder=3)
            grid(ax)
            ax.spines['bottom'].set_visible(False)
            ax.tick_params(axis='x',length=0,pad=2.6)
            ax.tick_params(axis='y',pad=2.6)
        a.set_title(title,pad=4,fontweight='bold')
        a.bar(x-.185,q.auc,width=.362,color='#377aae',edgecolor='#1e528a',lw=.35,label='ΔAUROC × 100')
        a.bar(x+.185,q.tpr,width=.362,color='#ec925c',edgecolor='#b95a21',lw=.35,label='ΔTPR (pp)')
        b.bar(x,q.fpr,width=.59,color='#3c9f91',edgecolor='#147366',lw=.35,label='ΔFPR (pp)')
        a.set_xticks([])
        b.set_xticks(x,names)
        b.get_xticklabels()[-1].set_fontweight('bold')
        if j==0:
            a.set_ylabel('Ranking / TPR',labelpad=1.7)
            b.set_ylabel('FPR (pp)',labelpad=1.7)
        if j!=1:a.set(ylim=(-24.4,1.45),yticks=[-20,-15,-10,-5,0])
        else:a.set(ylim=(-6.73,.53),yticks=[-6,-4,-2,0])
        if j==0:b.set(ylim=(-1.48,5.3),yticks=[-1,0,2,4])
        elif j==1:b.set(ylim=(-.065,.033),yticks=[-.06,-.03,0,.03],yticklabels=['−.06','−.03','0','.03'])
        else:b.set(ylim=(-.66,.625),yticks=[-.6,-.3,0,.3],yticklabels=['−.6','−.3','0','.3'])
        for axis,metric in ((a,'tpr'),(b,'fpr')):
            v=q.iloc[-1][metric]
            yoff=-3 if v<0 else 3
            lab=f'{v:+.2f}'.replace('-','−')
            pos=4.18 if axis==a else 4
            axis.annotate(lab,(pos,v),xytext=(-4 if axis==a else 0,yoff),textcoords='offset points',
                          ha='center',va='bottom' if yoff>0 else 'top',
                          color=('#9e471c' if axis==a else '#156d60'),fontsize=8.7,fontweight='bold')
        for ax in (a,b):ax.spines['left'].set_linewidth(.5)
    h=a.get_legend_handles_labels()[0]+b.get_legend_handles_labels()[0]
    fig.legend(handles=h,ncol=3,loc='upper center',bbox_to_anchor=(.52,1.025),columnspacing=1.95,handlelength=1.48)
    export(fig,folder,'firmware_stress')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-values',dest='data',type=Path,required=True)
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    utility(args.data,args.folder)
    stress(args.data,args.folder)
