"""Rebuild WearTrace data-bearing artwork from compact CSV / JSON files."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import scienceplots
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle,Patch
from matplotlib.ticker import MaxNLocator,FuncFormatter
from matplotlib import font_manager
plt.style.use(['science','ieee'])
family=next((f for f in ('Times New Roman','Liberation Serif','DejaVu Serif') if f in {v.name for v in font_manager.fontManager.ttflist}), 'serif')
ink='#122E46';sea='#007369';blue='#265D99';rust='#BD511B';grape='#783D84';gray='#557586';gold='#966800'
rule='#D2DDE3'
mpl.rcParams.update({'text.usetex':False,'font.family':family,'font.size':9.1,
'axes.labelsize':9.1,'axes.titlesize':9.5,'legend.fontsize':9.0,'xtick.labelsize':8.8,'ytick.labelsize':8.8,
'axes.edgecolor':gray,'axes.labelcolor':ink,'axes.linewidth':.58,'text.color':ink,'xtick.color':ink,'ytick.color':ink,
'xtick.minor.visible':False,'ytick.minor.visible':False,'xtick.top':False,'ytick.right':False,
'xtick.direction':'in','ytick.direction':'in','xtick.major.size':2.4,'ytick.major.size':2.4,'xtick.major.pad':3,
'ytick.major.pad':3,'legend.frameon':False,'legend.handletextpad':.38,'hatch.linewidth':.4,'savefig.bbox':None,
'savefig.pad_inches':0,'svg.fonttype':'none','pdf.fonttype':42,'ps.fonttype':42,'savefig.transparent':False,
'pdf.use14corefonts':False,'axes.spines.right':False,'axes.spines.top':False,'lines.solid_capstyle':'round'})
styles=[('optimal_diff','WearTrace',sea,'o','-'),('signedmean_diff','Signed mean',grape,'D','--'),
        ('akh','AKH',blue,'s','-.'),('fbi','FBI',rust,'^','-'),('sac','SAC',gray,'v',':'),('it','IT',gold,'X','--')]
sets={'256':'DSADS','319':'MHEALTH','341':'HAPT','507':'WISDM'}
def grid(ax):
    ax.grid(axis='y',lw=.4,color=rule)
    ax.set_axisbelow(True)
def export(fig,out,name):
    out.mkdir(exist_ok=True,parents=True)
    fig.canvas.draw()
    ren=fig.canvas.get_renderer()
    for t in fig.findobj(mpl.text.Text):
        if any(t is tick.label1 and not ax.get_xlim()[0] <= tick.get_loc() <= ax.get_xlim()[1] for ax in fig.axes for tick in ax.xaxis.get_major_ticks()):continue
        if not t.get_visible() or not t.get_text():continue
        if not t.axes and t.get_position()==(0,0) and t.get_text()=='':continue
        e=t.get_window_extent(ren)
        if e.width and e.height and not (e.x0>=-1 and e.x1<=fig.bbox.width+1 and e.y0>=-1 and e.y1<=fig.bbox.height+1):
            print('Inspect',name,t.get_text(),[round(v) for v in e.extents],fig.bbox.extents)
    fig.savefig(out/(name+'.pdf'),metadata=dict(CreationDate=None,ModDate=None))
    fig.savefig(out/(name+'.svg'))
    plt.close(fig)
def budget(data,out):
    q=pd.read_csv(data/'budget.csv')
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.02),dpi=160)
    fig.subplots_adjust(left=.057,right=.992,top=.76,bottom=.209,wspace=.138)
    for ax,(field,title) in zip(axes,[('auc','Matched AUROC'),('tpr','Detection at the calibrated threshold (%)')]):
        grid(ax)
        for i,(key,name,color,mark,ls) in enumerate(styles):
            rows=q[q.method==key].sort_values('k')
            x=rows.k.to_numpy()*10
            y=rows[field].to_numpy()*(100 if field=='tpr' else 1.)
            ln,=ax.plot(x,y,ls,color=color,marker=mark,label=name,lw=1.55 if i==0 else 1.1,ms=4.3 if i<2 else 3.9,
                        markerfacecolor=color if i==0 else 'white',markeredgewidth=.95,zorder=10-i)
            assert np.allclose(ln.get_ydata(),y)
        ax.set(xlim=(6,124),xticks=x,xlabel='Replay duration (s)')
        ax.set_title(title,fontweight='bold',pad=4)
        if field=='tpr':ax.set(ylim=(-2,102),yticks=[0,25,50,75,100])
        else:ax.set(ylim=(min(.45,np.floor(q.auc.min()*10)/10),1.017),yticks=[.5,.6,.7,.8,.9,1])
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.51,1.015),
               handlelength=2.4,columnspacing=1.32,ncol=6,borderaxespad=0)
    export(fig,out,'budget')
def slack(data,out):
    """Exact weighted survival functions of raw margins. Ties fail the test."""
    q=pd.read_csv(data/'slack.csv',float_precision='round_trip')
    ns=q.groupby('kind')['count'].sum().to_dict()
    assert ns=={'independent':9216,'q4':384,'p30':384,'ft':384}
    x=np.unique(np.r_[-125.,q.gap.to_numpy(),0.,100.])
    assert x[0]==-125 and x[-1]==100
    def survival(key):
        g=q.loc[q.kind==key].groupby('gap')['count'].sum().reindex(x,fill_value=0)
        return 100*(1-g.cumsum().to_numpy()/g.sum())
    d=np.array([survival(k) for k in ['q4','p30','ft']])
    derived=d.mean(axis=0)
    negative=survival('independent')
    i=int(np.where(x==0)[0][0])
    np.testing.assert_allclose([derived[i],negative[i],derived[i-1]],
                               100*np.array([829/1152,241/9216,925/1152]))
    teal='#007A72';maroon='#B25328';band='#A7DED4'
    fig,ax=plt.subplots(figsize=(3.47,2.05),dpi=180)
    fig.subplots_adjust(left=.151,right=.979,top=.824,bottom=.204)
    grid(ax)
    ax.set(xlim=(-125,100),ylim=(-1,102),xticks=[-120,-80,-40,0,40,80],yticks=[0,25,50,75,100])
    ax.set_ylabel('Trigger rate (%)',labelpad=2)
    ax.set_xlabel('Shift in threshold (report equivalents)',labelpad=1.6)
    ax.fill_between(x,d.min(axis=0),d.max(axis=0),step='post',color=band,lw=.4,edgecolor='#6FBDAC')
    ax.fill_between(x,0,negative,step='post',color='#FBE0CD',lw=0,alpha=.72)
    ax.axvline(0,ls=(0,(2,2)),color=ink,lw=.8)
    for y,c,m,loc,ls in [(derived,teal,'o',(52,83),'-'),(negative,maroon,'s',(-52,14.6),(0,(3,1.25)))]:
        ax.step(x,y,where='post',lw=1.42,color=c,ls=ls)
        ax.scatter(0,y[i],s=24,edgecolor="white",linewidth=.45,marker=m,color=c,zorder=5)
        ax.annotate(f'{y[i]:.2f}%',(0,y[i]),xytext=loc,va='center',ha='center',fontsize=9,
                    fontweight='bold',color=c,arrowprops=dict(arrowstyle='-',lw=.72,color=c,shrinkB=3))
    ax.scatter(0,derived[i-1],s=21,color='white',edgecolor=teal,linewidth=.96,zorder=6)
    ax.annotate('96 ties',(0,.5*(derived[i-1]+derived[i])),xytext=(-36,71),ha='center',va='center',
                fontsize=8.7,color=ink,arrowprops=dict(arrowstyle='-',lw=.67,color=ink,shrinkB=2))
    h=[Line2D([],[],color=teal,ls='-',lw=1.45,marker='o',ms=3.3,label='Derived'),
       Line2D([],[],color=maroon,ls=(0,(3,1.25)),lw=1.4,marker='s',ms=3.2,label='Independent'),
       Patch(facecolor=band,edgecolor='#6FBDAC',lw=.4,label='Update range')]
    fig.legend(handles=h,ncol=3,columnspacing=.76,loc='upper center',bbox_to_anchor=(.52,1.028),
               handletextpad=.35,handlelength=1.33,fontsize=8.75)
    export(fig,out,'slack')
def trace(data,out):
    source=json.loads((data/'traces.json').read_text())
    rows=[s for s in source if 'extra' not in s['kind']]
    extras=[s for s in source if 'extra' in s['kind']]
    assert len(rows)==2
    for no,col in enumerate([rows,extras]):
        if not col:continue
        fig=plt.figure(figsize=(3.55*len(col),2.68),dpi=150)
        colors=[('#c6def6','#345f92'),('#fac399','#9d4e28'),('#a5dfd1','#13655d'),
                ('#d5caf1','#685497'),('#f5db87','#866315'),('#f5beca','#943c60'),
                ('#bbdba6','#315a29'),('#bad1ec','#354d88')]
        for i,r in enumerate(col):
            n=len(col);u=(i+.158)/n;w=.815/n
            top=fig.add_axes([u,.61,w,.272]);strip=fig.add_axes([u,.135,w,.359])
            hz=r['hz'];wave=np.array(r['wave']);t=np.arange(wave.shape[1])/hz
            for j,c in enumerate([blue,rust,sea]):
                top.plot(t,wave[j],color=c,lw=.75,label='xyz'[j])
            top.set(xlim=(0,10),xticks=np.arange(0,11,2))
            top.yaxis.set_major_locator(MaxNLocator(3))
            top.set_ylabel('Accel. (SD)',labelpad=2)
            grid(top)
            axis,deg=r['mount']
            view='as recorded' if not deg else f"{'xyz'[axis]} {deg:+}°".replace('-','−')
            source_name=sets[r['dataset']]+' · '+('CNN' if r['arch']=='cnn' else 'Residual')
            top.set_title(source_name+' · '+view+' · '+f"AUROC {r['auc']:.3f}",fontsize=9.3,pad=4,fontweight='bold')
            z=np.array(r['original']+r['rotated'])
            syms=list(dict.fromkeys(z.ravel()))
            assert len(syms)<=len(colors)
            for l,row in enumerate(z):
                yy=(5-l)+(.47 if l<3 else 0)
                idx=np.flatnonzero(np.r_[True,row[:-1]!=row[1:],True])
                for a,b in zip(idx,idx[1:]):
                    cc,rim=colors[syms.index(row[a])]
                    strip.add_patch(Rectangle((a+.51,yy+.056),b-a-.02,.88,facecolor=cc,edgecolor='white',lw=.42))
                    strip.plot([a+.55,b+.45],[yy+.073]*2,ls='-',lw=.72,color=rim,solid_capstyle='butt')
                    strip.text((a+b+1)/2,yy+.50,chr(65+syms.index(row[a])),ha='center',va='center',color=ink,fontsize=8.9,fontweight='bold')
            strip.set_xlim(.5,16.5);strip.set_ylim(0,6.47)
            strip.set_yticks([5.97,4.97,3.97,2.5,1.5,.5],['Source','4-bit','Peer']*2)
            strip.tick_params(axis='y',length=0,pad=3)
            strip.set_xticks([1,4,8,12,16]);strip.set_xlabel('Published report index',labelpad=1.6)
            strip.tick_params(axis='x',direction='out',pad=1.3)
            for j,tag in enumerate(('Base','View')):
                strip.text(-.16,[.77,.23][j],tag,rotation=90,ha='center',va='center',transform=strip.transAxes,fontweight='bold',fontsize=8.8)
            strip.spines['left'].set_visible(False)
            top.set_xlabel('Time (s)',labelpad=0)
            fig.text((i+.5)/n,.992,'',va='top')
        fig.legend(*top.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,1.035),
                   ncol=3,handlelength=1.5,columnspacing=1.6)
        export(fig,out,'traces' if not no else 'traces_extra')
def design(data,out):
    d=pd.read_csv(data/'design.csv',float_precision='round_trip').query('k==4').copy()
    assert len(d)==64 and (d.upper >= d.margin).all()
    fig=plt.figure(figsize=(7.1,2.68),dpi=170)
    marks=['o','s','^','D']
    colors=['#2672ad','#e37638','#198b79','#815eaa']
    handles=[]
    for j,(key,ytitle,title,lim,ticks) in enumerate([
        ('dc','Development gap','Simulated updates and peers',(0,125),np.arange(0,121,20)),
        ('test_gap','Held-out gap','Derivatives and independent models',(-90,100),np.arange(-80,81,40))]):
        left=.074+.499*j
        ax=fig.add_axes([left,.163,.352,.609])
        freq=fig.add_axes([left+.359,.163,.056,.609],sharey=ax)
        ax.set(xlim=(17,67),xticks=[20,30,40,50,60],ylim=lim,yticks=ticks)
        ax.set_ylabel(ytitle+' (reports)',labelpad=2)
        ax.set_xlabel('Selection margin (reports)',labelpad=1.5)
        ax.set_title(title,pad=4.5,fontweight='bold')
        grid(ax)
        if j:
            ax.axhspan(0,lim[1],facecolor='#eaf6f3',zorder=-3)
            ax.axhspan(lim[0],0,facecolor='#fff3ea',zorder=-3)
            ax.axhline(0,lw=.86,color=ink,ls='--',zorder=2)
            for y,n,msg,c in [(82,(d[key]>0).sum(),'separated',sea),(-75,(d[key]<=0).sum(),'overlap',rust)]:
                ax.text(19,y,f'{n} {msg}',va='center',fontsize=9,color=c,fontweight='bold')
        else:
            ax.fill_between([17,67],[17,67],125,facecolor='#f1f6fc',zorder=-3)
            ax.plot([17,67],[17,67],color=gray,ls='--',lw=.85)
            ax.text(65,31,'Gap = margin',ha='right',color=gray)
        for i,(k,name) in enumerate(sets.items()):
            a=d[d.dataset==int(k)]
            h=ax.scatter(a.margin,a[key],s=25 if i!=2 else 32,marker=marks[i],color=colors[i],
                         edgecolors='white',alpha=.87,linewidths=.45,label=name,zorder=3)
            if not j:handles.append(h)
        bins=np.arange(0,131,10) if not j else np.arange(-90,101,10)
        freq.hist([d.loc[d.dataset==int(k),key] for k in sets],bins=bins,orientation='horizontal',
                  color=colors,stacked=True,edgecolor='white',linewidth=.35,rwidth=.93)
        freq.set_title('Count',pad=4.5,fontsize=8.7)
        assert np.histogram(d[key],bins=bins)[0].max() <= 18
        freq.set(xlim=(0,18),xticks=[0,15])
        freq.spines['left'].set_visible(False)
        freq.tick_params(axis='y',left=False,labelleft=False)
        freq.tick_params(axis='x',labelsize=8.5)
    fig.legend(handles=handles,ncol=4,loc='upper center',bbox_to_anchor=(.51,1.027),columnspacing=1.8,handlelength=1)
    export(fig,out,'design')

def stability(data,out):
    d=pd.read_csv(data/'stability.csv')
    x=d.edits.to_numpy()
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.41),dpi=170)
    fig.subplots_adjust(left=.076,right=.987,top=.78,bottom=.177,wspace=.244)
    ax,bx=axes
    for a in axes:
        grid(a)
        a.set(xlim=(0,64),xticks=np.arange(0,65,8),xlabel='Allowed label substitutions')
        a.xaxis.labelpad=1.6
        a.axvline(8,lw=.8,color=gray,ls=':',zorder=2)
    ax.set(ylim=(-1,103),yticks=[0,25,50,75,100])
    bx.set(ylim=(-.15,18.4),yticks=[0,4,8,12,16])
    ax.set_ylabel('Certified streams (%)',labelpad=2)
    bx.set_ylabel('Gain (percentage points)',labelpad=2)
    ax.set_title('Guaranteed correct decisions',fontweight='bold',pad=4)
    bx.set_title('Benefit of position-specific bounds',fontweight='bold',pad=4)
    handles=[]
    for key,name,color,m,loc in [('tp','Derivative detected','#195f9f','o',(38,6.4)),
                               ('tn','Independent rejected','#c15a25','s',(45,16.7))]:
        u=d[key].to_numpy()*100;v=d['simple'+key].to_numpy()*100
        assert (u>=v-1e-9).all() and (np.diff(u)<=1e-9).all()
        ax.fill_between(x,v,u,step='post',color=color,alpha=.22)
        ax.step(x,v,where='post',lw=1,ls='--',color=color)
        ax.step(x,u,where='post',lw=1.42,ls='-',color=color)
        ax.scatter(x[8::16],u[8::16],c=color,marker=m,s=18,edgecolors='white',linewidth=.45,zorder=4)
        diff=u-v
        bx.fill_between(x,0,diff,step='post',color=color,alpha=.14)
        bx.step(x,diff,where='post',color=color,lw=1.32,ls='-')
        im=int(np.argmax(diff))
        bx.scatter([8,im],diff[[8,im]],s=22,c=color,marker=m,edgecolors='white',linewidth=.46,zorder=5)
        bx.annotate(f'+{diff[im]:.2f} at {im}',(im,diff[im]),loc,va='center',ha='center',
                    color=color,fontsize=8.9,fontweight='bold',
                    arrowprops=dict(arrowstyle='-',color=color,lw=.75,shrinkA=2,shrinkB=3))
        handles.append(Line2D([],[],marker=m,ls='-',lw=1.4,ms=4,color=color,label=name))
    handles.append(Line2D([],[],lw=1.2,ls='--',color=gray,label='Uniform bound'))
    fig.legend(handles=handles,ncol=3,loc='upper center',bbox_to_anchor=(.52,1.03),columnspacing=1.55,handlelength=1.8)
    export(fig,out,'stability')
if __name__=='__main__':
    root,dest=map(Path,sys.argv[1:])
    for f in [budget,slack,design,stability]:f(root,dest)
    if (root/'traces.json').is_file():trace(root,dest)
