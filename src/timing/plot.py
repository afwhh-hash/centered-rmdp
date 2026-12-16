"""Regenerate all publication panels from Garnet_summary.csv."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator,FixedFormatter,NullLocator,NullFormatter
from matplotlib.patches import Rectangle
from summarize import sizes,levels,eps,methods
out=Path('figures');out.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.1,'mathtext.fontset':'dejavusans',
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white',
 'axes.edgecolor':'#46515B','axes.linewidth':.6,'text.color':'#18232D',
 'xtick.color':'#25333F','ytick.color':'#25333F','axes.labelcolor':'#18232D',
 'axes.axisbelow':True,'lines.solid_capstyle':'round','lines.dash_capstyle':'butt'})
specs={'Clarabel':('#BA4819','s','-'),'OE':('#007B85','o','-'),'MP':('#7652AC','^',(0,(3,1.7)))}
titles=['Problem size','Target accuracy','Center accuracy']
labels=[r'State–action pairs $SA$',r'Certified $Q$-error target $\varepsilon$',r'Center tolerance $\tau$']
files=['Garnet_size','Garnet_target','Garnet_center']
def load():
    src=list(csv.DictReader(open('Garnet_summary.csv')))
    table={(int(r['S']),float(r['tau']),float(r['epsilon']),r['method']):r for r in src}
    assert len(table)==51
    return table
def fixed(axis,v,ticks):
    axis.set_major_locator(FixedLocator(v))
    axis.set_major_formatter(FixedFormatter(ticks))
    axis.set_minor_locator(NullLocator());axis.set_minor_formatter(NullFormatter())
def data(i,m,T):
    if i==0:return [T[s,.1,.001,m] for s in sizes]
    if i==1:return [T[400,.1,e,m] for e in eps]
    return [T[400,t,.001,m] for t in levels]
def panel(ax,i,T,solo=False):
    x=[np.array(sizes)*4,np.array(eps),np.array(levels)][i]
    cols=['q25_ms','median_ms','q75_ms']
    ax.set_xscale('log');ax.set_yscale('log')
    for m in methods:
        color,mark,ls=specs[m]
        rows=data(i,m,T)
        q=np.array([[float(r[c])/1000 for c in cols] for r in rows]).T
        ax.fill_between(x,q[0],q[2],color=color,lw=0,alpha=.16,zorder=1)
        ax.plot(x,q[1],ls=ls,color=color,lw=1.38 if solo else 1.15,zorder=3)
        ax.plot(x,q[1],ls='',marker=mark,mec=color,mew=.97 if solo else .82,
                ms=(4.8 if solo else 3.8)+(mark=='^')*.8,mfc='white' if mark!='o' else color,zorder=4)
    left,right=x[0],x[-1];delta=(right/left)**.046
    ax.set_xlim(left/delta,right*delta)
    if i==0:
        fixed(ax.xaxis,x,['120','400','800','1,600','3,200','6,400'])
        ax.set_ylim(.0042,23)
        fixed(ax.yaxis,[.01,.03,.1,.3,1,3,10],['0.01','0.03','0.1','0.3','1','3','10'])
    else:
        if i==1:
            fixed(ax.xaxis,[.01,.001,.0001,.00001],[r'$10^{-2}$',r'$10^{-3}$',r'$10^{-4}$',r'$10^{-5}$'])
            ax.xaxis.set_minor_locator(FixedLocator([.003,.0003,.00003]))
            ax.tick_params(axis='x',which='minor',length=2.1,width=.5)
        else:
            fixed(ax.xaxis,x,['1','0.5','0.2','0.1','0.05','0.02'])
        ax.set_ylim(.057,1.56)
        fixed(ax.yaxis,[.1,.2,.5,1],['0.1','0.2','0.5','1'])
    low,high=ax.get_ylim()
    lo=min(float(row['q25_ms'])/1000 for m in methods for row in data(i,m,T))
    hi=max(float(row['q75_ms'])/1000 for m in methods for row in data(i,m,T))
    ax.set_ylim(min(low,lo/1.1),max(high,hi*1.1))
    for m in methods:
        for r in data(i,m,T):
            assert ax.get_ylim()[0] < float(r['q25_ms'])/1000 <= float(r['q75_ms'])/1000 < ax.get_ylim()[1], (m,r)
    if i==2:
        # Keep the incompletely certified point visible together with its denominator.
        ax.add_patch(Rectangle((.036,.025),.442,.300,transform=ax.transAxes,
                               facecolor='white',edgecolor='none',alpha=.98,zorder=2))
        ax.text(.057,.265,r'Certified at $\tau=1$',va='center',transform=ax.transAxes,
                color='#374655',fontsize=8 if solo else 6.8)
        for jj,m in enumerate(['OE','MP']):
            count=int(T[400,1.,.001,m]['hits'])
            ax.text(.06,.172-jj*.092,f'{m}  {count}/30',ha='left',va='center',
                    transform=ax.transAxes,color=specs[m][0],fontsize=8 if solo else 6.95)
    ax.tick_params(axis='both',which='major',direction='out',pad=2.5,length=2.6,width=.55,labelsize=8.5 if solo else 7.0)
    ax.grid(which='major',axis='y',color='#D7DDE0',lw=.48)
    ax.grid(which='major',axis='x',color='#E8EBED',lw=.44)
    ax.spines[['top','right']].set_visible(False)
    ax.set_xlabel(labels[i],fontsize=9.4 if solo else 8.3,labelpad=5)
    if i==0 or solo:ax.set_ylabel('Phase II time (s)',labelpad=4,fontsize=9.4 if solo else 8.3)
    if not solo:
        ax.set_title('('+chr(ord('a')+i)+') '+titles[i],pad=7,loc='center',fontsize=8.9,fontweight='medium')
def legend(fig,solo=False):
    handles=[]
    for m in methods:
        c,mk,ls=specs[m]
        handles.append(Line2D([],[],color=c,lw=1.32,ls=ls,marker=mk,mfc=c if mk=='o' else 'white',mec=c,ms=4.2+.65*(mk=='^'),label=m))
    fig.legend(handles=handles,ncol=3,loc='upper center',bbox_to_anchor=(.536 if solo else .524,.991),
               frameon=False,handlelength=2.25 if not solo else 2,handletextpad=.52,columnspacing=1.5 if solo else 2.45,
               borderaxespad=0,fontsize=8.45 if solo else 8.85)
def save(fig,file):
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for ax in fig.axes:
        bx=ax.get_tightbbox(renderer)
        assert bx.x0>=0 and bx.y0>=0 and bx.x1<=fig.bbox.x1 and bx.y1<=fig.bbox.y1,(file,bx,fig.bbox)
    for ext in ['pdf','svg','png']:
        fig.savefig(out/(file+'.'+ext),dpi=330)
    plt.close(fig)
def main():
    T=load()
    fig,axes=plt.subplots(1,3,figsize=(7.85,2.96),dpi=150)
    fig.subplots_adjust(left=.085,right=.983,bottom=.206,top=.765,wspace=.265)
    for i,ax in enumerate(axes):panel(ax,i,T)
    legend(fig)
    save(fig,'Garnet_refinement')
    for i in range(3):
        fig,ax=plt.subplots(figsize=(3.86,2.94),dpi=150)
        fig.subplots_adjust(left=.192,right=.959,bottom=.207,top=.849)
        panel(ax,i,T,True);legend(fig,True)
        save(fig,files[i])
if __name__=='__main__':main()
