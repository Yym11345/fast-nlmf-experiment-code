"""Draw Section 5's paired order sweeps from the verified ensemble counts."""
from pathlib import Path
import os, csv
import numpy as np
def draw(data,dest):
    os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parent/'_mpl'))
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator
    mpl.rcParams.update({'font.family':'Arial','font.size':8.8,'pdf.fonttype':42,'ps.fonttype':42,
                         'axes.linewidth':.7,'xtick.direction':'out','ytick.direction':'out',
                         'xtick.major.size':3,'ytick.major.size':3,'xtick.major.width':.7,
                         'ytick.major.width':.7,'axes.spines.top':False,'axes.spines.right':False,
                         'lines.solid_capstyle':'round','axes.unicode_minus':True})
    depth=[2,3]
    alphas=[0.5,0.55,0.85,0.90,0.95,1.0]
    fig,axs=plt.subplots(1,2,figsize=(518.74/72,199/72),sharey=True)
    fig.subplots_adjust(left=.083,right=.980,top=.814,bottom=.199,wspace=.138)
    for j,(d,ax) in enumerate(zip(depth,axs)):
        rows=[r for r in data if r['runs']=='100' and int(r['depth'])==d]
        fixed=[r for r in rows if r['method']=='NLMF']
        fast=[r for r in rows if r['method']=='FAST_NLMF']
        nlms=next(int(r['T']) for r in rows if r['method']=='NLMS')
        assert [float(v['alpha']) for v in fixed]==[float(v['alpha']) for v in fast]==alphas
        assert int(fixed[-1]['T'])==nlms
        ax.axhline(nlms/1000,color='#24658c',linestyle=(0,(4.4,2)),lw=1.45,label='NLMS-BP',zorder=1)
        ax.plot(alphas,[float(r['T'])/1000 for r in fixed],color='#806f53',lw=1.45,marker='s',ms=4.6,mew=.8,mfc='white',linestyle=(0,(3.4,1.8,1.4,1.8)),label='NLMF-BP',zorder=2)
        ax.plot(alphas,[float(r['T'])/1000 for r in fast],color='#a53d36',lw=1.65,marker='o',ms=4.8,mew=.55,mec='white',label='Fast NLMF-BP',zorder=3)
        ax.set_xlim(.485,1.017)
        ax.set_ylim(0,6.55)
        ax.set_yticks([0,1,2,3,4,5,6])
        ax.tick_params(axis='both',labelsize=8.3,pad=3)
        ax.tick_params(axis='y',labelleft=True)
        ax.set_xticks(alphas,labels=[f'{a:.2f}' for a in alphas])
        ax.set_xlabel('Base order α',labelpad=4.2)
        ax.text(-.141 if not j else -.072,1.032,'ab'[j],fontsize=10.2,fontweight='bold',transform=ax.transAxes)
    axs[0].set_ylabel('Samples to −15 dB (×10³)',labelpad=4.7)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.526,1.008),ncol=3,frameon=False,
               handlelength=2.8,handletextpad=.6,columnspacing=2.2,fontsize=9.0)
    fig.savefig(dest,format='pdf',metadata={'Title':'Samples to target across base orders in two- and three-hidden-layer networks','CreationDate':None})
    plt.close(fig)

if __name__=='__main__':
    rows=[]
    for depth in (2,3):
        with Path(f'results/alpha{depth}/ensemble.csv').open(encoding='utf-8-sig') as f:
            rows.extend(csv.DictReader(f))
    draw(rows,Path('Fig6.pdf'))
