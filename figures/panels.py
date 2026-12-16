"""Draw the main and appendix panels from per-case, per-stream aggregates."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, NullLocator
import numpy as np


def save(fig, target, name):
    fig.savefig(target/(name+'.pdf'), facecolor="white", metadata={'CreationDate': None})
    plt.close(fig)


def warm(target, points, curves):
    PALETTE = {"teal": "#007F8B", "rust": "#B54A28", "purple": "#8260A7"}
    CURVE_WIDTH = 1.05
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "pdf.fonttype": 42, "svg.fonttype": "none",
        "axes.spines.top": False, "axes.spines.right": False,
    })

    def canvas():
        fig, ax = plt.subplots(figsize=(3.65, 3.05))
        fig.subplots_adjust(left=.18, right=.93, bottom=.19, top=.76)
        ax.grid(alpha=.18, linewidth=.6)
        ax.set_axisbelow(True)
        return fig, ax

    fig, ax = canvas()
    levels = [
        ("original", "Original center", PALETTE["rust"]),
        ("early", r"$\varepsilon_{\mathrm{ctr}}=\alpha$", PALETTE["teal"]),
        ("target_seeking", r"$\varepsilon_{\mathrm{ctr}}=0.1\alpha$", PALETTE["purple"]),
    ]
    for level, label, color in levels:
        for method, style in (("oe", "-"), ("mp", "--")):
            rows = [r for r in curves if (r["output"], r["weighting"], r["level"], r["method"])
                    == ("average", "equal_family", level, method)]
            rows.sort(key=lambda r: float(r["allowance"]))
            assert rows and float(rows[-1]["allowance"]) == 52000
            assert all(int(r["planned"]) == 63 for r in rows)
            ax.step([float(r["allowance"]) for r in rows],
                    [float(r["fraction"]) for r in rows], where="post",
                    color=color, linestyle=style, linewidth=CURVE_WIDTH)
    ax.set_xlim(0, 52000)
    ax.set_ylim(-.015, 1.02)
    ax.set_xticks([0, 10000, 20000, 30000, 40000, 52000],
                  ["0", "10k", "20k", "30k", "40k", "52k"])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Total algorithmic envelope evaluations")
    ax.set_ylabel(r"Success fraction ($e_Q\leq 10^{-3}$)")
    fig.legend([Line2D([], [], color=c, lw=CURVE_WIDTH) for _, _, c in levels],
               [label for _, label, _ in levels], loc="upper center",
               bbox_to_anchor=(.55, 1.0), ncol=3, frameon=False,
               handlelength=1.5, columnspacing=.9, handletextpad=.45)
    fig.legend([Line2D([], [], color="#333333", lw=CURVE_WIDTH, ls=s) for s in ("-", "--")],
               ["OE", "MP"], loc="upper center", bbox_to_anchor=(.55, .90),
               ncol=2, frameon=False, handlelength=2.2)
    save(fig, target, "warm_start_average")

    COLORS = {'original':'#B54A28','early':'#007F8B','target_seeking':'#8260A7'}
    LEVELS = [('original','Original center'),('early',r'$\varepsilon_{\rm ctr}=\alpha$'),
              ('target_seeking',r'$\varepsilon_{\rm ctr}=0.1\alpha$')]
    FAMILIES = [('garnet','Garnet','o'),('machine_replacement','Machine replacement','s'),
                ('portfolio','Portfolio','^'),('frozen_lake','Frozen Lake','D')]
    METHODS = [('stochastic_mp','Sampled MP','#007F8B','-','o'),
               ('drq','DR-Q','#B54A28','--','s'),('vr_drq','VR-DR-Q','#8260A7','-.','^')]
    POLICY_FLOOR = 1e-10
    # Figure 1: final averaged output versus the state actually supplied to refinement.
    fig,axs=plt.subplots(2,2,figsize=(7.15,6.65))
    fig.subplots_adjust(left=.105,right=.985,bottom=.09,top=.84,wspace=.27,hspace=.46)
    for col,m in enumerate(('oe','mp')):
        for row,metric in enumerate(('q','policy')):
            ax=axs[row,col]
            lo,hi=(1e-7,20) if metric=='q' else (POLICY_FLOOR,20)
            ax.set(xscale='log',yscale='log',xlim=(lo,hi),ylim=(lo,hi))
            ax.grid(alpha=.15,lw=.55);ax.set_axisbelow(True)
            ax.plot([lo,hi],[lo,hi],color='#777777',ls=':',lw=.9,zorder=1)
            ax.axhline(1e-3,color='#999999',ls='--',lw=.7,zorder=1)
            for lev,_ in LEVELS:
                for family,_,marker in FAMILIES:
                    rr=[p for p in points if (p['method'],p['level'],p['family'])==(m,lev,family)]
                    ax.scatter([max(lo,p['initial_'+metric]) for p in rr],
                               [max(lo,p['final_'+metric]) for p in rr],s=20,marker=marker,
                               facecolors='none',edgecolors=COLORS[lev],linewidths=.8,alpha=.74,
                               clip_on=False,zorder=3)
            label='$Q$ error' if metric=='q' else 'Policy loss'
            ax.set_xlabel(f'{label} at refinement initialization')
            ax.set_ylabel(f'{label} from final average')
            ax.set_title(f'({chr(97+row*2+col)}) {m.upper()}: {label}',loc='left',pad=7)
            if metric=='q':
                ax.set_xlim(5e-4,20)
                ax.set_xticks([1e-3,1e-2,1e-1,1,10])
                ax.set_yticks([1e-7,1e-5,1e-3,1e-1,10])
            else:
                ticks=[POLICY_FLOOR,1e-7,1e-4,1e-1,10]
                labels=[r'$\leq10^{-10}$',r'$10^{-7}$',r'$10^{-4}$',r'$10^{-1}$',r'$10^{1}$']
                ax.set_xticks(ticks,labels);ax.set_yticks(ticks,labels)
            ax.xaxis.set_minor_locator(NullLocator());ax.yaxis.set_minor_locator(NullLocator())
    fig.legend([Line2D([],[],color=COLORS[l],lw=1.2) for l,_ in LEVELS],
               [name for _,name in LEVELS],ncol=3,loc='upper center',bbox_to_anchor=(.52,.995),frameon=False)
    fig.legend([Line2D([],[],ls='',marker=mk,mfc='none',mec='#555555',ms=4.5) for _,_,mk in FAMILIES],
               [name for _,name,_ in FAMILIES],ncol=4,loc='upper center',bbox_to_anchor=(.52,.951),
               frameon=False,columnspacing=1.2,handletextpad=.45)
    fig.text(.52,.895,'Below dotted line: improvement during refinement  |  Dashed line: $10^{-3}$',
             ha='center',fontsize=8,color='#555555')
    save(fig, target,'refinement_gains')



COLORS = {"original":"#B54A28", "early":"#007F8B", "target_seeking":"#8260A7"}
FAMILIES = {"garnet":("Garnet","o"), "machine_replacement":("Machine replacement","s"),
            "portfolio":("Portfolio","^"), "frozen_lake":("Frozen Lake","D")}
METHODS = {"Mirror-Prox":("stochastic_mp", "Sampled MP", "#007F8B", "-", "o"),
           "DR-Q":("drq", "DR-Q", "#B54A28", "--", "s"),
           "VR-DR-Q":("vr_drq", "VR-DR-Q", "#8260A7", "-.", "^")}
BUDGETS = [2**k for k in (12, 14, 16, 18, 20)]


def policy(target, points):
    observations = [x for x in points if x["method"]=="mp"]
    assert len({r["job_id"] for r in observations}) == 189
    fig, ax = plt.subplots(figsize=(3.65, 3.05))
    fig.subplots_adjust(left=.21, right=.935, bottom=.19, top=.76)
    floor, ceiling = 1e-10, 20
    ax.set(xscale="log", yscale="log", xlim=(floor,ceiling), ylim=(floor,ceiling))
    ax.set_axisbelow(True)
    ax.grid(alpha=.15, linewidth=.55)
    ax.plot([floor,ceiling], [floor,ceiling], color="#777777", ls=":", lw=.9, zorder=1)
    ax.axhline(1e-3, color="#999999", ls="--", lw=.7, zorder=1)
    for level, color in COLORS.items():
        group = [r for r in observations if r["level"] == level]
        assert len(group) == 63
        for family, (_, marker) in FAMILIES.items():
            rows = [r for r in group if r["family"] == family]
            assert len(rows) == (45 if family == "garnet" else 6)
            ax.scatter([max(floor, float(r["initial_policy"])) for r in rows],
                       [max(floor, float(r["final_policy"])) for r in rows],
                       marker=marker, s=17, facecolors="none", edgecolors=color,
                       linewidths=.75, alpha=.74, clip_on=False, zorder=3)
    ticks = [floor, 1e-7, 1e-4, 1e-1, 10]
    labels = [r"$\leq 10^{-10}$", r"$10^{-7}$", r"$10^{-4}$", r"$10^{-1}$", r"$10^1$"]
    ax.set_xticks(ticks, labels)
    ax.set_yticks(ticks, labels)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set(xlabel="Policy loss at refinement initialization", ylabel="Policy loss from final MP average")
    keys = [Line2D([], [], ls="", marker=mk, mfc="none", mec="#555555", ms=4.4,
                   label=label) for label, mk in FAMILIES.values()]
    fig.legend(handles=keys, loc="upper center", bbox_to_anchor=(.555,.989), ncols=2,
               frameon=False, handlelength=1.1, columnspacing=1.2, handletextpad=.5,
               labelspacing=.6)
    save(fig, target, "warm_start_mp_policy")


def sampled(target, garnet, maintenance, initial_g, initial_m):
    panels = []
    if garnet:
        panels.append(("structured_garnet", [r for r in garnet if r['branching']==6 and r['metric']=='q_error'], initial_g))
    if maintenance:
        panels.append(("constrained_maintenance", maintenance, initial_m))
    for name, rows, initial in panels:
        is_garnet = name == "structured_garnet"
        fig, ax = plt.subplots(figsize=(3.65, 2.38))
        fig.subplots_adjust(left=.20, right=.946, bottom=.235, top=.965)
        ax.set_axisbelow(True)
        ax.grid(alpha=.18, linewidth=.6)
        ax.axhline(initial, color="#555555", ls=":", lw=.95)
        for method, (identifier, label, color, style, marker) in METHODS.items():
            group = [r for r in rows if r["method"] == (identifier if is_garnet else method)]
            budget_key = "budget_per_row" if is_garnet else "transitions_per_pair"
            group.sort(key=lambda r: int(r[budget_key]))
            assert [int(r[budget_key]) for r in group] == BUDGETS
            assert all(int(r["n" if is_garnet else "test_streams"]) == (25 if is_garnet else 12) for r in group)
            q25, median, q75 = [[float(r[k]) for r in group] for k in ("q25","median","q75")]

            ax.fill_between(BUDGETS, q25, q75, color=color, lw=0, alpha=.13)
            ax.plot(BUDGETS, median, color=color, ls=style, marker=marker, mfc="none", ms=4,
                    mew=.8, lw=1.15, label=label, zorder=3)
        ax.set(xscale="log", yscale="log", xlim=(BUDGETS[0]/1.10,BUDGETS[-1]*1.10),
               ylim=(2e-4,4.3e-2), xlabel="Transition samples per state-action pair",
               ylabel=r"Median $Q$-error $e_Q$")
        ax.set_xticks(BUDGETS, [rf"$2^{{{int(np.log2(b))}}}$" for b in BUDGETS])
        ax.set_yticks([3e-4,1e-3,3e-3,1e-2,3e-2],
                      [r"$3\!\times\!10^{-4}$",r"$10^{-3}$",r"$3\!\times\!10^{-3}$",
                       r"$10^{-2}$",r"$3\!\times\!10^{-2}$"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        save(fig, target, name)
    fig = plt.figure(figsize=(7.3,.27))
    handles = [Line2D([],[],ls=style, marker=marker, mfc="none", ms=4, lw=1.15, color=color,
                      label=label) for _,label,color,style,marker in METHODS.values()]
    handles.append(Line2D([],[],ls=":",lw=.95,color="#555555",label="Initial Q-error"))
    fig.legend(handles=handles, loc="center", ncols=4, frameon=False, handlelength=2.1,
               columnspacing=1.9, handletextpad=.55, fontsize=8.7)
    save(fig, target, "sampled_key")


def connectivity(target, data, initial):
    # Figure 3: retain all budget points and the same three displayed sampled methods.
    fig,axs=plt.subplots(2,3,figsize=(7.15,4.85),sharex=True,sharey='row')
    fig.subplots_adjust(left=.09,right=.985,bottom=.12,top=.85,wspace=.12,hspace=.24)
    sample_rows=[]
    for col,(sub,b) in enumerate((('sensitivity_b3',3),('main_b6',6),('sensitivity_b15',15))):
        baseline=initial[b]
        for row,metric in enumerate(('q_error','policy_loss')):
            ax=axs[row,col];ax.set(xscale='log',yscale='log');ax.grid(alpha=.17,lw=.55);ax.set_axisbelow(True)
            for m,label,color,style,marker in METHODS.values():
                records = sorted((r for r in data if r['branching']==b and r['method']==m and r['metric']==metric),
                                 key=lambda r:r['budget_per_row'])
                budgets=[r['budget_per_row'] for r in records]
                vals={k:[r[k] for r in records] for k in ('median','q25','q75')}
                ax.plot(budgets,vals['median'],color=color,ls=style,marker=marker,ms=3.2,
                        markerfacecolor='none',markeredgewidth=.7,lw=1.05)
                ax.fill_between(budgets,vals['q25'],vals['q75'],color=color,alpha=.08,lw=0)
            ax.axhline(baseline[row],color='#555555',ls=':',lw=.9)
            ax.set_xticks(budgets,[rf'$2^{{{int(np.log2(n))}}}$' for n in budgets])
            ax.xaxis.set_minor_locator(NullLocator());ax.yaxis.set_minor_locator(NullLocator())
            if col==0:ax.set_ylabel('Median $Q$ error' if row==0 else 'Median policy loss')
            if row==0:ax.set_title(f'({chr(97+col)}) $B={b}$',loc='left')
    for ax in axs[0]:ax.set_ylim(6e-4,5e-2)
    for ax in axs[1]:ax.set_ylim(3e-7,5e-3)
    fig.legend([Line2D([],[],color=c,ls=st,marker=mk,mfc='none',ms=3.5,lw=1.05)
                for _,_,c,st,mk in METHODS.values()]+[Line2D([],[],color='#555555',ls=':',lw=.9)],
               [x[1] for x in METHODS.values()]+['Initial estimate'],ncol=4,loc='upper center',
               bbox_to_anchor=(.54,.995),frameon=False,columnspacing=1.1,handlelength=1.7)
    fig.text(.53,.025,'Transition samples per state-action pair',ha='center',fontsize=9)
    save(fig,target,'sampled_connectivity')
