"""Revise the three grid figures and plot the saved-data robustness checks."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import FixedLocator, MaxNLocator, NullFormatter
import numpy as np
import pandas as pd

from figstyle import (COLOR, DIVERGE, MARKER, Meta, SEQUENTIAL, STYLES, WIDTHS, common_ylim, contrast_ink,
                      errorbars, figure, panel, reference, save)
from probe_formula import response
from shared import (CODE, FAMILIES, FLOAT_TOL, GRID_CELLS, GRID_WIDTHS, LOCK, OUT, PP, PERTURB,
                    PROBES, RULES, SHORT, boot_note, describe_budgets, unique_text, working_dirs)

SCRIPT = Path(__file__).name
BASE = Path(__file__).resolve().parents[1]
PRIMARY = ("rabi","dither")
LABELS = {"corner":"Rabi · corner", "rabi":"Rabi · other", "dither":"Dither", "ramsey_iq":"Ramsey IQ"}


def source(stem):
    p = OUT / f"tables/{stem}.csv"
    return p if p.exists() else BASE / f"tables/{stem}.csv"


def cell_source():
    return source("scaling_cells")


def aggregates():
    data = pd.read_csv(GRID_WIDTHS)
    data = data[(data.baseline == "bayes") & (data.subset=="all") &
                data.probe.isin(PRIMARY) & data.family.isin(FAMILIES)].copy()
    change=(PERTURB-1)*PP*data.ppo_lock
    change=data.probe.eq("rabi")*change
    for name in ("delta_pp","ci_low_pp","ci_high_pp"):
        data[name] += change
    return data


def grid(narrow=False):
    archive=cell_source()
    data=pd.read_csv(archive)
    cells=data[(data.width_hz == LOCK) & data.probe.isin(PRIMARY)]
    groups=aggregates().query("width_hz == @LOCK")
    bound=RULES["heatmap_limit_pp"]
    eq=RULES["practical_equivalence_pp"]
    if narrow:
        fig,ax,footer=figure(f"PPO − nominal Bayes at ±{LOCK:,} Hz",4,1,9.55,kind="single",
                             ratios=[2.35,2.35,.24,1.5])
        heat=[ax[0,0],ax[1,0]]
        cax=ax[2,0]
        sets=ax[3,0]
    else:
        width=WIDTHS["double"]
        fig=plt.figure(figsize=(width,5.05),layout="constrained")
        fig.get_layout_engine().set(h_pad=.042,w_pad=.051)
        fig.suptitle(f"PPO − nominal Bayes at ±{LOCK:,} Hz",weight="bold",fontsize=11)
        lay=fig.add_gridspec(4,2,height_ratios=(2.5,.23,1.42,.44))
        heat=[fig.add_subplot(lay[0,i]) for i in range(2)]
        cax=fig.add_subplot(lay[1,:])
        sets=fig.add_subplot(lay[2,:])
        footer=fig.add_subplot(lay[3,:])
        footer.set_axis_off()
    shown, marked = [], 0
    for i,(ax,probe) in enumerate(zip(heat,PRIMARY)):
        this=cells[cells.probe==probe]
        values=this.pivot(index="drift_sigma_hz", columns="readout_probability",values="delta_pp")
        counts=this.pivot(index="drift_sigma_hz", columns="readout_probability",values="n_ahead").reindex_like(values)
        matrix=values.to_numpy()
        mesh=ax.pcolormesh(matrix,norm=TwoSlopeNorm(vcenter=0,vmin=-bound,vmax=bound),
                           cmap=DIVERGE,edgecolor="white",linewidth=.65)
        for (row,col),v in np.ndenumerate(matrix):
            c=mesh.cmap(mesh.norm(v))
            ink=contrast_ink(c)
            txt=f"{v:+.1f}" if narrow else f"{v:+.1f} pp"
            if not narrow:
                txt+=f"\n{int(counts.iat[row,col])}/{this.model_seeds.iloc[0]}"
            ax.text(col+.5,row+.48,txt,ha="center",va="center",color=ink)
            shown.append(v)
            if abs(v)<eq:
                ax.scatter(col+.86,row+.82,marker="D",facecolors="none",edgecolors=ink,s=13,lw=.75)
                marked+=1
        ax.set(xticks=np.arange(len(values.columns))+.5,xticklabels=[f"{v:g}" for v in values.columns],
               yticks=np.arange(len(values.index))+.5,yticklabels=[f"{v:g}" for v in values.index],
               xlabel="Readout error (probability)",ylabel="Drift amplitude σ (Hz)" if narrow or not i else "")
        ax.grid(False)
        names=("Single-point Rabi","Two-point dither")
        panel(ax,"AB"[i],names[i])
    fig.colorbar(mesh,cax=cax,orientation="horizontal",extend="both",label="PPO − nominal Bayes lock (pp)")
    reference(sets,"x")
    npoints=[]
    for index, row in enumerate(groups.sort_values(["probe","family"],ascending=[False,False]).itertuples()):
        endpoint=row.family
        errorbars(sets,[index],[row.delta_pp],[row.ci_low_pp],[row.ci_high_pp],
                  COLOR[endpoint],MARKER[endpoint],horizontal=True)
        set_label = {"one_factor":"OFAT","joint":"Grid"}[row.family] if narrow else FAMILIES[row.family]
        npoints.append(f"{SHORT[row.probe]} · {set_label} ({int(row.labels)})")
    sets.set(yticks=range(len(npoints)),yticklabels=npoints,xlabel="Mean PPO − Bayes lock (pp)")
    sets.invert_yaxis()
    panel(sets,"C","Condition-set means")
    s=np.asarray(shown)
    clipped=np.abs(s)>bound
    largest=np.max(np.abs(s)-bound) if clipped.any() else 0
    tips=[f"{SHORT[row.probe]} {int(row.drift_sigma_hz):,} Hz, error {row.readout_probability:g}, "
          f"{row.delta_pp:+.1f} pp ({abs(row.delta_pp)-bound:.1f} pp past the limit)"
          for row in cells.loc[cells.delta_pp.abs()>bound].itertuples()]
    clipped_note=f"{clipped.sum()} of {len(s)} cells lie beyond the shared ±{bound:g} pp scale. "
    if tips:
        clipped_note+="The largest exceedance is "+f"{largest:.1f} pp. "+". ".join(tips)+". "
    text=(f"Exploratory comparison at ±{LOCK:,} Hz. Every cell displays the percentage-point difference. "
          + ("Cell units are on the colorbar. Seed-ahead counts are in grid_cells_all.csv. " if narrow else "The second line counts PPO seeds ahead of Bayes. ")
          + f"Open diamonds identify {marked} cells with |difference| < {eq:g} pp, the designated practical-equivalence band for point estimates. "
          + clipped_note + "Colorbar extensions indicate values beyond the scale. "
          + boot_note("PPO model seeds and baseline episode indices")
          + " The grid_intervals.csv table retains the cell intervals. "
          + " ".join(f"{SHORT[r.probe]} {FAMILIES[r.family]} {r.delta_pp:+.2f} pp." for r in groups.itertuples()))
    meta=Meta("stressed joint and one-factor","surrogate","Rabi and dither",
              unique_text(cells.model_seeds),describe_budgets(groups.episode_budget)+" episodes per cell")
    stem="fig_grid_ppo_minus_bayes_v2"+("_one_column" if narrow else "")
    audit=dict(cell_count=len(s),practical_equivalence_markers=marked,scale_min_pp=-bound,scale_max_pp=bound,
               colorbar_extensions="both",clipped_cell_count=int(clipped.sum()),seed_counts_in_cells=not narrow)
    assert len(s)==cells.shape[0] and marked==int((cells.delta_pp.abs()<eq).sum())
    save(fig,footer,stem,text,meta,SCRIPT,[archive,GRID_WIDTHS],"C05; exploratory grid",
         "Complete Rabi and dither joint grid, with labeled values, practical-equivalence marks and cohort averages.",audit)


def width():
    data=aggregates()
    ticks=sorted(map(int,data.width_hz.unique()))
    fig,axes,footer=figure("Controller ranking across lock widths",2,2,4.55,ratios=(3.3,.9))
    for i,p in enumerate(PRIMARY):
        ax,counts=axes[:,i]
        frame=data[data.probe==p]
        reference(ax)
        for j,fam in enumerate(FAMILIES):
            g=frame[frame.family==fam].sort_values("width_hz")
            kind=fam
            color=COLOR[kind]
            ax.plot(g.width_hz,g.delta_pp,color=color,ls=STYLES[j],label=FAMILIES[fam])
            errorbars(ax,g.width_hz,g.delta_pp,g.ci_low_pp,g.ci_high_pp,color,MARKER[kind])
            for row in g.itertuples():
                tie=f" / {int(row.seeds_tied)}=" if row.seeds_tied else ""
                counts.text(row.width_hz,1-j,f"{int(row.seeds_positive)}+/{int(row.seeds_negative)}−{tie}",
                            color=color,ha="center",va="center")
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.tick_params(labelbottom=False)
        if i==0:
            ax.set_ylabel("PPO − Bayes lock (pp)")
        ax.legend(loc="lower left")
        panel(ax,"AB"[i],("Single-point Rabi","Two-point dither")[i])
        counts.set_xscale("log")
        counts.set(xlim=(min(ticks)*.84,max(ticks)*1.20),ylim=(-.45,1.45),yticks=[],
                   xticks=ticks,xticklabels=[f"{n:,}" for n in ticks],xlabel="Lock half-width (Hz)")
        ax.set_xlim(counts.get_xlim())
        counts.xaxis.set_minor_formatter(NullFormatter())
        for k in ("left","bottom"):
            counts.spines[k].set_visible(False)
        counts.tick_params(axis="x",length=0)
    common_ylim(axes[0],np.r_[data.ci_low_pp,data.ci_high_pp,0])
    total_ties=int(data.seeds_tied.sum())
    note=f" The equals sign marks {total_ties} ties across the displayed aggregates." if total_ties else ""
    entries=" ".join(f"{SHORT[r.probe]} {FAMILIES[r.family]} {r.delta_pp:+.2f} pp at ±{r.width_hz:,} Hz."
                     for r in data[data.width_hz==LOCK].itertuples())
    text=("The logarithmic x-axis uses every retained lock half-width. The count rows show PPO seeds ahead (+) and behind (−), with one-factor above joint grid."
          +note+" "+boot_note("PPO model seeds and baseline episode indices")+" "+entries)
    assert all(ax.get_xscale()=="log" for ax in axes.ravel())
    assert ("ties" in text)==bool(total_ties)
    meta=Meta("stressed joint and one-factor","surrogate","Rabi and dither",
              unique_text(data.model_seeds),describe_budgets(data.episode_budget)+" episodes per cell")
    save(fig,footer,"fig_width_sensitivity_v2",text,meta,SCRIPT,[GRID_WIDTHS],"C05; exploratory grid",
         "Log-width sensitivity with seed sign counts and archived bootstrap intervals.",
         dict(log_width_axis=True,retained_widths_hz=ticks,tie_text_rendered=bool(total_ties)))


def probe():
    x, values, outcome, sources=response()
    fig,axes,footer=figure("Nominal probe response and information",3,2,7.18,
                           sharex=True)
    scale=10**3
    values[2]*=scale
    values[3]*=scale
    values[4]*=scale**2
    values[5]*=scale**2
    titles=("Single-point probability","Dither signed difference","Single-point slope","Dither slope",
            "Single-point information","Dither information")
    labels=("Readout probability","Probability difference","Probability slope (per kHz)","Difference slope (per kHz)",
            "Information (kHz⁻² per shot)","Information (kHz⁻² per shot)")
    for i,(ax,y) in enumerate(zip(axes.ravel(),values)):
        ax.axvspan(-LOCK,LOCK,color=COLOR["grid"],alpha=.77,label="Lock band")
        cap=outcome["capture_range_hz"]
        sigma=outcome["largest_sigma_hz"]
        for sign in (-1,1):
            ax.axvline(sign*cap,color=COLOR["truth"],ls="--",lw=.85,
                       label="Dither peak" if sign==1 else None)
        ax.plot(x,y,color=COLOR[PRIMARY[i%2]],ls=STYLES[i%2],lw=1.3)
        ax.plot([-sigma,sigma],[.968,.968],transform=ax.get_xaxis_transform(),marker="v",
                color=COLOR["truth"],linestyle="none",ms=4,label="Max. drift σ")
        ax.set(xlim=(x.min(),x.max()),ylabel=labels[i])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        if not i:
            ax.legend(loc="upper left")
        if i>=4:
            ax.set_xlabel("Detuning (Hz)")
        else:
            ax.tick_params(labelbottom=False)
        panel(ax,"ABCDEF"[i],titles[i])
    common_ylim(axes[1],np.r_[values[2],values[3],0])
    common_ylim(axes[2],np.r_[values[4],values[5],0])
    meta=Meta("nominal analytic","surrogate analytic probabilities","Rabi and dither","no trained models",
              f"{int(outcome['rabi_shots']):,} single-point shots, dither "
              + " + ".join(str(n) for n in outcome["dither_shots_per_offset"]))
    larger="exceeds" if outcome["drift_exceeds_capture"] else "is below"
    txt=(f"Nominal Rabi rates are {outcome['rabi_omega_hz']:,.0f} and {outcome['dither_omega_hz']:,.0f} Hz, "
         f"with dither offset ±{outcome['dither_offset_hz']:,.0f} Hz. The shaded region marks ±{LOCK:,} Hz. "
         f"Dashed lines mark the first positive and negative dither extrema at ±{outcome['capture_range_hz']:,.1f} Hz. "
         f"Triangles mark the largest archived Z1 drift amplitude, {outcome['largest_sigma_hz']:,} Hz, which {larger} the capture edge. "
         f"Maximum evenness and oddness residuals on the detuning grid are {outcome['evenness_max']:.2g} and {outcome['oddness_max']:.2g}. "
         "Information uses the independent binomial channels with their saved per-step shot allocation. "
         f"At zero detuning, information is {outcome['rabi_information_zero']*scale**2:.4g} and "
         f"{outcome['dither_information_zero']*scale**2:.4g} kHz⁻² per shot. These curves describe nominal sensing.")
    save(fig,footer,"fig_probe_response_v2",txt,meta,SCRIPT,[*sources,CODE/"probe_formula.py"],
         "C01; C10","Nominal analytic probability, slopes and binomial Fisher information for both Rabi probes.",
         dict(evenness_max=outcome["evenness_max"],oddness_max=outcome["oddness_max"],
              capture_edge_hz=cap,marked_largest_sigma_hz=sigma))


def scaling():
    path=cell_source()
    data=pd.read_csv(path)
    fig,axes,footer=figure("Scaling by drift amplitude divided by lock width",3,1,7.53,sharex=True)
    for i,(p,ax) in enumerate(zip(PROBES,axes.ravel())):
        sub=data[data.probe==p]
        reference(ax)
        for j,(prob,g) in enumerate(sub.groupby("readout_probability")):
            color=SEQUENTIAL[j]
            r=g.groupby("r",sort=True).delta_pp.mean()
            ax.scatter(g.r,g.delta_pp,marker="os^Dv"[j],edgecolors=color,facecolors="none",
                       lw=.58,s=13,alpha=.52)
            ax.plot(r.index,r,ls=STYLES[j],color=color,lw=1.05,label=f"{prob:g}")
        ax.set(xscale="log",ylabel="PPO − Bayes lock (pp)")
        if i==0:
            ax.legend(title="Readout error",loc="upper right",ncols=3)
        if i==2:
            ax.set_xlabel("σ / W (dimensionless, log scale)")
        panel(ax,"ABC"[i],SHORT[p])
    common_ylim(axes.ravel(),np.r_[data.delta_pp,0])
    groups=pd.read_csv(source("scaling_ratio_groups"))
    levels=groups[groups.readout_probability<=RULES["collapse_readout_max"]]
    threshold=RULES["collapse_reject_range_pp"]
    results=[f"{SHORT[p]} had {(g.range_pp>threshold).sum()} of {len(g)} eligible groups wider than {threshold:g} pp."
             for p,g in levels.groupby("probe")]
    meta=Meta("stressed joint grid","surrogate","Rabi, dither, Ramsey IQ",
              unique_text(data.model_seeds),describe_budgets(data.evaluation_episodes)+" episodes per cell")
    cap=("Hollow points show individual saved drift-width cells. Lines connect the cell means at each exact σ/W "
         "within a readout level, including singleton ratios. " + " ".join(results)
         + " Verdicts use the prespecified exploratory thresholds only for ratio groups with repeated membership. "
         f"The plotted difference ranges from {data.delta_pp.min():+.2f} to {data.delta_pp.max():+.2f} pp.")
    save(fig,footer,"scaling_collapse",cap,meta,SCRIPT,[path,source("scaling_ratio_groups")],"C05; exploratory scaling",
         "Saved controller differences against exact drift-to-lock-width ratios for all probes.")


def corner():
    path=source("corner_check")
    data=pd.read_csv(path)
    a=data[data.condition=="aggregate"].copy()
    fig,axes,footer=figure("Joint-grid corner and error tails",1,2,4.05)
    groups=[((p,s),g) for (p,s),g in a.groupby(["probe","subset"])]
    widths=sorted(a.width_hz.dropna().unique())
    ypos=[]
    for j,((p,s),g) in enumerate(groups):
        tag="corner" if s=="corner" else p
        color=COLOR[p]
        mk = "D" if s=="corner" else MARKER[p]
        style="--" if s=="corner" else "-"
        lock=g[g.metric=="lock_pp"].sort_values("width_hz")
        y=lock.delta.to_numpy()*PERTURB
        axes[0,0].plot(lock.width_hz,y,marker=mk,ls=style,color=color,label=LABELS[tag],lw=1.1)
        errorbars(axes[0,0],lock.width_hz,y,lock.ci_low*PERTURB,lock.ci_high*PERTURB,color,mk)
        for i,(m,label) in enumerate((("p95_abs","Episode p95"),("rms","Episode RMS"))):
            point=g[g.metric==m].iloc[0]
            errorbars(axes[0,1],[j+(-.13 if not i else .13)],[point.delta*PERTURB],
                      [point.ci_low*PERTURB],[point.ci_high*PERTURB],color,"o" if not i else "s",horizontal=True)
        ypos.append(LABELS[tag])
    for i,ax in enumerate(axes.ravel()):
        reference(ax, "x" if i else "y")
    axes[0,0].set(xscale="log",xticks=widths,xticklabels=[f"{n:,.0f}" for n in widths],
                  xlabel="Lock half-width (Hz)",ylabel="PPO − Bayes lock (pp)")
    axes[0,0].legend(loc="lower left",ncols=2)
    axes[0,1].set(yticks=range(len(ypos)),yticklabels=ypos,xlabel="PPO − Bayes error (Hz)")
    axes[0,1].invert_yaxis()
    panel(axes[0,0],"A","Lock sensitivity")
    panel(axes[0,1],"B","Episode p95 (○) and RMS (□)")
    row=a[(a.probe=="rabi")&(a.subset=="corner")&(a.metric=="p95_abs")].iloc[0]
    wide=a[(a.probe=="rabi")&(a.subset=="corner")&(a.metric=="lock_pp")].sort_values("width_hz").iloc[-1]
    ref=pd.read_csv(cell_source())
    meta=Meta("stressed joint grid","surrogate","Rabi, dither, Ramsey IQ",
              unique_text(ref.model_seeds),describe_budgets(ref.evaluation_episodes)+" episodes per cell")
    text=(f"The Rabi corner contains {int(row.conditions)} cells selected by PPO's primary-width lead. "
          f"The mean episode p95 difference there is {row.delta*PERTURB:+.1f} Hz, "
          f"and lock difference at the widest retained endpoint is {wide.delta*PERTURB:+.2f} pp. "
          +boot_note("PPO model seeds and baseline evaluation indices")
          +" Action variance, static flags and CVaR on selected retained traces are reported separately. "
          "Full pooled-step absolute-error CVaR is unavailable.")
    save(fig,footer,"corner_check",text,meta,SCRIPT,[path,cell_source()],"C05; exploratory corner",
         "PPO versus Bayes corner lock and saved all-episode error summaries.")


JOBS={"grid":grid,"narrow":lambda:grid(True),"width":width,"probe":probe,"scaling":scaling,"corner":corner}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("jobs",nargs="*")
    args=parser.parse_args()
    working_dirs()
    for job in args.jobs or JOBS:
        JOBS[job]()

