
"""Nominal probe physics, publication figures and supplemental source ledger."""
import ast
import csv
from datetime import datetime, timezone
import re
import shutil
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

from analysis import (CODE, TABLES, PRIMARY, SEED, DRAWS, TIER, PROBES, ARMS, FAMILIES,
                      analyze_tables, provenance, tab)
from integrity import FIGS, GRID, PAPER
from source_access import source
from run_all import ROOT, LOGS, TMP, Blocked, commit, load, replace, save, sha

FIG_STYLE = FIGS / "code/figstyle.py"
NOMINAL = FIGS / "logs/nominal_and_budgets.json"
QP = PAPER / "code/qstudy/qphysics.py"
ENV = PAPER / "code/qstudy/envs.py"
ALIAS = {"rabi":"Centered Rabi","dither":"Two-point dither","flank":"Fixed flank",
         "ppo":"Frozen PPO","bayes":"Nominal Bayesian tracker","one_factor":"One-factor labels","joint":"Joint grid"}
PE = 1
LIMIT = 20


def style():
    tree=ast.parse(source(FIG_STYLE).read_text(encoding="utf-8-sig"))
    nodes={n.targets[0].id:n.value for n in tree.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)}
    colors, markers, widths, font, dpi=(ast.literal_eval(nodes[k]) for k in ("COLOR","MARKER","WIDTHS","MIN_FONT","DPI"))
    cmap=LinearSegmentedColormap.from_list("controller_gap", ast.literal_eval(nodes["DIVERGE"].args[1]))
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":font,"pdf.fonttype":42,"axes.titlesize":8,
        "axes.labelsize":font,"xtick.labelsize":font,"ytick.labelsize":font,"legend.fontsize":font,
        "axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"axes.grid.axis":"y",
        "axes.axisbelow":True,"grid.color":colors["grid"],"grid.linewidth":.55,"axes.linewidth":.6,
        "legend.frameon":False,"text.color":colors["paper"]})
    return colors,markers,widths,font,dpi,cmap


def probe_functions():
    tree=ast.parse(source(QP).read_text(encoding="utf-8-sig"))
    body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in {"rabi_p","readout"}]
    namespace={"np":np}
    exec(compile(ast.Module(body=body,type_ignores=[]),str(QP),"exec"), namespace)
    return namespace["rabi_p"],namespace["readout"]


def prob_slope(x,cfg):
    rabi,readout=probe_functions()
    omega,e01,e10=(cfg[k] for k in ("omega","e01","e10"))
    root=np.hypot(omega,x)
    a=np.pi*root/(2*omega)
    d=omega**2*(np.pi*np.sin(2*a)/(2*omega*root**2)-2*np.sin(a)**2/root**3)*x/root
    return readout(rabi(x,omega),e01,e10),(1-e01-e10)*d


def local_info(p, d):
    return d**2/(p*(1-p))*10**6


def physics_tables(out, multiplier=1):
    package=load(source(NOMINAL))["nominal"]
    cfg={name:dict(package[name]["cfg"]) for name in PROBES}
    for name in PROBES:
        assert load(source(Path(package[name]["json_path"])))["cfg"]==cfg[name]
        cfg[name]["omega"]*=multiplier
    centered,dither=(cfg[k] for k in PROBES)
    offset=dither["dither_delta"]
    shots=dither["shots"]
    assert shots==centered["shots"] and shots%2==0
    env=source(ENV).read_text(encoding="utf-8-sig")
    assert all(s in env for s in ('delta - float(c["dither_delta"])','delta + float(c["dither_delta"])','self.ep_shots // 2'))
    def response(x):
        pc,dc=prob_slope(x,centered)
        pa,da=prob_slope(x-offset,dither)
        pb,db=prob_slope(x+offset,dither)
        return (pc,pa,pa-pb),(local_info(pc,dc),local_info(pa,da),(local_info(pa,da)+local_info(pb,db))/2)
    _,scores=response(np.asarray(0.))
    assert scores[0]==0 and abs(scores[1]-scores[2])<1e-13
    endpoints=tab(out/"probe_information.csv",[
        dict(probe=mode, information_per_shot_khz_inv_sq=float(value), tracking_error_hz=0,
             rabi_rate_hz=nom["omega"], flank_offset_hz=shift, shots_per_step=shots,
             shots_positive=pos,shots_negative=neg,readout_01=nom["e01"],readout_10=nom["e10"])
        for mode,value,nom,shift,pos,neg in (
            ("rabi",scores[0],centered,0,shots,0),("flank",scores[1],dither,offset,shots,0),
            ("dither",scores[2],dither,offset,shots//2,shots//2))])
    x=np.linspace(-2*centered["omega"],2*centered["omega"],501)
    (pc,pf,diff),(ic,ifl,id_)=response(x)
    trace=tab(out/"probe_response.csv",pd.DataFrame(dict(detuning_hz=x,centered_response=pc,
        flank_response=pf,dither_difference=diff,centered_info=ic,flank_info=ifl,dither_info=id_)))
    return endpoints,trace


def physics(driver):
    commit("Compute nominal probe response and information",["publication.py"])
    paths=physics_tables(TABLES)
    nominal=load(source(NOMINAL))["nominal"]
    return [f for path in paths for f in provenance(path,"publication.py:physics_tables",
            [NOMINAL,QP,ENV,*(Path(nominal[p]["json_path"]) for p in PROBES)])]


def frame(rows,cols,width,height,title):
    fig=plt.figure(figsize=(width,height),layout="constrained")
    fig.get_layout_engine().set(w_pad=.045,h_pad=.045)
    grid=fig.add_gridspec(rows+1,cols,height_ratios=[*([1]*rows),.20 if cols==1 else .12])
    fig.suptitle(title,fontsize=10,fontweight="bold")
    axes=[fig.add_subplot(grid[r,c]) for r in range(rows) for c in range(cols)]
    footer=fig.add_subplot(grid[-1,:])
    footer.axis("off")
    return fig,axes,footer


def grid_frame(width,single):
    if single:
        height=10.2
        positions=[(.17,.725,.64,.17),(.17,.487,.64,.17),(.30,.253,.63,.151),(.11,.093,.79,.115)]
        bar=(.835,.487,.032,.408)
        footer_rect=(.07,.020,.87,.061)
    else:
        height=6
        positions=[(.108,.508,.368,.359),(.515,.508,.368,.359),(.174,.142,.334,.228),(.566,.133,.367,.249)]
        bar=(.904,.508,.019,.359)
        footer_rect=(.075,.031,.89,.065)
    fig=plt.figure(figsize=(width,height))
    fig.suptitle("Joint drift × readout grid",fontsize=10,fontweight="bold",y=.97)
    axes=[fig.add_axes(pos) for pos in positions]
    foot=fig.add_axes(footer_rect)
    foot.axis("off")
    return fig,axes,foot,fig.add_axes(bar)


def point(df,family,probe,width,metric):
    selected=df[(df.family==family)&(df.probe==probe)&(df.width_hz==width)&(df.metric==metric)]
    assert len(selected)==1,(family,probe,width,metric)
    return selected.iloc[0]


def ci(row):
    return f"{row.point_pp:+.2f} pp ({row.ci_low_pp:+.2f} to {row.ci_high_pp:+.2f})"


def draw(tables,out,captions,only=None):
    color,marker,sizes,font,dpi,cmap=style()
    lock=pd.read_csv(tables/"lock_results.csv")
    grid=pd.read_csv(tables/"grid_cells.csv")
    shared=pd.read_csv(tables/"shared_settings.csv")
    response=pd.read_csv(tables/"probe_response.csv")
    fi=pd.read_csv(tables/"probe_information.csv").set_index("probe")
    raw=pd.read_csv(LOGS/"sealed_input_manifest.csv")
    ex=load(LOGS/"sealed_extraction.json")
    widths=ex["widths"]
    ns=len(ex["model_seeds"])
    joint_shots=int(fi.loc["rabi","shots_per_step"])
    low_shots,high_shots=int(raw.shots.min()),int(raw.shots.max())
    meta=(f"Post-burn-in lock · surrogate · centered Rabi and dither · {ns} PPO model seeds · "
          f"{low_shots:,}–{high_shots:,} one-factor and {joint_shots:,} joint shots per step")
    outputs={}
    def lookup(f,p,m,w=PRIMARY):
        return point(lock,f,p,w,m)
    for mode,width in sizes.items():
        if only and mode!=only:
            continue
        single=mode=="single"
        def publish(fig,footer,stem,caption,inputs,metadata=meta):
            footer.text(0,.5,"\n".join(textwrap.wrap(metadata,54 if single else 106)),va="center",
                        fontsize=font,transform=footer.transAxes)
            for ext in ("pdf","png"):
                target=out/f"{stem}_{mode}.{ext}"
                epoch=datetime(2000,1,1,tzinfo=timezone.utc)
                file_meta=({"Creator":"PAPERFIX","CreationDate":epoch,"ModDate":epoch}
                           if ext=="pdf" else {"Software":"PAPERFIX"})
                fig.savefig(target,dpi=dpi,metadata=file_meta)
                outputs[target]=inputs
            plt.close(fig)
            target=captions/f"{stem}_{mode}.md"
            replace(target,f"**{TIER}.** {caption}\n\n{metadata}.\n")
            outputs[target]=inputs
        def pair(title,h):
            return frame(2 if single else 1,1 if single else 2,width,h if single else 3.9,title)
        def band(ax):
            ax.axvspan(-PE,PE,color="#e5e7eb",zorder=0)
            ax.axvline(0,color=color["truth"],linewidth=.65)
        def err_x(ax,row,y,**kw):
            ax.errorbar(row.point_pp,y,xerr=[[row.point_pp-row.ci_low_pp],[row.ci_high_pp-row.point_pp]],
                        capsize=2,linestyle="none",**kw)
        def err_y(ax,rows,x,**kw):
            y=np.array([r.point_pp for r in rows])
            lower=np.array([r.ci_low_pp for r in rows])
            upper=np.array([r.ci_high_pp for r in rows])
            ax.errorbar(x,y,yerr=np.vstack([y-lower,upper-y]),capsize=2,**kw)
            return y

        fig,(a,b),foot=pair("Absolute lock and change in probe gain",6.1)
        vals={}
        for arm in ARMS:
            rows=[lookup("one_factor",probe,arm+"_lock") for probe in PROBES]
            vals[arm]=err_y(a,rows,[0,1],color=color[arm],marker=marker[arm],label=ALIAS[arm])
            for i,v in enumerate(vals[arm]):
                a.annotate(f"{v:.1f}",(i,v),xytext=(-6 if i==0 else 6,0),textcoords="offset points",
                           ha="right" if i==0 else "left",va="center",color=color[arm])
        a.set(xticks=[0,1],xticklabels=[ALIAS[p] for p in PROBES],xlim=(-.27,1.27),
              ylabel="Lock (%)",title=f"One-factor labels at ±{PRIMARY/1000:g} kHz")
        a.legend(loc="upper left")
        band(b)
        metrics=("ppo_gain","bayes_gain","bayes_gain_minus_ppo_gain")
        gain=[lookup("one_factor","dither_minus_rabi",m) for m in metrics]
        for i,r in enumerate(gain):
            err_x(b,r,i,marker="o",color=color[("ppo","bayes","truth")[i]])
        b.set(yticks=range(3),yticklabels=["PPO gain","Bayesian gain","Bayesian gain − PPO gain"],
              xlabel="Change in lock (pp)",title="Dither minus centered Rabi")
        b.invert_yaxis()
        cap=(f"At ±{PRIMARY:,} Hz across {int(gain[2].labels)} one-factor labels, mean lock increased "
             f"from {vals['ppo'][0]:.2f}% to {vals['ppo'][1]:.2f}% for frozen PPO and from "
             f"{vals['bayes'][0]:.2f}% to {vals['bayes'][1]:.2f}% for the nominal Bayesian tracker. "
             f"The nominal Bayesian tracker gain minus PPO gain was {ci(gain[2])}. "
             f"Bars are pointwise 95% bootstrap intervals and the gray band marks ±{PE} pp. "
             f"Within each matched condition, the probes use equal simulated shots per control step. "
             f"The evaluations are frozen and the cross-probe summary is retrospective.")
        publish(fig,foot,"figure1_probe_comparison",cap,[tables/"lock_results.csv"])

        fig,axes,foot,colorbar_axis=grid_frame(width,single)
        for ax,probe in zip(axes,PROBES):
            panel=grid[(grid.probe==probe)&(grid.family=="joint")&(grid.width_hz==PRIMARY)]
            pivot=panel.pivot(index="drift_sigma_hz",columns="readout_probability",values="ppo_minus_bayes_pp")
            im=ax.imshow(pivot,vmin=-LIMIT,vmax=LIMIT,cmap=cmap,origin="lower",aspect="auto")
            ax.grid(False)
            for (y,x),v in np.ndenumerate(pivot.to_numpy()):
                rgb=cmap(np.clip((v+LIMIT)/(2*LIMIT),0,1))[:3]
                ink="white" if np.dot(rgb,[.2126,.7152,.0722])<.49 else color["paper"]
                ax.text(x,y,f"{v:+.1f}",ha="center",va="center",color=ink,fontsize=font,
                        fontweight="semibold" if abs(v)<=PE else "normal")
            ax.set(title=ALIAS[probe],xticks=range(len(pivot.columns)),xticklabels=[f"{v:.2f}" for v in pivot.columns],
                   yticks=range(len(pivot.index)),yticklabels=[f"{v/1000:g}" for v in pivot.index],
                   xlabel="Readout flip probability",ylabel="Drift σ (kHz)" if single or probe=="rabi" else "")
            if not single and probe=="dither":
                ax.tick_params(axis="y",left=False,labelleft=False)
        fig.colorbar(im,cax=colorbar_axis,extend="both",
                     label="PPO − nominal Bayesian tracker (pp)")
        a,b=axes[2:]
        band(a)
        modes=("matched_settings_prefix","outside_overlap")
        shared_rabi=shared[shared.probe=="rabi"]
        for j,f in enumerate(FAMILIES):
            for i,s in enumerate(modes):
                r=shared_rabi[(shared_rabi.family==f)&(shared_rabi.subset==s)].iloc[0]
                err_x(a,r,i+(-.11 if j==0 else .11),color=color[f],marker=marker[f],label=("One-factor" if f=="one_factor" else "Joint grid") if not i else None)
        a.set(yticks=[0,1],yticklabels=["Shared prefix","Outside overlap"],ylim=(-.52,1.52),
              xlabel="Centered Rabi difference (pp)",title="Shared-setting check",xticks=[-10,-5,0,5],xlim=(-11,9))
        a.legend(loc="upper center",bbox_to_anchor=(.58,1.08),ncols=2)
        b.axis("off")
        abs_scores=[[ALIAS[p],*(f"{lookup('joint',p,arm+'_lock').point_pp:.2f}" for arm in ARMS)] for p in PROBES]
        summary=b.table(cellText=abs_scores,colLabels=["Probe","PPO (%)","Bayesian (%)"],cellLoc="left",
                        colLoc="left",loc="center",edges="horizontal",colWidths=[.46,.23,.30])
        summary.auto_set_font_size(False)
        summary.set_fontsize(font)
        summary.scale(1,1.35)
        shared_point=shared_rabi[(shared_rabi.family=="joint")&(shared_rabi.subset==modes[0])].iloc[0]
        outside=[shared_rabi[(shared_rabi.family==f)&(shared_rabi.subset==modes[1])].iloc[0] for f in FAMILIES]
        cap=(f"Cell values show PPO minus the nominal Bayesian tracker in pp at ±{PRIMARY:,} Hz. Joint means "
             f"were {ci(lookup('joint','rabi','ppo_minus_bayes'))} for centered Rabi and "
             f"{ci(lookup('joint','dither','ppo_minus_bayes'))} for dither. Across {int(shared_point.labels)} common "
             f"settings on the same {int(shared_point.prefix_episodes)}-episode prefix the centered-Rabi difference "
             f"was {ci(shared_point)} in each panel. Outside the overlap it was {ci(outside[0])} on "
             f"{int(outside[0].labels)} one-factor settings and {ci(outside[1])} on {int(outside[1].labels)} joint "
             f"settings. This analysis reuses episodes and policies. It provides neither independent replication "
             f"nor an isolated stressor interaction estimate. The shared color scale saturates beyond ±{LIMIT} pp.")
        publish(fig,foot,"figure2_joint_grid",cap,[tables/"lock_results.csv",tables/"grid_cells.csv",tables/"shared_settings.csv"])

        fig,axes,foot=pair("Lock versus tolerance",6.4)
        for ax,family in zip(axes,FAMILIES):
            for probe,shift,shape in zip(PROBES,(-.12,.12),("o","s")):
                for arm in ARMS:
                    rows=[lookup(family,probe,arm+"_lock",w) for w in widths]
                    err_y(ax,rows,np.arange(len(widths))+shift+(-.045 if arm=="ppo" else .045),color=color[arm],marker=shape,markersize=4,
                          linestyle="none",fillstyle="full" if arm=="ppo" else "none",
                          label=("PPO" if arm=="ppo" else "Bayesian")+" · "+("centered" if probe=="rabi" else "dither"))
            ax.set(title=ALIAS[family],xticks=range(len(widths)),xticklabels=[f"{w/1000:g}" for w in widths],
                   ylim=(0,101),xlabel="Lock half-width (kHz)",ylabel="Lock (%)")
        axes[0].legend(loc="lower right",ncols=2)
        g0,g1=(lookup("one_factor","rabi","ppo_minus_bayes",w) for w in (PRIMARY,widths[2]))
        cap=(f"Absolute post-burn-in lock at the {len(widths)} retained half-widths "
             f"({', '.join(f'{w/1000:g}' for w in widths)} kHz) with pointwise 95% bootstrap intervals. "
             f"PPO intervals vary model seeds and the nominal Bayesian tracker intervals vary episodes. "
             f"The one-factor centered-Rabi gap was {ci(g0)} at {PRIMARY/1000:g} kHz and {ci(g1)} at "
             f"{widths[2]/1000:g} kHz. Point offsets are for legibility. Only selected full step-error traces "
             f"are retained, so the sampled widths support no distribution dominance claim.")
        publish(fig,foot,"figure3_lock_tolerance",cap,[tables/"lock_results.csv"])

        fig,(a,b),foot=pair("Nominal probe response and information",6.4)
        x=response.detuning_hz/1000
        for ax in (a,b):
            ax.axvspan(-PRIMARY/1000,PRIMARY/1000,color="#e5e7eb",zorder=0)
            ax.axvline(0,color=color["truth"],linewidth=.65)
        for name,ink,linestyle,label in (("centered","rabi","-","Centered Rabi"),("flank","nominal","--","Fixed flank"),
                                        ("dither","dither","-","Two-point dither")):
            a.plot(x,response["dither_difference" if name=="dither" else name+"_response"],
                   color=color[ink],linestyle=linestyle,label=label)
            b.plot(x,response[name+"_info"],color=color[ink],linestyle=linestyle,label=label)
        a.set(xlabel="Tracking error (kHz)",ylabel="Probability / difference",title="Expected observations")
        b.set(xlabel="Tracking error (kHz)",ylabel="Information per shot (kHz⁻²)",title="Local Fisher information")
        for ax in (a,b): ax.legend(loc="best")
        values=fi.information_per_shot_khz_inv_sq
        cap=(f"The fixed flank is at +{fi.loc['flank','flank_offset_hz']/1000:g} kHz relative to the commanded "
             f"frequency. Dither allocates {int(fi.loc['dither','shots_positive']):,} of {joint_shots:,} shots to each "
             f"labelled channel. At zero tracking error, information per shot is {values.rabi:.5f}, {values.flank:.5f}, "
             f"and {values.dither:.5f} kHz⁻² for centered Rabi, the fixed flank, and dither, respectively. "
             f"The gray band marks ±{PRIMARY/1000:g} kHz. The curves describe nominal measurement geometry.")
        publish(fig,foot,"figure4_probe_response",cap,[tables/"probe_information.csv",tables/"probe_response.csv"],
                f"Analytic probability and information · surrogate · centered Rabi, flank and dither · "
                f"no model seeds · {joint_shots:,} nominal shots per step")
    return outputs


def figures(driver):
    commit("Regenerate visually checked publication displays",["publication.py"])
    outputs=draw(TABLES,ROOT/"figures",ROOT/"captions")
    return [f for target,inputs in outputs.items() for f in provenance(
            target,"publication.py:draw",[FIG_STYLE,LOGS/"sealed_input_manifest.csv",*inputs])]


def supplement(driver):
    from supplement import run
    return run(driver)


def ledger(driver):
    from supplement import ledger as run
    return run(driver)


def verify(driver):
    from supplement import verify as run
    return run(driver)

