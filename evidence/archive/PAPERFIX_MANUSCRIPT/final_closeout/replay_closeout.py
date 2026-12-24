"""Rebuild the three FIX-5 displays and original flank table from saved data."""
import ast
import csv
from datetime import datetime, timezone
import importlib.metadata
import sys
import textwrap

import numpy as np
import pandas as pd

STEMS = ("figure1_probe_comparison", "figure2_joint_grid", "figure3_lock_tolerance")
PROBES = ("rabi", "dither")
ARMS = ("ppo", "bayes")
FAMILIES = ("one_factor", "joint")
WIDTHS = [500, 1000, 2000, 3333, 5000]
ENDPOINTS = ["point_pp","ci_low_pp","ci_high_pp"]

def original(ctx):
    spec, records = ctx.arm_metadata()
    settings = ("S0", "S1", "S2")
    probes = ("rabi", "flank", "dither")
    assert set(records) == {(s,p) for s in settings for p in probes}
    for setting in settings:
        assert len({records[setting,p]["drift_sha256"] for p in probes}) == 1, setting
    for a in records.values():
        source = ctx.verified(ctx.ARCHIVE / a["path"])
        with np.load(source, allow_pickle=False) as data:
            assert data["errors"].shape == (a["cfg"]["horizon"], a["episodes"]), source
            assert np.isfinite(data["errors"]).all(), source
            np.testing.assert_array_equal(data["episode_index"], np.arange(a["episodes"]), err_msg=str(source))
    source = ctx.ARCHIVE / "tables/flank_followup.csv"
    caption_source = ctx.ARCHIVE / "captions/flank_followup.md"
    receipt = ctx.receipt(source)
    ctx.receipt(caption_source)
    tables = ctx.ROOT / "replay/tables"
    expected = pd.read_csv(source)
    generated = []
    np_limit = 1e-9

    def tab(path, entries, tier):
        assert path == tables / "flank_followup.csv"
        observed = pd.DataFrame(entries)
        observed.insert(0, "evidence_tier", tier)
        assert len(observed) == len(expected) == 144
        numeric = ["point","ci_low","ci_high"]
        pd.testing.assert_frame_equal(observed.drop(columns=numeric), expected.drop(columns=numeric))
        np.testing.assert_allclose(observed[numeric], expected[numeric], rtol=0, atol=np_limit,
                                   err_msg="FIX-5 flank points / interval endpoints")
        error = float(np.abs(observed[numeric] - expected[numeric]).to_numpy().max())
        primary = observed[(observed.width_hz==1000)&(observed.arm_or_contrast=="dither_minus_flank")]
        pooled = primary[primary.setting == "equal_weight"].iloc[0]
        caption = caption_source.read_text(encoding="utf-8")
        headline = (f"±1,000 Hz was {pooled.point:+.2f} pp ({pooled.ci_low:+.2f} to {pooled.ci_high:+.2f}, "
                    "95% percentile interval), classified as dither leads.")
        assert headline in caption and f"{pooled.episodes:,} paired episodes per arm and setting" in caption
        assert pooled.ci_low > spec["equivalence_pp"]
        observed.to_csv(path, index=False)
        generated.extend(primary.to_dict("records"))
        ctx.save(ctx.ROOT / "replay/original_flank_verification.json",
                 dict(status="PASS", rows=len(observed), numeric_values_checked=len(observed)*len(numeric),
                      archived_table_sha256=receipt["sha256"], replay_table_sha256=ctx.sha(path),
                      interval_absolute_tolerance=np_limit, max_absolute_difference=error,
                      archived_caption_check="PASS", primary_rows=generated))
        print(f"Original FIX-5 flank table passed: {len(observed)} rows, max difference {error:.3g}")
        return path

    def only_table(selected):
        node, = selected
        last = next(i for i,x in enumerate(node.body) if isinstance(x,ast.Assign) and
                    isinstance(x.targets[0],ast.Name) and x.targets[0].id == "output")
        node.body = [x for x in node.body[:last+1] if not isinstance(x,ast.ImportFrom)]

    ns = dict(np=np, ROOT=ctx.ARCHIVE, DATA=ctx.ARCHIVE/"data_new", LOGS=ctx.ARCHIVE/"logs",
              RECEIPT=ctx.ARCHIVE/"logs/flank_plan_inputs.json", TABLES=tables, load=ctx.load, sha=ctx.sha,
              SEED=spec["paired_bootstrap_seed"], DRAWS=spec["paired_bootstrap_draws"], ARMS=probes,
              SETTINGS=settings, tab=tab, TIER="PRESPECIFIED-FOLLOWUP")
    ctx.functions(ctx.ARCHIVE/"code/flank.py", {"analyze"}, ns, only_table)["analyze"](None)

def render(ctx):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure
    from PIL import Image, ImageChops

    archive = ctx.ARCHIVE
    tables = archive / "tables"
    logs = archive / "logs"
    target = ctx.ROOT / "replay"
    render_root = ctx.ROOT / "scratch/figure_replay"
    render_figs = render_root / "figures"
    render_caps = render_root / "captions"
    for d in (render_root, render_figs, render_caps):
        d.mkdir(exist_ok=True)
    style_file = ctx.INPUTS / "PAPERFIX_FIGS/code/figstyle.py"
    for name in ("lock_results", "grid_cells", "shared_settings", "probe_information", "bootstrap_reconciliation"):
        ctx.receipt(tables/f"{name}.csv")
    for name in ("sealed_input_manifest.csv","sealed_extraction.json"):
        ctx.verified(logs/name)
    ctx.verified(style_file)
    known = {}
    for stem in STEMS:
        for mode in ("single","double"):
            for folder, suffix in (("figures","pdf"),("figures","png"),("captions","md")):
                ref = archive / folder / f"{stem}_{mode}.{suffix}"
                known[ref.name] = (ref,ctx.receipt(ref))

    def three_displays(selected):
        draw, = [x for x in selected if x.name=="draw"]
        # The archived routine also emits Figure 4. Exclude its final plotting block
        # and the unused Figure 4-only response table read.
        def assigns(node, name):
            return isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id==name
        response, = [x for x in draw.body if assigns(x,"response")]
        draw.body.remove(response)
        loop, = [x for x in draw.body if isinstance(x,ast.For)]
        fourth, = [i for i,node in enumerate(loop.body) if isinstance(node,ast.Assign) and any(
            isinstance(x,ast.Constant) and x.value=="Nominal probe response and information" for x in ast.walk(node))]
        loop.body = loop.body[:fourth]

    ns = dict(ast=ast, np=np, pd=pd, plt=plt, LinearSegmentedColormap=LinearSegmentedColormap,
              FIG_STYLE=style_file, LOGS=logs, source=ctx.verified, load=ctx.load,
              replace=lambda path,text:path.write_bytes(text.encode("utf-8")), datetime=datetime, timezone=timezone,
              textwrap=textwrap, PROBES=PROBES, ARMS=ARMS, FAMILIES=FAMILIES, PRIMARY=1000,
              TIER="EXPLORATORY-RETROSPECTIVE", PE=1, LIMIT=20,
              ALIAS=dict(rabi="Centered Rabi", dither="Two-point dither", flank="Fixed flank",
                         ppo="Frozen PPO", bayes="Nominal Bayesian tracker", one_factor="One-factor labels", joint="Joint grid"))
    ctx.functions(archive/"code/publication.py", {"style","frame","grid_frame","point","ci","draw"},ns,three_displays)
    # Check constants against the archived analysis and renderer assignments.
    for filename, names in (("analysis.py", ("TIER","PROBES","ARMS","FAMILIES","PRIMARY")),
                            ("publication.py", ("PE","LIMIT","ALIAS"))):
        tree = ast.parse(ctx.verified(archive/"code"/filename).read_text(encoding="utf-8-sig"))
        values = {x.targets[0].id:ast.literal_eval(x.value) for x in tree.body if isinstance(x,ast.Assign)
                  and isinstance(x.targets[0],ast.Name) and x.targets[0].id in names}
        assert values == {k:ns[k] for k in names}, (filename,values)

    lock = pd.read_csv(tables/"lock_results.csv")
    grid = pd.read_csv(tables/"grid_cells.csv")
    shared = pd.read_csv(tables/"shared_settings.csv")
    raw = pd.read_csv(logs/"sealed_input_manifest.csv")
    extracted = ctx.load(logs/"sealed_extraction.json")
    assert extracted["widths"] == WIDTHS
    aliases = ns["ALIAS"]
    checked = {}
    display_rows = {stem:[] for stem in STEMS}
    abs_rows = {stem:[] for stem in STEMS}
    original_save = Figure.savefig

    def rows(family, probe, metric, widths=(1000,)):
        return [ns["point"](lock, family, probe, w, metric) for w in widths]

    def intervals(container, sources, horizontal, coordinates, discrete=False):
        artist, _, bars = container.lines
        axis = 0 if horizontal else 1
        center = np.asarray(artist.get_data()[axis], dtype=float)
        positions = np.asarray(artist.get_data()[1-axis], dtype=float)
        segments = np.array(bars[0].get_segments())
        np.testing.assert_allclose(positions, coordinates, atol=1e-12, rtol=0)
        np.testing.assert_allclose(center,[row.point_pp for row in sources],atol=1e-12,rtol=0)
        np.testing.assert_allclose(segments[:,:,axis], [[r.ci_low_pp,r.ci_high_pp] for r in sources],
                                   atol=1e-12,rtol=0)
        if discrete:
            assert artist.get_linestyle() in ("None","none",""), artist.get_linestyle()
        return [(p, s[0],s[1]) for p,s in zip(center,segments[:,:,axis])]

    def ranges(ax):
        return dict(title=ax.get_title(), xlabel=ax.get_xlabel(), ylabel=ax.get_ylabel(),
                    xlim=list(ax.get_xlim()), ylim=list(ax.get_ylim()), xscale=ax.get_xscale(), yscale=ax.get_yscale(),
                    xlabels=[x.get_text() for x in ax.get_xticklabels()], ylabels=[y.get_text() for y in ax.get_yticklabels()])

    def collect(stem, sources, values, panel, mode, **extra):
        if mode=="double":
            for row, (p,low,high) in zip(sources,values):
                display_rows[stem].append(dict(panel=panel, **row.to_dict(), artist_point_pp=p,
                                               artist_ci_low_pp=low, artist_ci_high_pp=high, **extra))

    def validate(figure, filename, **kwargs):
        if filename.suffix == ".pdf":
            mode = filename.stem.rsplit("_", 1)[1]
            stem = filename.stem.rsplit("_", 1)[0]
            axes = figure.axes
            headers = ctx.load(logs/"sealed_extraction.json")
            footer = " ".join(axes[-1 if stem!=STEMS[1] else -2].texts[0].get_text().split())
            assert f"{len(headers['model_seeds'])} PPO model seeds" in footer
            assert f"{raw.shots.min():,}–{raw.shots.max():,} one-factor and 1,024 joint shots per step" in footer
            if stem==STEMS[0]:
                a,b = axes[:2]
                assert [t.get_text() for t in a.get_xticklabels()]==[aliases[p] for p in PROBES]
                assert a.get_ylabel()=="Lock (%)" and b.get_xlabel()=="Change in lock (pp)"
                assert [t.get_text() for t in b.get_yticklabels()] == ["PPO gain","Bayesian gain","Bayesian gain − PPO gain"]
                assert len(a.containers)==2 and len(b.containers)==3
                for arm,container in zip(ARMS,a.containers):
                    sources=[rows("one_factor",p,arm+"_lock")[0] for p in PROBES]
                    collect(stem,sources,intervals(container,sources,False,[0,1]),"absolute",mode)
                for i,(metric,container) in enumerate(zip(("ppo_gain","bayes_gain","bayes_gain_minus_ppo_gain"),b.containers)):
                    sources=rows("one_factor","dither_minus_rabi",metric)
                    collect(stem,sources,intervals(container,sources,True,[i]),"gain",mode)
                assert [a.get_text() for a in a.texts] == [f"{rows('one_factor',p,arm+'_lock')[0].point_pp:.1f}"
                                                            for arm in ARMS for p in PROBES]
            elif stem==STEMS[1]:
                a,b,c,d = axes[:4]
                for probe,ax in zip(PROBES,(a,b)):
                    panel = grid[(grid.probe==probe)&(grid.family=="joint")&(grid.width_hz==1000)]
                    pivot = panel.pivot(index="drift_sigma_hz",columns="readout_probability",values="ppo_minus_bayes_pp")
                    im, = ax.images
                    assert ax.get_title()==aliases[probe] and ax.get_xlabel()=="Readout flip probability"
                    assert im.get_clim()==(-20,20) and im.origin=="lower"
                    assert [t.get_text() for t in ax.get_xticklabels()]==[f"{v:.2f}" for v in pivot.columns]
                    if mode=="single" or probe=="rabi":
                        assert [t.get_text() for t in ax.get_yticklabels()]==[f"{v/1000:g}" for v in pivot.index]
                    np.testing.assert_array_equal(im.get_array(),pivot.to_numpy())
                    np.testing.assert_allclose(panel.ppo_lock_pp-panel.bayes_lock_pp,panel.ppo_minus_bayes_pp,atol=1e-10,rtol=0)
                    assert [t.get_text() for t in ax.texts] == [f"{v:+.1f}" for v in pivot.to_numpy().flat]
                    if mode=="double":
                        for (i,j),v in np.ndenumerate(pivot.to_numpy()):
                            source, = panel[(panel.drift_sigma_hz==pivot.index[i])&
                                            (panel.readout_probability==pivot.columns[j])].to_dict("records")
                            display_rows[stem].append(dict(panel="heatmap",**source,artist_point_pp=float(im.get_array()[i,j])))
                assert axes[-1].get_ylabel()=="PPO − nominal Bayesian tracker (pp)"
                assert [t.get_text() for t in c.get_yticklabels()]==["Shared prefix","Outside overlap"]
                assert c.get_xlim()==(-11,9) and c.get_xlabel()=="Centered Rabi difference (pp)"
                assert len(c.containers)==4
                for j,family in enumerate(FAMILIES):
                    for i,subset in enumerate(("matched_settings_prefix","outside_overlap")):
                        source, = [r for _,r in shared.iterrows() if (r.family,r.probe,r.subset)==(family,"rabi",subset)]
                        collect(stem,[source],intervals(c.containers[j*2+i],[source],True,[i+(-.11 if j==0 else .11)]),
                                "shared-setting check",mode)
                summary, = list(d.tables)
                assert [summary.get_celld()[0,i].get_text().get_text() for i in range(3)]==["Probe","PPO (%)","Bayesian (%)"]
                for i, probe in enumerate(PROBES,1):
                    assert summary.get_celld()[i,0].get_text().get_text()==aliases[probe]
                    for j,arm in enumerate(ARMS,1):
                        row = rows("joint",probe,arm+"_lock")[0]
                        shown = summary.get_celld()[i,j].get_text().get_text()
                        assert shown == f"{row.point_pp:.2f}"
                        if mode=="double":
                            abs_rows[stem].append(dict(panel="absolute summary",**row.to_dict(),artist_table_display=shown))
            else:
                for ax,family in zip(axes,FAMILIES):
                    assert ax.get_xlabel()=="Lock half-width (kHz)" and ax.get_ylabel()=="Lock (%)"
                    assert ax.get_ylim()==(0,101) and ax.get_title()==aliases[family]
                    assert [t.get_text() for t in ax.get_xticklabels()]==[f"{w/1000:g}" for w in WIDTHS]
                    assert len(ax.containers)==4
                    for i,probe in enumerate(PROBES):
                        for j,arm in enumerate(ARMS):
                            source = rows(family,probe,arm+"_lock",WIDTHS)
                            coordinates = np.arange(5)+(-.12 if i==0 else .12)+(-.045 if j==0 else .045)
                            collect(stem,source,intervals(ax.containers[i*2+j],source,False,coordinates,discrete=True),
                                    "tolerance",mode)
            original_save(figure,filename,**kwargs)
            checked[filename.stem] = [ranges(ax) for ax in axes]
            return
        original_save(figure,filename,**kwargs)

    Figure.savefig = validate
    try:
        emitted = ns["draw"](tables,render_figs,render_caps)
    finally:
        Figure.savefig = original_save
    assert set(p.name for p in emitted)==set(known)
    archived_versions = next(iter(known.values()))[1]["versions"]
    installed_versions = {package:importlib.metadata.version(package) for package in archived_versions}
    outcomes = []
    for path in emitted:
        ref, provenance = known[path.name]
        archive_hash, output_hash = provenance["sha256"], ctx.sha(path)
        equal = archive_hash == output_hash
        state = "byte-identical" if equal else "different bytes"
        if path.suffix==".md":
            text = path.read_text(encoding="utf-8")
            assert text==ref.read_text(encoding="utf-8"), f"caption differs from authoritative FIX-5 caption: {path.name}"
            if not equal:
                state = "identical caption text with different line endings"
            mode = path.stem.rsplit("_",1)[-1]
            stem = path.stem[:-(len(mode)+1)]
            expected_numbers = []
            ci = ns["ci"]
            if stem==STEMS[0]:
                expected_numbers += [f"{rows('one_factor',p,a+'_lock')[0].point_pp:.2f}%" for a in ARMS for p in PROBES]
                gain = rows("one_factor","dither_minus_rabi","bayes_gain_minus_ppo_gain")[0]
                expected_numbers += [str(gain.labels),ci(gain),"±1,000 Hz","95%","±1 pp"]
            elif stem==STEMS[1]:
                expected_numbers += [ci(rows("joint",p,"ppo_minus_bayes")[0]) for p in PROBES]
                for _,r in shared[shared.probe=="rabi"].iterrows():
                    expected_numbers += [ci(r), str(r.labels)]
                expected_numbers += ["100-episode prefix","±1,000 Hz","±20 pp"]
            else:
                expected_numbers += [ci(r) for r in rows("one_factor","rabi","ppo_minus_bayes",[1000,2000])]
                expected_numbers += ["(0.5, 1, 2, 3.333, 5 kHz)","pointwise 95%"]
            assert all(token in text for token in expected_numbers), (path,expected_numbers)
        if path.suffix==".png" and not equal:
            with Image.open(ref) as before, Image.open(path) as after:
                if before.size == after.size and not ImageChops.difference(before.convert("RGB"),after.convert("RGB")).getbbox():
                    state = "identical raster pixels with different encoding"
                else:
                    state = "different raster bytes and pixels; source artists, intervals, labels and scales verified"
        if path.suffix==".pdf" and not equal:
            state = "different PDF encoding; exact source artists and caption text checked"
        if not equal:
            ctx.record("replay difference",f"{state}; expected {archive_hash}; observed {output_hash}",
                       str(ref),archive_hash,"verified by source and caption checks",output=str(path))
        outcomes.append(dict(name=path.name, archived_path=ctx.EXPECTED[ref]["original"],
                             expected_sha256=archive_hash, observed_sha256=output_hash, status=state))
    assert len(checked)==6 and {k:len(v) for k,v in display_rows.items()}==dict(zip(STEMS,(7,54,40)))
    comp_tables = ("probe_comparison_values.csv","joint_grid_and_shared_values.csv","lock_tolerance_values.csv")
    for stem,name in zip(STEMS,comp_tables):
        pd.DataFrame(display_rows[stem]+abs_rows[stem]).to_csv(target/"tables"/name,index=False)
    for path in emitted:
        dest=target/("captions" if path.suffix==".md" else "figures")/path.name
        dest.write_bytes(path.read_bytes())
        assert ctx.sha(dest)==ctx.sha(path)
    versions_recon = pd.read_csv(tables/"bootstrap_reconciliation.csv")
    ctx.save(target/"figure_verification.json",dict(status="PASS", env=dict(python=sys.version,
             installed=installed_versions,pillow=importlib.metadata.version("Pillow"),backend=matplotlib.get_backend()),
             archived=dict(python=next(iter(known.values()))[1]["python"], versions=archived_versions),
             outputs=outcomes, sources=[str(x) for x in (style_file,logs/"sealed_input_manifest.csv",
                 logs/"sealed_extraction.json",tables/"lock_results.csv",tables/"grid_cells.csv",tables/"shared_settings.csv",
                 tables/"probe_information.csv",tables/"bootstrap_reconciliation.csv")],
             axes=checked, historical_interval_endpoints_over_0_01_pp=int(versions_recon.exceeds_001_pp.sum()),
             historical_max_endpoint_difference_pp=float(versions_recon.difference_pp.abs().max())))
    print(f"{len(checked)} layouts checked; {sum('byte-identical'==m['status'] for m in outcomes)}/{len(outcomes)} exports byte-identical")

