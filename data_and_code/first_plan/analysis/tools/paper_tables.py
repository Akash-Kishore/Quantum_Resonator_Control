"""Regenerate sealed paper tables from verified episode arrays."""

from collections import defaultdict
import csv
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paperfix.analysis import (SPEC_PATH, bootstrap_interval, comparison, compute_seed_vectors,
                               freeze_path, holm, save_csv, select, settings, summarize)
from paperfix.paths import audit_root, historical_root, work_root
from paperfix.provenance import provenance
from paperfix.raw import indexed_rows, load_json


def protocol(rows):
    return {(r['condition'], r['seed_base'], r['episodes'], r['engine'], r['probe']) for r in rows}


def baseline_comparison(ppo_rows, baseline_rows, spec):
    if any(protocol(rows) != protocol(baseline_rows) for rows in ppo_rows.values()):
        raise ValueError('Episodes cannot be matched on condition, base, count, engine and probe')
    ppo_vectors = compute_seed_vectors(ppo_rows)
    ctl_array = np.stack(compute_seed_vectors({None: baseline_rows})[None])
    ppo_array = np.stack([np.stack(values) for values in ppo_vectors.values()])
    # The RNG uses the same episode index across conditions. Resample episode
    # indices together and condition on the retained PPO model seeds.
    per_episode_diff = (ppo_array.mean(axis=0) - ctl_array).mean(axis=0)
    per_episode_controller = ctl_array.mean(axis=0)
    low, high = bootstrap_interval(per_episode_diff, spec)
    ctl_low, ctl_high = bootstrap_interval(per_episode_controller, spec)
    return dict(mean_a=float(ppo_array.mean()), mean_b=float(ctl_array.mean()), mean_diff=float(per_episode_diff.mean()),
                ci_low=low, ci_high=high, ci_method='matched episode-index bootstrap conditional on frozen model seeds',
                baseline_ci_low=ctl_low, baseline_ci_high=ctl_high, test='no model-seed test for unreplicated controller')


def main():
    spec = settings()
    freeze = load_json(freeze_path())
    seeds = freeze['confirmatory_seeds']
    transfer_seeds = spec['transfer_seeds']
    ofat = spec['ofat_cells']
    work = work_root()
    manifest = work / 'db_new' / 'run_to_code_manifest.csv'
    index = work / 'db_new' / 'evaluations.sqlite'
    tables = work / 'tables'
    rows = [row for row in indexed_rows() if row['split'] == 'sealed']
    source = {SPEC_PATH: None, freeze_path(): None, manifest: None, index: None}
    bootstrap_seeds = {'Z1_bootstrap': spec['bootstrap_seed'], 'transfer_bootstrap': spec['transfer_bootstrap_seed'],
                       'Z1_model': seeds, 'transfer_model': transfer_seeds}
    transfer_spec = {**spec, 'bootstrap_seed': spec['transfer_bootstrap_seed']}
    master, contrasts = [], []
    p2_group, p2_scores, nominal, stress = {}, {}, {}, {}

    def save(name, items, sources=None):
        path = tables / (name + '.csv')
        save_csv(path, items)
        provenance([path], __file__, {**source, **(sources or {})}, bootstrap_seeds)

    def endpoint(name, groups):
        summary, means = summarize(groups, spec)
        item = {'endpoint': name, **summary}
        master.append(item)
        return item, means

    t2, t2_34 = [], []
    for config in freeze['confirmatory_configs']:
        pattern = rf'z1__{re.escape(config)}_s\d+__'
        p1 = select(rows, pattern + 'nom', seeds, 1, [1000])
        ramsey = config.startswith('rl__ramsey_iq__')
        applicable = spec['ramsey_applicable_ofat_cells'] if ramsey else ofat
        p2_group[config] = p2 = select(rows, pattern + 'ofat_.+', seeds, applicable, [300])
        nominal_summary, _ = endpoint(f'P1 {config}', p1)
        p2_summary, p2_scores[config] = endpoint(f'P2 {config}', p2)
        t2.append({'config': config, **{f'P1_{k}': v for k, v in nominal_summary.items()},
                   **{f'P2_{k}': v for k, v in p2_summary.items()}})
        # The requested equal 34-cell budget retains the three probe-specific
        # omega/tau cells for each probe and removes only Ramsey T2 cells.
        restricted = {seed: [r for r in group if not r['condition'].startswith('ofat_t2_')]
                      for seed, group in p2.items()}
        if any(len(group) != ofat for group in restricted.values()):
            raise ValueError(f'{config} restricted OFAT design does not contain {ofat} cells')
        alt, _ = summarize(restricted, spec)
        t2_34.append(dict(config=config, **alt, selection='Probe-applicable OFAT excluding Ramsey T2 sweeps'))
    save('T2_Z1_P1P2_per_config', t2)
    save('T2_34cell_sensitivity', t2_34)

    baselines = {}
    for row in rows:
        if row['batch'] != 'z1' or not row['condition'].startswith('ofat_') or not row['method'].startswith('ctrl:'):
            continue
        baselines.setdefault((row['method'], row['probe']), []).append(row)
    baseline_table = []
    for (method, probe), group in sorted(baselines.items()):
        summary, _ = endpoint(f'P2 {method} {probe}', {None: group})
        vectors = compute_seed_vectors({None: group})[None]
        lo, hi = bootstrap_interval(np.stack(vectors).mean(axis=0), spec)
        baseline_table.append(dict(method=method, **summary, episode_ci_low=lo, episode_ci_high=hi,
                                   interval='episode-index bootstrap across OFAT cells'))
    save('P2_controller_baselines', baseline_table)

    for contrast, (a, b) in freeze['contrast_sides'].items():
        stats = (baseline_comparison(p2_group[a], baselines[(b.split(' ')[0], 'dither')], spec)
                 if b.startswith('ctrl:') else comparison(p2_scores[a], p2_scores[b], spec, random_state=True))
        contrasts.append(dict(contrast=contrast, method_a=a, method_b=b, **stats))
    holm(contrasts)

    t4 = []
    for arm, batch in spec['transfer_arms'].items():
        for cell in spec['transfer_cells']:
            pattern = rf'{batch}__s15__{arm}_s\d+__{cell}__'
            group = select(rows, pattern + 'nom', transfer_seeds, 1, [1000])
            item, nominal[(arm, cell)] = endpoint(f'T4 {arm} to {cell}, nominal', group)
            t4.append(dict(train_arm=arm, eval_cell=cell, endpoint_type='nominal', **item))
        group = select(rows, rf'{batch}__s15__{arm}_s\d+__RB__ofat_.+', transfer_seeds, ofat, [300])
        _, stress[arm] = endpoint(f'P2T {arm}, RB OFAT', group)
    save('T4_transfer_matrix', t4)

    t5 = []
    for steps in spec['sample_steps']:
        ftb = (r'z2__s15__FTB_200000_s\d+__RB__nom' if steps == spec['sample_steps'][1] else
               rf'z2f__s15__FTB_{steps}_last_s\d+__RB__s{steps}__nom')
        for label, pattern in (('E4', rf'z2s__s15__E4_s\d+__RB__s{steps}__nom'), ('FTB', ftb)):
            item, _ = endpoint(f'T5 {label} {steps}, nominal RB', select(rows, pattern, transfer_seeds, 1, [1000]))
            best_validation = label == 'FTB' and steps == spec['sample_steps'][1]
            t5.append(dict(arm=label, steps=steps, checkpoint='best validation' if best_validation else 'snapshot', **item))
    save('T5_sample_efficiency', t5)

    _, stress['FTB_best'] = endpoint('P2T FTB best validation, RB OFAT', select(
        rows, r'z2__s15__FTB_200000_s\d+__RB__ofat_.+', transfer_seeds, ofat, [300]))
    _, stress['E4_snapshot'] = endpoint('P2T E4 200k snapshot, RB OFAT', select(
        rows, r'z2s__s15__E4_s\d+__RB__s200000__ofat_.+', transfer_seeds, ofat, [300]))
    recovered = spec['snapshot_recovered_seeds']
    primary = [seed for seed in transfer_seeds if seed not in recovered]
    last = {**select(rows, r'z2f__s15__FTB_200000_last_s(?:' + '|'.join(map(str, primary)) + r')__RB__s200000__ofat_.+',
                     primary, ofat, [300]),
            **select(rows, r'z2r__s15__FTB_200000_raw_s\d+__RB__s200000__ofat_.+', recovered, ofat, [300])}
    _, stress['FTB_snapshot'] = endpoint('P2T FTB 200k snapshot, RB OFAT', dict(sorted(last.items())))
    tr = []
    for label, a, b in (('TR-1', 'E1', 'E4'), ('TR-2', 'FTB_best', 'E4_snapshot'),
                        ('TR-4', 'E2', 'E1'), ('SENS-2R', 'FTB_snapshot', 'E4_snapshot')):
        tr.append(dict(contrast=label, method_a=a, method_b=b, **comparison(stress[a], stress[b], transfer_spec)))
    tr.extend(dict(contrast=key, status='PENDING') for key in ('TR-3', 'TR-5'))
    holm([row for row in tr if row['contrast'].startswith('TR-')])
    save('T1_Z1_contrasts', contrasts + [row for row in tr if row['contrast'] in ('TR-1', 'TR-2')])
    save('T3_Z2A_transfer', tr)
    save('T7_TR4', [row for row in tr if row['contrast'] == 'TR-4'])

    effects = defaultdict(list)
    for seed in transfer_seeds:
        a, b, c, d = (stress[arm][seed] for arm in ('E1', 'E2', 'E3', 'E4'))
        effects['lineshape'].append(((c - a) + (d - b)) / 2)
        effects['noise'].append(((b - a) + (d - c)) / 2)
        effects['interaction'].append((d - c) - (b - a))
    t6 = []
    for effect, values in effects.items():
        lo, hi = bootstrap_interval(np.array(values), transfer_spec)
        t6.append(dict(effect=effect, mean=np.mean(values), sd=np.std(values, ddof=1), ci_low=lo, ci_high=hi,
                       model_seeds=';'.join(map(str, transfer_seeds)), per_seed=';'.join(map(str, values)),
                       endpoint='RB OFAT', ci_method='paired model-seed bootstrap'))
    save('T6_gap_decomposition', t6)
    save('results_master', master)

    audits = []
    contrast_path = audit_root() / 'c_contrasts_recomputed.csv'
    with contrast_path.open(encoding='utf-8', newline='') as stream:
        prior = {r['contrast']: r for r in csv.DictReader(stream)}
    for row in contrasts:
        for field, old in (('p_raw', 'p_exact'), ('p_holm', 'holm_recomputed'), ('mean_diff', 'mean_diff'),
                           ('ci_low', 'ci_low'), ('ci_high', 'ci_high'), ('effect_cliffs_delta', 'effect')):
            expected = float(prior[row['contrast']][old])
            value = row.get(field)
            audits.append(dict(contrast=row['contrast'], field=field, audit=expected, paperfix=value,
                               match=value is not None and np.isclose(expected, value, rtol=1e-9, atol=1e-12)))
    save('contrast_audit_comparison', audits, {contrast_path: None})
    old_t2 = historical_root() / 'results' / 'tables_paper' / 'T2_Z1_P1P2_per_config.csv'
    with old_t2.open(encoding='utf-8-sig', newline='') as stream:
        published = {r['config']: r for r in csv.DictReader(stream)}
    audit_t2 = audit_root() / 't2_recomputed_9config.csv'
    with audit_t2.open(encoding='utf-8-sig', newline='') as stream:
        audited = {r['config']: r for r in csv.DictReader(stream)}
    checks = []
    for r in t2:
        label = r['config']
        checks.append(dict(config=label, p2_mean=r['P2_seed_mean'], p2_sd=r['P2_seed_sd'],
                           audit_mean=float(audited[label]['p2_mean']), audit_sd=float(audited[label]['p2_sd']),
                           published_mean=float(published[label]['P2_sealed_mean']), published_sd=float(published[label]['P2_sealed_sd']),
                           audit_match=np.isclose(r['P2_seed_mean'], float(audited[label]['p2_mean'])) and
                           np.isclose(r['P2_seed_sd'], float(audited[label]['p2_sd']))))
    save('T2_audit_comparison', checks, {old_t2: None, audit_t2: None})
    print(f'Generated {len(master)} endpoint summaries and {len(contrasts) + len(tr)} contrast entries')


if __name__ == '__main__':
    main()
