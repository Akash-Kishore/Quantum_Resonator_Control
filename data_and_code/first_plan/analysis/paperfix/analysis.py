"""Select exact sealed endpoints and summarize model-seed and episode units."""

from collections import defaultdict
import csv
from pathlib import Path
import re

import numpy as np
from scipy.stats import mannwhitneyu, t

from .paths import raw_root
from .raw import episodes, load_json


SPEC_PATH = Path(__file__).with_name('analysis_config.json')
LOCK = 'lock_w1000'


def settings():
    return load_json(SPEC_PATH)


def filename(row):
    return Path(row['json_path']).stem


def freeze_path():
    return raw_root() / 'configs' / 'frozen' / 'selection.json'


def select(rows, pattern, seed_ids, cells, budgets):
    by_seed = defaultdict(list)
    for row in rows:
        if re.fullmatch(pattern, filename(row)):
            by_seed[row['model_seed']].append(row)
    if set(by_seed) != set(seed_ids):
        raise ValueError(f'{pattern}: model seeds {sorted(by_seed)} differ from {seed_ids}')
    condition_sets = []
    for seed, group in by_seed.items():
        conditions = {row['condition'] for row in group}
        if len(group) != cells or len(conditions) != cells or {row['episodes'] for row in group} != set(budgets):
            raise ValueError(f'{pattern} seed {seed}: expected {cells} conditions and {budgets} episode budgets')
        condition_sets.append(conditions)
    if any(conditions != condition_sets[0] for conditions in condition_sets):
        raise ValueError(f'{pattern}: OFAT cells differ across seeds')
    return dict(sorted(by_seed.items()))


def compute_seed_vectors(group, key=LOCK):
    by_seed = {}
    for seed, rows in group.items():
        vectors = []
        for row in sorted(rows, key=lambda row: row['condition']):
            with episodes(row['npz_path']) as archive:
                vectors.append(archive[key])
        by_seed[seed] = vectors
    return by_seed


def bounds(values, confidence):
    values = np.asarray(values)
    if len(values) < 2:
        return None, None
    margin = t.ppf((1 + confidence) / 2, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return float(values.mean() - margin), float(values.mean() + margin)


def summarize(group, spec, key=LOCK, lower=False, vectors=None):
    vectors = compute_seed_vectors(group, key) if vectors is None else vectors
    means = {seed: float(np.mean([v.mean() for v in items])) for seed, items in vectors.items()}
    vals = np.asarray(list(means.values()))
    best = (min if lower else max)(means, key=means.get)
    all_rows = [row for rows in group.values() for row in rows]
    pool = np.concatenate([v for items in vectors.values() for v in items])
    lo, hi = bounds(vals, spec['confidence'])
    return dict(metric=key, engine=';'.join(sorted({row['engine'] for row in all_rows})),
                probe=';'.join(sorted({row['probe'] for row in all_rows})),
                evaluation_cell=';'.join(sorted({row['evaluation_cell'] for row in all_rows})),
                evaluation_seed_bases=';'.join(map(str, sorted({row['seed_base'] for row in all_rows}))),
                conditions=len({row['condition'] for row in all_rows}),
                condition_ids=';'.join(sorted({row['condition'] for row in all_rows})),
                episodes_per_cell=';'.join(map(str, sorted({row['episodes'] for row in all_rows}))),
                seed_count=len(means) if best is not None else 0,
                model_seeds=';'.join(map(str, means)) if best is not None else '',
                best_seed=best, best_seed_mean=means[best] if best is not None else None,
                seed_mean=float(vals.mean()) if best is not None else None,
                seed_sd=float(vals.std(ddof=1)) if len(vals) > 1 else None,
                seed_ci_low=lo, seed_ci_high=hi, pooled_episodes=len(pool), episode_pooled=float(pool.mean()),
                per_seed=';'.join(f'{seed}:{mean:.17g}' for seed, mean in means.items()) if best is not None else ''), means


def bootstrap_interval(values, spec, random_state=False):
    rng = (np.random.RandomState(spec['bootstrap_seed']) if random_state else
           np.random.default_rng(spec['bootstrap_seed']))
    boot = rng.choice(values, (spec['bootstrap_draws'], len(values)), replace=True).mean(axis=1)
    alpha = (1 - spec['confidence']) / 2
    return tuple(float(x) for x in np.quantile(boot, [alpha, 1 - alpha]))


def comparison(a, b, spec, random_state=False):
    if set(a) != set(b):
        raise ValueError('Paired seed interval requires the same model seeds in both arms')
    left = np.array([a[s] for s in a])
    right = np.array([b[s] for s in a])
    diffs = left - right
    test = mannwhitneyu(left, right, method='exact', alternative='two-sided')
    low, high = bootstrap_interval(diffs, spec, random_state)
    delta = np.mean((left[:, None] > right).astype(float) - (left[:, None] < right))
    return dict(mean_a=float(left.mean()), mean_b=float(right.mean()), mean_diff=float(diffs.mean()),
                test='Mann-Whitney U, independent samples', u=float(test.statistic), p_raw=float(test.pvalue),
                effect_cliffs_delta=float(delta), ci_low=low, ci_high=high, ci_method='paired model-seed bootstrap',
                per_seed_differences=';'.join(f'{s}:{v:.17g}' for s, v in zip(a, diffs)))


def holm(rows):
    ordered = sorted((row for row in rows if row.get('p_raw') is not None), key=lambda row: row['p_raw'])
    running = 0.
    for idx, row in enumerate(ordered):
        multiplier = len(rows) - idx
        running = max(running, min(1., row['p_raw'] * multiplier))
        row.update(holm_multiplier=multiplier, p_holm=running)


def save_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
