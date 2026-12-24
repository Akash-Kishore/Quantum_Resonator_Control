"""Read-only access to sealed results and the regenerated evaluation index."""

from contextlib import closing, contextmanager
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

import numpy as np

from .paths import beneath, raw_root, work_root


METRIC_ARRAYS = ('lock_w500', 'lock_w1000', 'lock_w2000', 'lock_w3333', 'lock_w5000',
                 'rms', 'med_abs', 'p95_abs', 'max_abs', 'mean_reward', 'lock_lost', 'first_lock_time')
MODEL_SEED = re.compile(r'(?:^|[/\\])seed_(\d+)(?=$|[/\\])')
EVAL_CELLS = {'LG', 'LB', 'RG', 'RB'}
LEGACY_FIELDS = ('method', 'model_dir', 'cond_id', 'split', 'seed_base')


def digest(path):
    result = sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(1024 * 1024):
            result.update(block)
    return result.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def config_hash(cfg):
    return sha256(canonical(cfg).encode('utf-8')).hexdigest()


def legacy_key(data):
    return '|'.join(str(data.get(key) or '') for key in LEGACY_FIELDS)


def cli_engine(meta):
    match = re.search(r'(?:^|\s)--engine(?:\s+|=)(\w+)', meta.get('cmd', ''))
    return match.group(1) if match else None


def identity(meta, path):
    cfg = meta['cfg']
    match = MODEL_SEED.search(meta.get('model_dir') or meta['method'])
    return {
        'batch': path.stem.split('__')[0],
        'evaluation_cell': next((part for part in path.stem.split('__') if part in EVAL_CELLS), 'UNLABELLED'),
        'method': meta['method'], 'model_dir': meta.get('model_dir') or '',
        'model_seed': int(match.group(1)) if match else None,
        'condition': meta['cond_id'], 'split': meta['split'], 'seed_base': int(meta['seed_base']),
        'episodes': int(meta['episodes']), 'probe': cfg.get('probe', 'UNKNOWN'),
        'engine': cfg.get('engine', 'UNKNOWN'), 'cli_engine': cli_engine(meta), 'config_sha256': config_hash(cfg),
    }


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def npz_path(meta):
    return beneath(raw_root(), meta['npz_path'])


@contextmanager
def episodes(path):
    with np.load(path, allow_pickle=False) as archive:
        yield archive


@contextmanager
def read_db(path):
    with closing(sqlite3.connect(Path(path).resolve(strict=True).as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA query_only=ON')
        yield db


def open_index():
    return read_db(work_root() / 'db_new' / 'evaluations.sqlite')


def indexed_rows(batch=None, statuses=('VERIFIED',)):
    filters = ','.join('?' for _ in statuses)
    query = 'SELECT * FROM evaluations WHERE verification IN (' + filters + ')'
    params = list(statuses)
    if batch:
        query += ' AND batch=?'
        params.append(batch)
    with open_index() as db:
        return [dict(row) for row in db.execute(query + ' ORDER BY json_path', params)]
