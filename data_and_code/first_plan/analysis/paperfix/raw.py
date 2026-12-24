"""Package version: read evaluations.csv and scores/ instead of the project's database and raw files."""

from contextlib import contextmanager
import csv
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from .paths import PACKAGE


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def indexed_rows():
    with (PACKAGE / 'evaluations.csv').open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row.update(split='sealed', json_path=row['evaluation'] + '.json', npz_path=(row['scores_file'], row['episodes'], int(row['scores_row'])),
                   model_seed=int(row['model_seed']) if row['model_seed'] else None, seed_base=int(row['seed_base']), episodes=int(row['episodes']))
    return rows


@lru_cache(maxsize=None)
def block(name, key):
    with np.load(PACKAGE / 'scores' / name) as archive:
        return archive[key]


class Scores:
    def __init__(self, location):
        self.name, self.episodes, self.row = location

    def __getitem__(self, metric):
        return block(self.name, f'{self.episodes}__{metric}')[self.row]


@contextmanager
def episodes(location):
    yield Scores(location)
