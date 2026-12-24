"""Read the scores of the first plan by the name of the evaluation, for example z1__rl__dither__plain_s101__nom."""
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIRST = ROOT / "first_plan"


@lru_cache(None)
def evaluations():
    with open(FIRST / "evaluations.csv", newline="", encoding="utf-8") as stream:
        return {row["evaluation"]: row for row in csv.DictReader(stream)}


@lru_cache(None)
def array(name, key):
    with np.load(FIRST / "scores" / name) as archive:
        return archive[key]


class stored:
    """One evaluation. stored(name)["lock_w1000"] gives the lock of each episode within ±1,000 Hz."""

    def __init__(self, name):
        self.row = evaluations()[name]

    def __getitem__(self, measure):
        return array(self.row["scores_file"], f"{self.row['episodes']}__{measure}")[int(self.row["scores_row"])]

    def __enter__(self):
        return self

    def __exit__(self, *error):
        return False
