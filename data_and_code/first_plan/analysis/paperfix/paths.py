"""Package version: every input and output is inside this folder."""

from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2]


def work_root():
    return PACKAGE / 'results'


def raw_root():
    return PACKAGE / 'qstudy'


def historical_root():
    return PACKAGE / 'analysis' / 'reference'


audit_root = historical_root
