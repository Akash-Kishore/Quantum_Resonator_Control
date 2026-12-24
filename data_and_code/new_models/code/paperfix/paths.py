"""Resolve protected inputs and writable outputs from separate roots."""

import os
from pathlib import Path


CODE = Path(__file__).resolve().parents[1]


def work_root():
    root = Path(os.environ.get('QSTUDY_WORK_ROOT', CODE.parent)).resolve(strict=True)
    if root != CODE.parent:
        raise ValueError('QSTUDY_WORK_ROOT must contain this PAPERFIX code checkout')
    return root


def input_root(variable):
    return Path(os.environ[variable]).resolve(strict=True)


def raw_root():
    return input_root('QSTUDY_RAW_ROOT')


def historical_root():
    return input_root('QSTUDY_HISTORICAL_ROOT')


def audit_root():
    return input_root('QSTUDY_AUDIT_ROOT')


def beneath(root, path):
    full = (root / path).resolve()
    if not full.is_relative_to(root):
        raise ValueError(f'Path outside the configured root: {path}')
    return full
