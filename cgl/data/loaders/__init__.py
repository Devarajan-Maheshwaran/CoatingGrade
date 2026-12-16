"""Dataset loaders.  Each returns uniform Sample objects.

Loaders raise :class:`cgl.data.errors.DatasetNotAvailable` when the dataset has
not been downloaded; they never fall back to fixtures or synthetic content.
"""
from cgl.data.errors import DatasetNotAvailable

from . import icd4, mavecodd, vt, zhoushan
from .icd4 import load_icd4
from .mavecodd import load_mavecodd
from .vt import load_vt
from .zhoushan import ZhoushanLoader, load as load_zhoushan

__all__ = [
    "vt",
    "zhoushan",
    "icd4",
    "mavecodd",
    "DatasetNotAvailable",
    "load_vt",
    "load_zhoushan",
    "ZhoushanLoader",
    "load_icd4",
    "load_mavecodd",
]
