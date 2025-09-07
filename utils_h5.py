# ========================= file: utils_h5.py =========================
import os
import numpy as np
import h5py
from PyQt5.QtCore import QSettings


def qsettings() -> QSettings:
    return QSettings("SimProject", "H5StarterModular")


def human_path(path: str) -> str:
    home = os.path.expanduser("~")
    return path.replace(home, "~")


def ensure_group(h5, path: str):
    parts = [p for p in path.split('/') if p]
    g = h5
    for p in parts:
        if p not in g:
            g = g.create_group(p)
        else:
            g = g[p]
    return g


def create_scalar_ds(h5, path: str, value: float):
    parent, name = os.path.split(path.rstrip('/'))
    g = ensure_group(h5, parent)
    if name in g:
        del g[name]
    g.create_dataset(name, data=np.array(value, dtype=float))


def save_xy(h5, path: str, x: np.ndarray, y: np.ndarray):
    arr = np.column_stack([x, y]).astype(float)
    parent, name = os.path.split(path.rstrip('/'))
    g = ensure_group(h5, parent)
    if name in g:
        del g[name]
    ds = g.create_dataset(name, data=arr, compression="gzip", compression_opts=4)
    ds.attrs.update({
        'Title':'',
        'X label':'',
        'Y label':'',
        'X unit':'',
        'Y unit':'',
    })


def read_xy(obj) -> tuple:
    data = np.array(obj)
    if data.ndim == 1:
        x = np.arange(data.size, dtype=float)
        y = data.astype(float)
    elif data.ndim == 2 and data.shape[1] >= 2:
        x = data[:, 0].astype(float)
        y = data[:, 1].astype(float)
    else:
        raise ValueError("Unsupported dataset shape for plotting/exporting.")
    return x, y