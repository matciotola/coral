"""Reading and writing of GeoTIFF and MATLAB images as (H, W[, C]) arrays."""

from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

from .filters import decimate, interpolate


def readmat(path, *names):
    """The first of the named variables found in a .mat file."""
    try:
        data = loadmat(path, variable_names=names)
    except NotImplementedError:  # MATLAB v7.3 files are HDF5, with reversed axes
        import h5py
        with h5py.File(path) as file:
            data = {name: file[name][()].T for name in names if name in file}
    for name in names:
        if name in data:
            return data[name]
    raise KeyError(f"{path} must contain one of: {', '.join(names)}")


def read(path, *names):
    """Image and rasterio profile (None for .mat files)."""
    if Path(path).suffix.lower() == ".mat":
        return readmat(path, *names), None
    import rasterio
    with rasterio.open(path) as file:
        return np.moveaxis(file.read(), 0, -1), file.profile


def load(pan, ms):
    """PAN, MS on the PAN grid and PAN profile. The MS is interpolated if at its own resolution."""
    import torch
    pan, profile = read(pan, "I_PAN")
    ms, _ = read(ms, "I_MS", "I_MS_LR")
    pan = pan.reshape(pan.shape[:2])
    if pan.shape == tuple(4 * size for size in ms.shape[:2]):
        ms = interpolate(torch.as_tensor(ms.astype(np.float64)).movedim(-1, 0)).movedim(0, -1).numpy()
    elif pan.shape != ms.shape[:2]:
        raise ValueError(f"PAN {pan.shape} must be as large as the MS {ms.shape[:2]} or 4 times larger")
    if not (np.isfinite(pan).all() and np.isfinite(ms).all()):
        raise ValueError("The input images contain non-finite values")
    return pan, ms, profile


def save(path, ms, pan, profile):
    """Write the aligned MS with the data type of the PAN: .mat variables or a (Geo)TIFF."""
    if np.issubdtype(pan.dtype, np.integer):
        limits = np.iinfo(pan.dtype)
        ms = np.rint(ms.clip(limits.min, limits.max))
    ms = ms.astype(pan.dtype)
    if Path(path).suffix.lower() == ".mat":
        lowres = np.moveaxis(decimate(np.moveaxis(ms, -1, 0)), 0, -1)
        savemat(path, dict(I_MS=ms, I_MS_LR=lowres, I_PAN=pan), do_compression=True)
        return
    import rasterio
    height, width, bands = ms.shape
    options = dict(driver="GTiff", height=height, width=width, count=bands, dtype=ms.dtype)
    if profile:
        options.update(crs=profile["crs"], transform=profile["transform"])
    with rasterio.open(path, "w", **options) as file:
        file.write(np.moveaxis(ms, -1, 0))
