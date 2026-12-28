"""CORAL: object-wise coregistration of a multispectral image to its panchromatic."""

import numpy as np
import torch

from .filters import Correlation, Shifter, decimate, interpolate, lowpass
from .overlaps import extend, resolve

# gsd: PAN ground sampling distance [m]. gain: PAN MTF gain at the MS Nyquist frequency.
# groups: bands acquired by the same MS scanner, which are registered together.
SENSORS = {
    "WV3": dict(gsd=0.31, gain=0.14, groups=[[1, 2, 4, 6], [0, 3, 5, 7]]),
    "WV2": dict(gsd=0.46, gain=0.11, groups=[[1, 2, 4, 6], [0, 3, 5, 7]]),
    "GE1": dict(gsd=0.41, gain=0.16, groups=[[0, 1, 2, 3]]),
}


def regrid(ms):
    """Keep only the samples of the original MS grid and interpolate them again."""
    return interpolate(decimate(ms.float())).float().double()


def intensity(ms, reference):
    """Least-squares combination of the bands that best matches the low-pass PAN."""
    bands = ms.flatten(1).T.cpu()
    weights = torch.linalg.pinv(bands) @ reference.flatten().cpu()
    return torch.tensordot(weights.to(ms.device), ms, 1)[None]


def harmonize(ms, reference):
    """Haze-corrected radiometric harmonization (Alparone et al.)."""
    model = torch.cat([torch.ones_like(reference), ms]).flatten(1).T
    weights = torch.linalg.lstsq(model, reference.flatten()[:, None]).solution[:, 0]
    weights = weights.float().double()  # single precision, as in the published results
    haze = weights[0] + weights[1:] @ ms.amin((1, 2))
    fitted = (model @ weights).view_as(reference)
    return ms * (reference - haze) / (fitted - haze + 1e-7)


def align(ms, reference, supports, globalsize=9, localsize=25):
    """Global shift, then one shift per object, for the bands of a single MS scanner."""
    correlation = Correlation(reference)

    # Global shift: highest correlation averaged over the image.
    center = globalsize // 2
    shifted = Shifter(intensity(ms, reference))
    scores = [correlation(shifted(row - center, col - center)).mean().item()
              for row in range(globalsize) for col in range(globalsize)]
    row, col = divmod(int(np.argmax(scores)), globalsize)
    ms = regrid(Shifter(ms)(row - center, col - center))

    # Local shift: highest correlation at each pixel, first candidate on ties.
    center = localsize // 2
    shifted = Shifter(intensity(ms, reference))
    best = torch.full_like(reference, -1, dtype=torch.float32)
    local = torch.zeros_like(reference, dtype=torch.int64)
    for index in range(localsize**2):
        row, col = divmod(index, localsize)
        score = correlation(shifted(row - center, col - center))
        better = score > best
        best = torch.where(better, score, best)
        local[better] = index
    rows, cols = np.divmod(local.flatten().cpu().numpy(), localsize)

    def consensus(support):
        """Most frequent row and column shift inside a support, as a single index."""
        return int(np.bincount(rows[support]).argmax() * localsize + np.bincount(cols[support]).argmax())

    shape = tuple(reference.shape[-2:])
    background = np.ones(rows.size, bool)
    for support in supports:
        background[support] = False
    background = np.flatnonzero(background)
    fallback = consensus(background) if background.size else center * localsize + center

    # An object's score is its mean correlation at the consensus shift.
    shifts = [consensus(support) for support in supports]
    scores = np.zeros(len(supports))
    for shift in set(shifts):
        row, col = divmod(shift, localsize)
        score = correlation(shifted(row - center, col - center)).flatten().cpu().numpy()
        for index in np.flatnonzero(np.equal(shifts, shift)):
            scores[index] = score[supports[index]].mean(dtype=np.float64)

    objects = []
    for support, shift, score in zip(supports, shifts, scores):
        row, col = divmod(shift, localsize)
        objects.append((support, extend(support, row - center, col - center, shape), shift, score))
    field = resolve(objects, shape)
    field[field < 0] = fallback

    shifted = Shifter(ms)
    aligned = torch.zeros_like(ms)
    for shift in np.unique(field):
        row, col = divmod(int(shift), localsize)
        region = torch.as_tensor(field == shift, device=ms.device)
        aligned[:, region] = shifted(row - center, col - center)[:, region]
    return regrid(aligned)


def coregister(ms, pan, sensor, supports, harmonization=True, device=None):
    """Align an MS image to the PAN.

    ms: (H, W, C) array already on the PAN grid; pan: (H, W) array.
    supports: one sorted array of flat PAN pixel indices per object
    (see `segmentation.segment` and `segmentation.fromlabels`).
    Returns the (H, W, C) float32 aligned image, in the input radiometry.
    """
    sensor = SENSORS[sensor]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    scale = 2048 if pan.max() > 1 else 1
    ms = torch.as_tensor(ms.astype(np.float64) / scale, device=device).movedim(-1, 0)
    pan = torch.as_tensor(pan.astype(np.float64) / scale, device=device)[None]
    reference = lowpass(pan, sensor["gain"])
    result = torch.empty_like(ms)
    with torch.inference_mode():
        for bands in sensor["groups"]:
            aligned = align(ms[bands], reference, supports)
            result[bands] = harmonize(aligned, reference) if harmonization else aligned
    return (result.float() * scale).movedim(0, -1).cpu().numpy()
