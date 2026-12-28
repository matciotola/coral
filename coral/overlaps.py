"""Supports are sorted flat pixel indices on the PAN grid."""

import numpy as np
from scipy.ndimage import distance_transform_edt


def extend(support, row, col, shape):
    """Union of a support and its source trace, for a shift in half PAN pixels.

    The source is the support translated by minus the shift. Every pixel it overlaps,
    even partially, is included; what falls outside the image is discarded.
    """
    height, width = shape
    rows, cols = np.divmod(support, width)
    parts = [support]
    for r in {-row // 2, (1 - row) // 2}:
        for c in {-col // 2, (1 - col) // 2}:
            y, x = rows + r, cols + c
            inside = (y >= 0) & (y < height) & (x >= 0) & (x < width)
            parts.append(y[inside] * width + x[inside])
    return np.unique(np.concatenate(parts))


def distance(support, pixels, width):
    """Euclidean distance of each pixel from the support."""
    rows, cols = np.divmod(np.concatenate([support, pixels]), width)
    rows, cols = rows - rows.min(), cols - cols.min()
    outside = np.ones((rows.max() + 1, cols.max() + 1), bool)
    outside[rows[:len(support)], cols[:len(support)]] = False
    return distance_transform_edt(outside)[rows[len(support):], cols[len(support):]]


def resolve(objects, shape):
    """Assign one shift to every pixel covered by the extended supports (-1 elsewhere).

    `objects` holds (support, extended, shift, score). Where proposals differ, objects
    whose original support contains the pixel exclude the others; then the highest score
    wins, then the closest original support, then the smallest shift index.
    """
    width = shape[1]
    ranked = sorted(objects, key=lambda item: (-item[3], item[2]))
    result = np.full(shape[0] * width, -1)
    for kind in (1, 0):  # extensions first, so that original supports overwrite them
        owner = np.full(result.size, -1)
        for index, item in enumerate(ranked):
            pixels = item[kind]
            taken = owner[pixels]
            owner[pixels[taken < 0]] = index
            for other in np.unique(taken[taken >= 0]):
                rival = ranked[other]
                if rival[3] == item[3] and rival[2] != item[2]:
                    tied = pixels[taken == other]
                    closer = distance(item[0], tied, width) < distance(rival[0], tied, width)
                    owner[tied[closer]] = index
        covered = owner >= 0
        shifts = np.array([item[2] for item in ranked], int)
        result[covered] = shifts[owner[covered]]
    return result.reshape(shape)
