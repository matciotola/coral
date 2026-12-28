"""Quick check on a synthetic scene: python tests/check.py"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[1]))
from coral import coregister, segmentation
from coral.coregistration import regrid
from coral.filters import Shifter, decimate, interpolate, lowpass
from coral.overlaps import extend, resolve

# Overlaps: agreement, original support over extensions, highest score, nearest support.
one, two = np.array([9]), np.array([11])
objects = [(one, np.array([9, 10]), 7, 0.9), (two, np.array([10, 11]), 5, 0.8)]
assert resolve(objects, (4, 8)).ravel()[9:12].tolist() == [7, 7, 5]
assert resolve(objects + [(np.array([10]), np.array([10]), 3, 0.1)], (4, 8)).ravel()[10] == 3
tied = [(one, np.array([9, 10]), 7, 0.5), (np.array([12]), np.array([10, 12]), 5, 0.5)]
assert resolve(tied, (4, 8)).ravel()[10] == 7

# Extended support: a half-pixel shift touches two pixels, nothing wraps around the border.
assert extend(np.array([9]), 0, 1, (4, 8)).tolist() == [8, 9]
assert extend(np.array([8]), 0, 2, (4, 8)).tolist() == [8]

# A textured object moved by (1, -2) PAN pixels must come back over its support.
torch.manual_seed(0)
pan = lowpass(torch.rand(1, 128, 128, dtype=torch.float64), 0.16)
moved = Shifter(pan)(2, -4)
labels = np.zeros((128, 128), int)
labels[40:88, 40:88] = 1
scene = pan.clone()
scene[:, 36:92, 36:92] = moved[:, 36:92, 36:92]
gains = torch.tensor([0.5, 0.8, 1.0, 1.2], dtype=torch.float64)[:, None, None]
ms = interpolate(decimate(scene * gains)).movedim(0, -1).numpy()
aligned = coregister(ms, pan[0].numpy(), "GE1", segmentation.fromlabels(labels), harmonization=False, device="cpu")
exact = regrid(Shifter(regrid(torch.as_tensor(ms).movedim(-1, 0)))(-2, 4)).movedim(0, -1).numpy()
inside = (slice(52, 76), slice(52, 76))
before, after = (np.abs(image - exact)[inside].max() for image in (ms, aligned))
assert after < 0.02 * before, (before, after)  # not zero: the 23-tap filter reaches past the object border
print("ok")
