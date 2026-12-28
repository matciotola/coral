"""Interpolation, shift, low-pass and correlation operators on (C, H, W) tensors."""

import numpy as np
import torch
from torch.nn.functional import conv2d, pad

RATIO = 4  # PAN/MS resolution ratio of every supported sensor

# Odd-phase taps of the symmetric 23-tap half-band interpolator (Aiazzi et al.).
HALF = 2 * np.array([0.305334091185, -0.072698593239, 0.021809577942,
                     -0.005192756653, 0.000807762146, -0.000060081482])
TAPS = np.concatenate([HALF[::-1], HALF])


def convolve(image, taps, axis, padding, mode="constant"):
    """Filter one axis (-2 rows, -1 columns) after padding it by (before, after)."""
    kernel = torch.as_tensor(np.array(taps), dtype=torch.float64, device=image.device)
    if axis == -1:
        return conv2d(pad(image[:, None], (*padding, 0, 0), mode), kernel.view(1, 1, 1, -1))[:, 0]
    return conv2d(pad(image[:, None], (0, 0, *padding), mode), kernel.view(1, 1, -1, 1))[:, 0]


def interpolate(image):
    """23-tap interpolation of the MS onto the PAN grid, with periodic borders."""
    kernel = np.zeros(23)
    kernel[::2], kernel[11] = TAPS, 1
    image = image.double()
    for offset in (1, 0):
        bands, height, width = image.shape
        grid = image.new_zeros(bands, 2 * height, 2 * width)
        grid[:, offset::2, offset::2] = image
        for axis in (-1, -2):
            grid = convolve(grid, kernel, axis, (11, 11), "circular")
        image = grid
    return image


def decimate(image):
    """Samples of the PAN grid that belong to the original MS grid."""
    return image[..., RATIO // 2::RATIO, RATIO // 2::RATIO]


def lowpass(pan, gain, size=41):
    """Gaussian filter matched to the PAN MTF, given its gain at the MS Nyquist frequency."""
    sigma = (size - 1) / (2 * RATIO) / np.sqrt(-2 * np.log(gain))
    axis = np.arange(size) - size // 2
    radius = np.hypot(*np.meshgrid(axis, axis))
    response = np.exp(-radius**2 / (2 * sigma**2))
    window = np.interp(radius, axis, np.kaiser(size, 0.5), right=0)
    kernel = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(response))).real * window
    kernel = torch.as_tensor(kernel.astype(np.float32), dtype=pan.dtype, device=pan.device)
    return conv2d(pad(pan[None], (size // 2,) * 4, "replicate"), kernel[None, None])[0]


class Shifter:
    """Translate an image by multiples of half a PAN pixel, with zeros outside the borders."""

    def __init__(self, image):
        down = convolve(image, TAPS, -2, (6, 5))
        self.phases = {(0, 0): image, (1, 0): down,
                       (0, 1): convolve(image, TAPS, -1, (6, 5)),
                       (1, 1): convolve(down, TAPS, -1, (6, 5))}

    def __call__(self, row, col):
        """`row` and `col` are signed numbers of half-pixel steps."""
        source = self.phases[row % 2, col % 2]
        row, col = row // 2, col // 2
        height, width = source.shape[-2:]
        shifted = torch.zeros_like(source)
        shifted[:, max(row, 0):height + min(row, 0), max(col, 0):width + min(col, 0)] = \
            source[:, max(-row, 0):height - max(row, 0), max(-col, 0):width - max(col, 0)]
        return shifted


class Correlation:
    """Absolute local correlation with a fixed reference over a square window."""

    def __init__(self, reference, half=8):
        self.half = half
        self.reference = self.center(reference)
        self.energy = self.total(self.reference**2).clip(1e-20)

    def total(self, image):
        w = 2 * self.half
        table = pad(image, (self.half,) * 4).cumsum(-1).cumsum(-2)
        return table[:, w:, w:] - table[:, :-w, w:] - table[:, w:, :-w] + table[:, :-w, :-w]

    def center(self, image):
        return image - self.total(image) / (2 * self.half)**2

    def __call__(self, image):
        image = self.center(image)
        energy = self.total(image**2).clip(1e-20)
        product = self.total(image * self.reference)
        return (product / ((energy * self.energy).sqrt() + 1e-20)).abs().float()
