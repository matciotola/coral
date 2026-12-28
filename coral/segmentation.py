"""Object supports from SAM3 text prompts, or from a user-provided label image.

SAM3 is an external dependency under its own license: none of its code is included here.
"""

import math
import sys
from contextlib import nullcontext
from unittest.mock import MagicMock

import numpy as np
import torch
from torch.overrides import TorchFunctionMode

from .coregistration import SENSORS

# Smallest accepted object per prompt: at least `pixels`, and `fraction` of a reference area [m2].
PROMPTS = {"vehicle": dict(pixels=20, fraction=0.6, area=2.0 * 0.5),
           "building": dict(pixels=200, fraction=0.3, area=5.0 * 5.0)}


class WithoutCuda(TorchFunctionMode):
    """Redirect to the CPU the "cuda" devices that SAM3 hard-codes."""

    def __torch_function__(self, function, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if str(kwargs.get("device")).startswith("cuda"):
            kwargs["device"] = "cpu"
        if function is torch.Tensor.pin_memory:
            return args[0]
        return function(*args, **kwargs)


def load(checkpoint, resolution):
    """SAM3 image processor. Weights come from Hugging Face unless a checkpoint is given."""
    # Imported by SAM3 only for training and video tracking; not available on every platform.
    missing = []
    for name in ("triton", "triton.language", "decord"):
        try:
            __import__(name)
        except ImportError:
            sys.modules[name] = MagicMock()
            missing.append(name)
    try:
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model
    finally:
        for name in missing:
            del sys.modules[name]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_sam3_image_model(device=device, checkpoint_path=checkpoint)
    return Sam3Processor(model.to(device), resolution=resolution, device=device)


def segment(pan, sensor, checkpoint=None, tile=512, overlap=64, resolution=1009):
    """Vehicle and building supports of a (H, W) PAN image, as sorted flat pixel indices."""
    from PIL import Image

    gsd = SENSORS[sensor]["gsd"]
    height, width = pan.shape
    image = pan.astype(np.float32) - np.float32(pan.min())
    image = (image / max(image.max(), 1e-12) * 255).astype(np.uint8)

    step = tile - overlap
    single = max(height, width) <= tile
    if not single:
        extra = [max(math.ceil((size - tile) / step), 0) * step + tile - size for size in pan.shape]
        image = np.pad(image, [(0, size) for size in extra], "reflect")
    tops = [0] if single else range(0, image.shape[0] - tile + 1, step)
    lefts = [0] if single else range(0, image.shape[1] - tile + 1, step)

    supports, count = [], 0
    labels = {prompt: np.zeros(image.shape, np.int32) for prompt in PROMPTS}
    with nullcontext() if torch.cuda.is_available() else WithoutCuda():
        processor = load(checkpoint, resolution)
        for number, (top, left) in enumerate((t, l) for t in tops for l in lefts):
            print(f"SAM3 tile {number + 1}/{len(tops) * len(lefts)}", flush=True)
            crop = image[top:top + tile, left:left + tile]
            state = processor.set_image(Image.fromarray(crop).convert("RGB"))
            # Each tile writes its central part, up to the middle of the overlaps.
            y0 = overlap // 2 if top else 0
            x0 = overlap // 2 if left else 0
            y1 = crop.shape[0] - (0 if top == tops[-1] else overlap - overlap // 2)
            x1 = crop.shape[1] - (0 if left == lefts[-1] else overlap - overlap // 2)
            for prompt, limit in PROMPTS.items():
                processor.reset_all_prompts(state)
                found = processor.set_text_prompt(prompt=prompt, state=state)
                masks = found["masks"].flatten(0, -3).cpu().numpy() > 0
                smallest = max(limit["pixels"], int(limit["fraction"] * round(limit["area"] / gsd**2)))
                for index in np.argsort(-found["scores"].float().cpu().numpy(), kind="stable"):
                    mask = masks[index][y0:y1, x0:x1]
                    if mask.sum() < smallest:
                        continue
                    if single:
                        supports.append(np.flatnonzero(mask))
                        continue
                    view = labels[prompt][top + y0:top + y1, left + x0:left + x1]
                    count += 1
                    view[mask & (view == 0)] = count
    if not single:
        for image in labels.values():
            supports += fromlabels(image[:height, :width])
    return supports


def fromlabels(labels):
    """Supports of a (H, W) label image: 0 is background, any other value is one object."""
    flat = labels.ravel()
    pixels = np.flatnonzero(flat)
    pixels = pixels[np.argsort(flat[pixels], kind="stable")]
    return np.split(pixels, np.flatnonzero(np.diff(flat[pixels])) + 1) if pixels.size else []
