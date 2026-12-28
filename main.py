"""Coregister a multispectral image to its panchromatic with CORAL."""

import argparse
from pathlib import Path

from coral import SENSORS, coregister, images, segmentation

FORMATS = (".tif", ".tiff", ".mat")


def image(path):
    if Path(path).suffix.lower() not in FORMATS:
        raise argparse.ArgumentTypeError(f"{path}: expected {', '.join(FORMATS)}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pan", type=image, required=True, help="PAN image, or .mat with I_PAN")
    parser.add_argument("--ms", type=image, help="MS image, or .mat with I_MS or I_MS_LR (default: the PAN file)")
    parser.add_argument("--sensor", choices=SENSORS, required=True)
    parser.add_argument("--output", type=image, required=True, help="aligned MS, on the PAN grid")
    parser.add_argument("--labels", type=image, help="label image (or .mat with labels) to use instead of SAM3")
    parser.add_argument("--checkpoint", help="local SAM3 weights (default: download from Hugging Face)")
    parser.add_argument("--noharmonization", action="store_true", help="geometric correction only")
    options = parser.parse_args()

    pan, ms, profile = images.load(options.pan, options.ms or options.pan)
    bands = sum(map(len, SENSORS[options.sensor]["groups"]))
    if ms.ndim != 3 or ms.shape[2] != bands:
        parser.error(f"{options.sensor} needs {bands} MS bands, found shape {ms.shape}")
    if options.labels:
        labels = images.read(options.labels, "labels")[0].squeeze()
        if labels.shape != pan.shape:
            parser.error(f"labels {labels.shape} must have the PAN size {pan.shape}")
        supports = segmentation.fromlabels(labels)
    else:
        supports = segmentation.segment(pan, options.sensor, options.checkpoint)
    print(f"{len(supports)} objects")
    aligned = coregister(ms, pan, options.sensor, supports, not options.noharmonization)
    images.save(options.output, aligned, pan, profile)


if __name__ == "__main__":
    main()
