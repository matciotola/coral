# CORAL: Object-Wise Coregistration of VHR Multi-Resolution Images

Official implementation of the paper by Matteo Ciotola, IEEE Transactions on Geoscience and Remote Sensing, 2026.

CORAL aligns a multispectral (MS) image to its panchromatic (PAN). After a global shift, it estimates one
displacement for each vehicle and building found in the PAN by SAM3, moves each object over an extended support that
covers both its PAN footprint and its MS trace, and finally harmonizes the MS radiometry.

![CORAL pipeline](docs/assets/flowchart.png)

## Installation

Python 3.12 and git are required. An NVIDIA GPU is recommended; without one everything runs on the CPU, slowly.

```bash
git clone https://github.com/matciotola/coral
cd coral
python3.12 -m venv env
source env/bin/activate
pip install -r requirements.txt
```

### SAM3 weights

CORAL installs [SAM3](https://github.com/facebookresearch/sam3) from Meta's repository, at the commit in
`requirements.txt`. Its weights are not included here:

1. request access on the [SAM3 Hugging Face page](https://huggingface.co/facebook/sam3);
2. run `hf auth login`.

They are downloaded at the first run. To use a local copy, pass `--checkpoint sam3.pt`. SAM3 is not needed if you
provide your own objects with `--labels`; in that case you can remove the last block of `requirements.txt`.

## Usage

```bash
python main.py --pan pan.tif --ms ms.tif --sensor WV3 --output aligned.tif
python main.py --pan scene.mat --sensor GE1 --output aligned.mat
```

| Option | Meaning |
|---|---|
| `--pan` | PAN image: `.tif`, `.tiff`, or `.mat` with `I_PAN` |
| `--ms` | MS image: `.tif`, `.tiff`, or `.mat` with `I_MS` (on the PAN grid, used if present) or `I_MS_LR`. Can be omitted if the PAN `.mat` also contains the MS |
| `--sensor` | `WV3`, `WV2` (8 bands) or `GE1` (4 bands), with bands in the order of the original product |
| `--output` | aligned MS on the PAN grid. A `.tif` keeps the georeferencing of the PAN; a `.mat` contains `I_MS`, `I_MS_LR` and `I_PAN` |
| `--noharmonization` | geometric correction only (*CORAL w/o harmonization* in the paper) |
| `--labels` | label image on the PAN grid (0 is background, each other value is one object) used instead of SAM3; in a `.mat` the variable is `labels` |
| `--checkpoint` | local SAM3 weights |

The MS can be at its own resolution, 4 times lower than the PAN, or already interpolated onto the PAN grid. PAN and MS
must cover the same area. A sensor can be added in `SENSORS`, in `coral/coregistration.py`.

From Python:

```python
from coral import coregister, segmentation

supports = segmentation.segment(pan, "WV3")       # or segmentation.fromlabels(labels)
aligned = coregister(ms, pan, "WV3", supports)    # ms: (H, W, C) on the PAN grid, pan: (H, W)
```

`python tests/check.py` runs a quick check that needs neither SAM3 nor data.

## Reproducibility

With the versions in `requirements.txt` and an NVIDIA RTX A6000, this code reproduces exactly the 64 registered images
behind the WorldView-3, WorldView-2 and GeoEye-1 results of the paper, SAM3 masks included.

## Citation

```bibtex
@article{Ciotola2026CORAL,
  author  = {Ciotola, Matteo},
  title   = {Object-Wise Coregistration of VHR Multi-Resolution Images},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year    = {2026}
}
```

## License

CORAL is released under [CC BY-NC-SA 4.0](LICENSE). SAM3 is a separate work, distributed by Meta under the
[SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE), which applies to its code and weights.
