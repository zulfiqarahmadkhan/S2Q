# S2Q: from cell segmentation to quantification in one desktop app

[![Version](https://img.shields.io/badge/version-2.2-5b46d9.svg)](https://github.com/zulfiqarahmadkhan/S2Q/tree/v2.2)
[![License](https://img.shields.io/badge/license-BSD%203--Clause-blue.svg)](LICENSE)
[![Platforms](https://img.shields.io/badge/platforms-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey.svg)](#installation)
[![Python](https://img.shields.io/badge/python-3.11-3776ab.svg)](#requirements)
[![Example data](https://img.shields.io/badge/example%20data-Hugging%20Face-ffcc4d.svg)](https://huggingface.co/datasets/aftabnadim/S2Q-segmentation-data)
[![Video tutorials](https://img.shields.io/badge/video%20tutorials-Hugging%20Face-ffcc4d.svg)](https://huggingface.co/datasets/aftabnadim/S2Q_video_tutorials)

![The S2Q workflow: a microscopy image is segmented, the masks are corrected, every cell is measured and the values are plotted; corrected masks can train a custom model](assets/figures/workflow.png)

S2Q (Segmentation to Quantification) finds the cells in microscopy images, lets you correct the masks, measures every
cell and plots the results. It segments with Cellpose-SAM or StarDist, and it can train and test a model on your own
images. Everything runs on your computer, in one window, with no programming.

- [Quick start](#quick-start)
- [Installation](#installation)
- [What S2Q does](#what-s2q-does)
- [Example results](#example-results)
- [Output files](#output-files)
- [Requirements](#requirements)
- [Documentation, data and tutorials](#documentation-data-and-tutorials)
- [Repository layout](#repository-layout)
- [License and citation](#license-and-citation)

## Quick start

1. **Install S2Q** with the installer for your system ([below](#installation)) and open it.
2. On the **Segmentation** page, choose a folder of images and an output folder.
3. Pick **Cellpose** or **StarDist**, and press **Preview one image** to check the settings.
4. Press **Start processing**. S2Q writes a mask, an Excel sheet of per-cell measurements and an overlay for each image.
5. Press **Correct masks** to fix any errors. The measurements update when you save.
6. Open the Excel sheet in **S2QPlotting** to make a figure and run the statistics.

<p align="center"><img src="assets/figures/home.png" width="720" alt="The S2Q home page, with a card for each step and the status of the GPU, Cellpose and StarDist"></p>

## Installation

| Computer | Download | What to do |
|---|---|---|
| **Windows** | [`S2Q_Setup.exe`](https://github.com/zulfiqarahmadkhan/S2Q/raw/main/S2Q_Setup.exe) | Double-click it. Next time, start S2Q from the **S2Q** shortcut on the desktop. |
| **macOS** | [`S2Q_mac.zip`](https://github.com/zulfiqarahmadkhan/S2Q/raw/main/S2Q_mac.zip) | Double-click to unzip, drag **S2Q.app** into Applications, then open it. |
| **Linux** | [`S2Q_Linux.sh`](https://github.com/zulfiqarahmadkhan/S2Q/raw/main/S2Q_Linux.sh) | In a terminal, run `bash S2Q_Linux.sh`. Next time, start S2Q from the applications menu. |

You don't need to install anything first, and you don't need administrator rights. The first run downloads several GB
(Python, PyTorch and the pretrained models) and takes 10–30 minutes. Later starts take seconds.

The installers are not code-signed, so your system may block them the first time:

- **Windows:** click **More info → Run anyway**.
- **macOS 15 and newer:** open **System Settings → Privacy & Security** and click **Open Anyway**.
- **macOS 14 and older:** right-click **S2Q.app**, then choose **Open → Open**.

To run S2Q from source instead:

```bash
git clone https://github.com/zulfiqarahmadkhan/S2Q.git
cd S2Q
conda create -n S2Q -c conda-forge --override-channels python=3.11 -y
conda activate S2Q
python install_torch.py                     # first: picks the PyTorch build for your GPU
pip install -r requirements.txt
pip install -r requirements-optional.txt    # StarDist, TensorFlow, microscopy formats
python main.py
```

[docs/installation.md](docs/installation.md) covers each system in detail, the GPU and CUDA options, and how to build
the installers.

## What S2Q does

### Segment and measure

- **Models:** Cellpose-SAM, four pretrained StarDist models, or a model you trained in S2Q.
- **Input:** a folder of images, or an experiment spreadsheet filtered by well, stage, channel and type.
- **Two channels:** segment on one channel and measure intensity in another. S2Q pairs the images by file name.
- **Clean-up:** remove small cells or cells that touch the border, and skip images that are already done.
- **Record:** the settings of every run are saved with the results.

### Correct the masks

Edit cells with a pencil, eraser, outline, magic wand, fill, delete, grow and shrink, with undo for every step. To add
missed cells, draw a box around them and Cellpose-SAM outlines them.

![In the S2Q editor, six nuclei are deleted from the mask, then boxes are drawn around them and Cellpose-SAM adds them back](assets/figures/ai_correction.gif)

The editor also opens ND2, LIF, CZI, LSM, OME-TIFF and OME-Zarr files, including time series, Z-stacks and several
channels. Other channels, time points and masks can be added as layers, and one mask can be measured on all of them.

### Plot intensity along a line

Draw a line across the cells to see the intensity of every channel along it. Channel names, colours and axis labels
can be changed, and the profile is saved as a figure or a CSV file.

![A line drawn across a three-channel confocal image, and the intensity of the nucleus, cytoplasm and cell membrane channels along it](assets/figures/line_profile.gif)

### Train and test your own model

- **Train:** fine-tune Cellpose-SAM, or train StarDist from scratch or from a pretrained model, on masks you corrected.
- **Split:** S2Q sets test images aside (20 % by default) and never trains on them.
- **Test:** one click reports precision, recall, F1, average precision, Dice, ROC and count error, with 95 % confidence
  intervals, as tables and figures.
- **Use:** the trained model appears on the Segmentation page straight away.

### Make figures and run statistics

S2QPlotting draws 126 chart types from any CSV or Excel table, including S2Q's own measurements. Each chart comes with
example data that shows the table layout it needs.

<p align="center"><img src="assets/figures/plot_gallery.png" width="760" alt="The S2QPlotting gallery, first of seven pages of chart types"></p>

Colours, labels, axes and text are changed in the app, and the plot redraws as you go. Each chart offers the tests that
suit its data. **Auto** checks normality and equal variances, picks a test and says why. Figures are saved as PNG, TIFF,
SVG, PDF or JPG.

This plot was made in S2QPlotting from S2Q measurements: the Hoechst intensity of 117 DLD1 nuclei against their area, with
the fitted line and its 95 % confidence band.

<p align="center"><img src="assets/figures/regression_plot.png" width="560" alt="Hoechst 33342 intensity against nuclear area for 117 nuclei, with a regression line, Pearson r = 0.66"></p>

## Example results

**A custom model for phase-contrast images.** A StarDist model was trained in S2Q on RAW 264.7 macrophages and run on 30
test images it had not seen. The pretrained StarDist model, made for fluorescent nuclei, is shown for comparison.

![Reference masks, the model trained in S2Q and the pretrained StarDist model on two test images of macrophages](assets/figures/custom_vs_pretrained.jpg)

| Model | F1 (IoU 0.5) | AP (IoU 0.5) | mAP (IoU 0.5–0.95) | Pixel Dice |
|---|---|---|---|---|
| Trained in S2Q | **0.938** | **0.883** | **0.533** | **0.899** |
| Pretrained StarDist (`2D_versatile_fluo`) | 0.389 | 0.242 | 0.052 | 0.381 |

The reference masks were made with Cellpose-SAM in S2Q, not drawn by hand, so the scores show agreement with
Cellpose-SAM.

**The model test report.** These panels come from the **Test model** results for the same model: an example image (B),
scores at each IoU threshold (C), the pixel ROC curve (D), cell counts per image (E) and the overlap of matched cells (F).

![Test results of the custom StarDist model: example overlay, accuracy against IoU, ROC curve, cell counts and IoU histogram](assets/figures/model_test.png)

**Speed.** Median time to segment one image over ten runs, on an Intel Xeon w5-2445 (20 threads) and an NVIDIA RTX A4000:

| Engine | Image size | CPU | GPU | Speed-up |
|---|---|---|---|---|
| Cellpose-SAM | 512 × 512 | 6.04 s | 0.446 s | 13.5× |
| Cellpose-SAM | 2048 × 2048 | 70.4 s | 4.62 s | 15.2× |
| StarDist | 512 × 512 | 0.161 s | 0.107 s | 1.5× |
| StarDist | 2048 × 2048 | 1.28 s | 0.629 s | 2.0× |

StarDist was timed with TensorFlow 2.10, the last version with GPU support on Windows. A standard Windows install uses a
newer version, so StarDist runs on the CPU there.

## Output files

Your input folder is never changed. For an image called `cells.tif`, the output folder holds:

| File | Content |
|---|---|
| `cells_cp_masks.tif` | the mask: 0 is background, and each cell has its own number |
| `cells_cp_masks.xlsx` | one row per cell: area, integrated density, mean, median, perimeter, shape, Feret's diameter and more, named as in ImageJ |
| `cells_cp_masks_ROI.png` | the image with every cell outlined |
| `SummarySheet/Summary.xlsx` | one row per image |
| `run_settings_<date>.json` | the model, thresholds, channels and device used |

Sizes are in pixels. If you set the pixel size in the correction editor, columns in µm are added.

## Requirements

- Windows, macOS or Linux (64-bit). The installers set up Python 3.11 and all packages.
- Several GB of free disk space and an internet connection for the first run.
- An NVIDIA GPU is optional but makes Cellpose-SAM much faster. Apple-silicon GPUs are supported by the Mac installer.

The main packages are Cellpose 4, PyTorch, PyQt6, scikit-image and, optionally, StarDist with TensorFlow. The full lists
are in [requirements.txt](requirements.txt) and [requirements-optional.txt](requirements-optional.txt).

## Documentation, data and tutorials

- [User guide](docs/user_guide.md): every page, tool, shortcut and statistical test, with troubleshooting
- [Installation guide](docs/installation.md): systems, GPU options and manual install
- [Example data](https://huggingface.co/datasets/aftabnadim/S2Q-segmentation-data) on Hugging Face
- [Video tutorials](https://huggingface.co/datasets/aftabnadim/S2Q_video_tutorials) on Hugging Face
- [Report a problem or ask a question](https://github.com/zulfiqarahmadkhan/S2Q/issues)

## Repository layout

```
S2Q_Setup.exe, S2Q_mac.zip, S2Q_Linux.sh   installers
main.py                    starts S2Q
install_torch.py           installs the PyTorch build that fits the GPU
verify_installation.py     checks the packages and the GPU
install_and_run*.bat/.sh   setup scripts used by the installers
build_installer.py         builds the three installers
docs/                      user guide and installation guide
assets/figures/            images on this page
tests/                     checks of the plot gallery
s2q/
├── core/                  processing, without any interface code
│   ├── segmenter.py, stardist_segmenter.py     segmentation
│   ├── roi_converter.py, intensity.py          per-cell measurements
│   ├── trainer.py, stardist_trainer.py         model training
│   ├── evaluation.py                           model testing
│   ├── mask_edit.py, ai_assist.py              mask correction
│   ├── microscopy.py                           ND2, LIF, CZI, LSM, OME-TIFF and OME-Zarr files
│   └── gallery/                                the 126 chart types and their statistics
└── ui/                    the app: main window, one file per page, correction editor
```

## License and citation

S2Q source code is released under the [BSD 3-Clause License](LICENSE).

The S2Q example data and video tutorials are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):
- Example data: https://huggingface.co/datasets/aftabnadim/S2Q-segmentation-data
- Video tutorials: https://huggingface.co/datasets/aftabnadim/S2Q_video_tutorials

S2Q installs third-party components that keep their own licences, including Cellpose and StarDist (BSD 3-Clause) and PyQt6 (GPL v3). The pretrained Cellpose models were trained on data licensed CC BY-NC; check their terms before any commercial use.

If you use S2Q, its data or its tutorials, please cite the S2Q preprint:

> Khan, Z. A., Yabrag, A., Khan, Z., & Nadeem, A. (2026). S2Q: An integrated platform for single-cell segmentation and quantitative image analysis. *bioRxiv*. https://doi.org/10.64898/2026.12.25.776781

```bibtex
@article{khan2026s2q,
  title   = {S2Q: An integrated platform for single-cell segmentation and quantitative image analysis},
  author  = {Khan, Zulfiqar Ahmad and Yabrag, A. and Khan, Z. and Nadeem, Aftab},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.12.25.776781},
  url     = {https://www.biorxiv.org/content/10.64898/2026.12.25.776781v1}
}
```
