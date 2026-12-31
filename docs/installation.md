# Installing S2Q

The short version is in the [README](../README.md#installation). This page has the details for each system, the manual
install, the GPU options and how the installers are built.

## Windows — `S2Q_Setup.exe`

Double-click **`S2Q_Setup.exe`**. It copies S2Q to `%USERPROFILE%\S2Q`, puts an **S2Q** shortcut on
the desktop, then sets everything up and starts the app:

1. conda (Miniforge, if none is installed)
2. the `S2Q` environment with Python 3.11
3. the PyTorch build that matches the NVIDIA driver (CPU build if there is no NVIDIA GPU)
4. all packages, then the optional ones (StarDist / TensorFlow, microscopy formats) — S2Q still starts if an optional one fails
5. the pretrained models (Cellpose-SAM and the StarDist models)

Use the desktop shortcut to start S2Q afterwards. Windows may show "Windows protected your PC"
the first time, because the installer is not code-signed: click **More info → Run anyway**.

## macOS — `S2Q_mac.zip`

Unzip it, drag **S2Q.app** to Applications and open it. A Terminal window opens and does the same
steps as on Windows (PyTorch with Apple-GPU support on Apple-silicon Macs). The app is not signed by
Apple, so macOS blocks it the first time:

- macOS 15 (Sequoia) and newer: open **System Settings → Privacy & Security** and click **Open Anyway**.
- macOS 14 and older: right-click **S2Q.app → Open → Open**.

The zip contains "READ ME FIRST (Mac).txt" with these steps. S2Q is installed to `~/S2Q`.

## Linux — `S2Q_Linux.sh`

```bash
bash S2Q_Linux.sh
```

It copies S2Q to `~/S2Q`, adds **S2Q** to the applications menu and the desktop, then does the same
steps in a terminal (the CUDA build of PyTorch when an NVIDIA GPU is present). Start S2Q from the
menu afterwards. 64-bit x86-64 or ARM. If the window does not open, install the Qt system libraries,
e.g. on Ubuntu / Debian: `sudo apt install libxcb-cursor0 libxkbcommon-x11-0 libegl1 libgl1`.

## From GitHub (Windows, macOS, Linux)

`install_and_run.bat` (Windows) or `install_and_run.sh` (macOS / Linux) clone or update S2Q from
GitHub into `~/S2Q` and then run the same setup (`install_and_run_local.bat` / `.sh`). Needs Git.

```bash
curl -O https://raw.githubusercontent.com/zulfiqarahmadkhan/S2Q/main/install_and_run.sh
bash install_and_run.sh
```

## Manual Install

If you prefer to set things up yourself:

```bash
git clone https://github.com/zulfiqarahmadkhan/S2Q.git
cd S2Q
conda create -n S2Q -c conda-forge --override-channels python=3.11 -y
conda activate S2Q
python install_torch.py
pip install -r requirements.txt
pip install -r requirements-optional.txt   # StarDist, TensorFlow, microscopy formats
python -m s2q.download_models               # pretrained models (optional, else on first use)
```

Install PyTorch **before** `requirements.txt`. Otherwise pip installs the CPU-only PyTorch from PyPI, and a later CUDA install does nothing because pip thinks PyTorch is already installed.

Then run:

```bash
python main.py
```

## GPU / PyTorch

`install_torch.py` reads the CUDA version your NVIDIA driver supports (the `CUDA Version` shown by `nvidia-smi`). It then installs the newest PyTorch build that driver can run:

| Driver supports CUDA | PyTorch build installed |
|---|---|
| 13.0 or newer | `cu130` |
| 12.8 – 12.9 | `cu128` |
| 12.6 – 12.7 | `cu126` |
| 11.8 – 12.5 | `cu118` (older PyTorch versions only) |
| older, no NVIDIA GPU, or macOS | CPU |

You don't need to install the CUDA Toolkit separately; the PyTorch wheels include the CUDA libraries they need. To get a newer CUDA build, update the NVIDIA driver and run the script again.

```bash
python install_torch.py --check   # show the installed and recommended build
python install_torch.py           # install / switch to the recommended build
python install_torch.py --cpu     # force the CPU-only build
```

If you answer "n" to the CUDA question in the launcher, it creates a `.s2q_torch_cpu` file in the install folder and keeps using the CPU build. Delete that file to switch to the GPU build.

StarDist uses TensorFlow, which has no native GPU support on Windows, so StarDist runs on the CPU there. Cellpose uses the GPU.

**GPU / CPU switch.** When a GPU is found, the sidebar shows **GPU | CPU** buttons. GPU is the default; choose CPU when the GPU is busy with another program. The choice is remembered and applies to segmentation, Cellpose training and the AI add-cell tool from the next run on. Each run's `run_settings_<date>.json` records which one was used.

## Building the installers

After changing the code, rebuild the installers on Windows:

```
python build_installer.py
```

This writes `S2Q_Setup.exe` (compiled with the C# compiler that ships with Windows) and
`S2Q_mac.zip` (no Mac needed to build it) and `S2Q_Linux.sh` (installs to `~/S2Q`; can be built on any system). The setup scripts accept `S2Q_ENV_NAME`,
`S2Q_CONDA_HOME` and `S2Q_NO_LAUNCH=1` for testing an install in a separate folder.
