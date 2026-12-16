"""Reading microscopy files: ND2, LIF, CZI, LSM, OME-TIFF and OME-Zarr.

These files can hold several series (positions), time points, channels and
Z-planes. :func:`info` describes a file; :func:`read_plane` returns one 2-D plane
(or an RGB composite of the first channels) with its original pixel values.

Reading uses *bioio* and its format plugins (bioio-nd2, bioio-lif, bioio-czi,
bioio-ome-tiff, bioio-ome-zarr, bioio-tifffile). Without them, LSM and OME-TIFF
are still read with *tifffile*; the other formats then ask for the plugins.

Plain TIFF files with several frames (time series, Z-stacks, ImageJ hyperstacks) are
treated the same way, read with *tifffile*: frames without a named axis count as time points.

Masks of multi-plane files are stored per series / time point / Z-plane:
``<name>[_s<series>][_t<time>][_z<z>]_cp_masks.tif`` (only the parts that vary).
"""
from __future__ import annotations

import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MICROSCOPY_SUFFIXES = (".nd2", ".lif", ".czi", ".lsm", ".ome.tif", ".ome.tiff", ".ome.zarr", ".zarr")
FILE_FILTER = "Microscopy (*.nd2 *.lif *.czi *.lsm *.ome.tif *.ome.tiff)"
_PLANE_RE = re.compile(r"(?:_s(\d+))?(?:_t(\d+))?(?:_z(\d+))?$")

_lock = threading.RLock()
_cache: dict[str, object] = {}          # path -> opened BioImage (the last few)


def is_microscopy(path) -> bool:
    name = str(path).lower().rstrip("/\\")
    if name.endswith(MICROSCOPY_SUFFIXES):
        return True
    return name.endswith((".tif", ".tiff")) and is_multiframe_tiff(path)


def _is_plain_tiff(path) -> bool:
    name = str(path).lower()
    return name.endswith((".tif", ".tiff")) and not name.endswith((".ome.tif", ".ome.tiff"))


_frames_cache: dict = {}


def is_multiframe_tiff(path) -> bool:
    """A plain TIFF holding several time points, Z-planes or channels (not RGB colour samples)."""
    try:
        st = os.stat(path)
    except OSError:
        return False
    key = (os.path.normcase(str(path)), st.st_mtime_ns, st.st_size)
    if key not in _frames_cache:
        try:
            import tifffile
            with tifffile.TiffFile(str(path)) as tf:
                s = tf.series[0]
                axes = _tiff_axes(s.axes, s.shape, tf)
                shape = dict(zip(axes, s.shape))
            _frames_cache[key] = shape.get("T", 1) > 1 or shape.get("Z", 1) > 1 or shape.get("C", 1) > 1
        except Exception:
            _frames_cache[key] = False
        if len(_frames_cache) > 2000:
            _frames_cache.clear()
    return _frames_cache[key]


_CHANNEL_TAG = re.compile(
    r"(?:^|[^a-z0-9])(?:ch|c|channel|w)[ _-]?\d{1,2}(?:[^a-z0-9]|$)|^c\d{1,2}-|"
    r"(?:^|[^a-z0-9])(?:dapi|hoechst|gfp|egfp|fitc|yfp|cfp|rfp|mcherry|tritc|cy3|cy5|dsred|"
    r"tdtomato|alexa|af\d{3}|bf|brightfield|dic|phase|red|green|blue|far ?red)(?:[^a-z0-9]|$)")


def _imagej_slice_labels(tf) -> list[str]:
    """Slice labels of a plain ImageJ stack (not a hyperstack), e.g. from Images to Stack."""
    ij = getattr(tf, "imagej_metadata", None) or {}
    if not ij or ij.get("channels", 1) > 1 or ij.get("frames", 1) > 1:
        return []
    labels = ij.get("Labels") or []
    return [str(l) for l in labels] if isinstance(labels, (list, tuple)) else []


def _strip_ext(label: str) -> str:
    return re.sub(r"\.(ome\.)?tiff?$", "", label.strip(), flags=re.I)


def _slice_axis_from_labels(labels: list[str], n: int) -> str | None:
    """'C' when the slices are channels of one image (their labels differ only by a channel
    tag such as _ch00 / C1- / DAPI), 'T' when they are separate images (other file names),
    None when unknown (no or repeated labels: keep them as Z-planes)."""
    labels = [_strip_ext(l) for l in labels[:n]]
    if len(labels) != n or n < 2 or len(set(labels)) != n or any(not l for l in labels):
        return None
    low = [l.lower() for l in labels]
    # Bio-Formats style labels: "c:1/3 - name", "z:2/10 - name", "t:5/20 - name"
    for tag, axis in (("z", None), ("c", "C"), ("t", "T")):
        if all(re.search(rf"(?:^|[\s,;]){tag}[:=]\s*\d", l) for l in low):
            return axis
    tagged = [l for l in labels if _CHANNEL_TAG.search(l.lower())]
    if len(tagged) == n:
        rest = {_CHANNEL_TAG.sub("|", l.lower()) for l in labels}
        if len(rest) == 1:
            return "C"
    return "T"


def _label_channel_names(labels: list[str]) -> list[str]:
    """Short channel names from slice labels: the part that differs (e.g. ch00, ch02)."""
    labels = [_strip_ext(l) for l in labels]
    pre = os.path.commonprefix(labels)
    suf = os.path.commonprefix([l[::-1] for l in labels])[::-1]
    out = []
    for l in labels:
        mid = l[len(pre):len(l) - len(suf) if suf else None]
        m = _CHANNEL_TAG.search(l.lower())
        name = (l[m.start():m.end()].strip(" _-.") if m else mid.strip(" _-.")) or l
        out.append(name)
    return out if len(set(out)) == len(out) else labels


def _tiff_axes(axes: str, shape, tf=None) -> list[str]:
    """Axis letters of a TIFF series, with unnamed axes (I / Q) given a meaning: a small one
    (2–4) right before Y X is the channels, others are time points (or Z if T is already used).
    The Z axis of a plain ImageJ stack whose slices are labelled becomes channels or time
    points when the labels say so (Fiji "Images to Stack")."""
    ax = list(str(axes).upper())
    if tf is not None and ax.count("Z") == 1 and "C" not in ax and "T" not in ax:
        labels = _imagej_slice_labels(tf)
        if labels:
            new = _slice_axis_from_labels(labels, shape[ax.index("Z")])
            if new:
                ax[ax.index("Z")] = new
    for i, a in enumerate(ax):
        if a not in ("I", "Q"):
            continue
        if (i == len(ax) - 3 and 2 <= shape[i] <= 4 and "C" not in ax and "S" not in ax):
            ax[i] = "C"
        elif "T" not in ax:
            ax[i] = "T"
        elif "Z" not in ax:
            ax[i] = "Z"
    return ax


def mask_for_plane(folder, image_path, inf: "ImageInfo", plane: "Plane", mask_suffix: str = "_cp_masks") -> Path:
    """The mask file of one plane. For the first plane an older single mask (``<name>_cp_masks.tif``)
    is used when the per-plane one does not exist yet."""
    p = Path(folder) / mask_name(image_path, inf, plane, mask_suffix)
    if not p.exists() and plane.scene == 0 and plane.t == 0 and plane.z < 0:
        old = Path(folder) / f"{base_name(image_path)}{mask_suffix}.tif"
        if old.exists():
            return old
    return p


def base_name(path) -> str:
    """File name without the (possibly double) extension: x.ome.tiff -> x."""
    name = Path(str(path).rstrip("/\\")).name
    low = name.lower()
    for suf in sorted(MICROSCOPY_SUFFIXES, key=len, reverse=True):
        if low.endswith(suf):
            return name[: -len(suf)]
    return Path(name).stem


@dataclass
class Plane:
    """Which plane to show. ``z=-1`` = maximum projection; ``c=-1`` = all channels (composite)."""
    scene: int = 0
    t: int = 0
    z: int = -1
    c: int = -1


@dataclass
class ImageInfo:
    scenes: list[str] = field(default_factory=lambda: ["0"])
    T: int = 1
    C: int = 1
    Z: int = 1
    Y: int = 0
    X: int = 0
    channel_names: list[str] = field(default_factory=list)
    rgb: bool = False
    pixel_size_um: float | None = None       # physical X pixel size, when the file records it

    @property
    def multi(self) -> bool:
        return len(self.scenes) > 1 or self.T > 1 or self.C > 1 or self.Z > 1


def _bioimage(path: str):
    with _lock:
        img = _cache.get(path)
        if img is None:
            try:
                from bioio import BioImage
            except ImportError as e:
                raise ImportError("Reading this format needs the bioio readers: "
                                  "pip install bioio bioio-nd2 bioio-lif bioio-czi bioio-ome-tiff "
                                  "bioio-ome-zarr bioio-tifffile") from e
            img = BioImage(path)
            if len(_cache) >= 4:
                _cache.pop(next(iter(_cache)))
            _cache[path] = img
        return img


def info(path, scene: int = 0) -> ImageInfo:
    path = str(path)
    if _is_plain_tiff(path):
        return _tiff_info(path)
    try:
        img = _bioimage(path)
    except ImportError:
        return _tiff_info(path)
    with _lock:
        img.set_scene(scene)
        d = img.dims
        # files without channel names get placeholders like "Channel:0:1"; show those as "Channel 2"
        names = [f"Channel {int(m.group(1)) + 1}" if (m := re.fullmatch(r"Channel:\d+:(\d+)", str(n))) else str(n)
                 for n in (img.channel_names or [])]
        try:
            px = img.physical_pixel_sizes.X
            px = float(px) if px and px > 0 else None
        except Exception:
            px = None
        return ImageInfo(scenes=[str(s) for s in img.scenes], T=d.T, C=d.C, Z=d.Z, Y=d.Y, X=d.X,
                         channel_names=names, rgb="S" in d.order and getattr(d, "S", 1) > 1, pixel_size_um=px)


def read_channels(path, plane: Plane | None = None) -> list[tuple[str, np.ndarray]]:
    """Every channel of one plane as (name, 2-D array with original values) — for line profiles."""
    from copy import copy
    plane = plane or Plane()
    inf = info(path, plane.scene)
    names = inf.channel_names or [f"Channel {i + 1}" for i in range(inf.C)]
    out = []
    for c in range(inf.C):
        p = copy(plane)
        p.c = c
        arr = read_plane(path, p)
        if arr.ndim == 3 and inf.C > 1:        # each channel saved as a colour picture: its brightness
            out.append((names[c] if c < len(names) else f"Channel {c + 1}", arr.max(axis=-1)))
            continue
        if arr.ndim == 3:                      # RGB samples inside one channel
            out += [(f"{names[c]} {rgb}" if inf.C > 1 else rgb, arr[..., i]) for i, rgb in enumerate("RGB"[:arr.shape[-1]])]
        else:
            out.append((names[c] if c < len(names) else f"Channel {c + 1}", arr))
    return out


def read_plane(path, plane: Plane | None = None) -> np.ndarray:
    """One plane with its original values: (Y, X) or (Y, X, 3) for RGB / channel composites."""
    plane = plane or Plane()
    path = str(path)
    if _is_plain_tiff(path):
        return _tiff_plane(path, plane)
    try:
        img = _bioimage(path)
    except ImportError:
        return _tiff_plane(path, plane)
    with _lock:
        img.set_scene(min(plane.scene, len(img.scenes) - 1))
        d = img.dims
        t = min(max(plane.t, 0), d.T - 1)
        rgb = "S" in d.order and getattr(d, "S", 1) > 1
        yx = "YXS" if rgb else "YX"

        def one(c):
            if plane.z < 0 and d.Z > 1:
                return img.get_image_data("Z" + yx, T=t, C=c).max(axis=0)
            return img.get_image_data(yx, T=t, C=c, Z=min(max(plane.z, 0), d.Z - 1))

        if rgb:
            return one(0 if plane.c < 0 else min(plane.c, d.C - 1))
        if plane.c >= 0 or d.C == 1:
            return one(min(max(plane.c, 0), d.C - 1))
        chans = [one(c) for c in range(min(3, d.C))]
        while len(chans) < 3:
            chans.append(np.zeros_like(chans[0]))
        return np.stack(chans, axis=-1)


# ── colour composite of any number of channels ──────────────────────────────

_NAMED_COLOURS = [   # (words in a channel name, colour) — first match wins
    (("dapi", "hoechst", "405", "blue", "bfp"), (0.0, 0.4, 1.0)),
    (("cfp", "cyan", "445", "458"), (0.0, 1.0, 1.0)),
    (("gfp", "fitc", "488", "green", "alexa 488", "af488", "egfp"), (0.0, 1.0, 0.0)),
    (("yfp", "yellow", "514", "venus"), (1.0, 1.0, 0.0)),
    (("cy5", "far", "633", "640", "647", "660", "magenta", "af647"), (1.0, 0.0, 1.0)),
    (("mcherry", "rfp", "tritc", "cy3", "dsred", "tdtomato", "543", "546", "555", "561", "568",
      "594", "texas", "red", "orange", "pi"), (1.0, 0.0, 0.0)),
    (("bf", "bright", "dic", "phase", "trans", "gray", "grey", "white", "tl"), (0.75, 0.75, 0.75)),
]


def _colour_from_name(name: str):
    low = str(name).lower()
    words = set(re.findall(r"[a-z0-9]+", low)) | set(re.findall(r"[a-z]+|\d+", low))
    text = " ".join(re.findall(r"[a-z0-9]+", low))
    for keys, col in _NAMED_COLOURS:
        for k in keys:
            if (" " in k and k in text) or k in words:
                return col
    return None


def channel_colours(n: int, names=None) -> list[tuple[float, float, float]]:
    """Display colour of each of *n* channels. Names such as DAPI, GFP, mCherry, Cy5, Red or
    Green give their usual colour; otherwise 2 → green / magenta, 3 → red / green / blue,
    more → red, green, blue, cyan, magenta, yellow, grey (then again)."""
    if n == 2:
        default = [(0.0, 1.0, 0.0), (1.0, 0.0, 1.0)]
    else:
        base = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.4, 1.0), (0.0, 1.0, 1.0),
                (1.0, 0.0, 1.0), (1.0, 1.0, 0.0), (0.75, 0.75, 0.75)]
        if n == 3:
            base[2] = (0.0, 0.0, 1.0)
        default = [base[i % len(base)] for i in range(n)]
    if not names:
        return default
    named = [_colour_from_name(names[i]) if i < len(names) else None for i in range(n)]
    found = [c for c in named if c is not None]
    if not found or len(set(found)) < len(found):      # no names, or two channels of one colour
        return default
    spare = [c for c in default + [(1.0, 0.0, 1.0), (1.0, 1.0, 0.0), (0.0, 1.0, 1.0), (0.75, 0.75, 0.75)]
             if c not in found]
    out = []
    for c in named:
        if c is None:
            c = spare.pop(0) if spare else (0.75, 0.75, 0.75)
        out.append(c)
    return out


def value_range(arr) -> float:
    """Top of the value range of the image's pixel type, used to show original values
    without any stretching: 8-bit → 255; 16-bit → the camera bit depth its values fit in
    (255 for 8-bit data, 4095 for 12-bit, 16383 for 14-bit, 65535); float → 1 (or its maximum when above 1)."""
    a = np.asarray(arr)
    if a.dtype == bool:
        return 1.0
    mx = float(np.nanmax(a)) if a.size else 0.0
    if np.issubdtype(a.dtype, np.floating):
        return 1.0 if mx <= 1.0 else mx
    if a.dtype.itemsize == 1:
        return 255.0 if not np.issubdtype(a.dtype, np.signedinteger) else 127.0
    bits = max(8, int(np.ceil(np.log2(mx + 1)))) if mx > 0 else 8
    for b in (8, 12, 14, 16):                # camera bit depths
        if bits <= b:
            return float(2 ** b - 1)
    return float(2 ** bits - 1)


def to_display(arr, top: float | None = None) -> np.ndarray:
    """Original values → [0, 1] by the pixel type's range (no contrast stretch)."""
    a = np.asarray(arr).astype(np.float32)
    top = top or value_range(arr)
    return np.clip(a / top, 0, 1) if top > 0 else np.zeros_like(a)


def composite(arrays: list, colours: list, chosen=None, stretch: bool = False) -> np.ndarray:
    """float32 (H, W, 3) in [0, 1]: each chosen channel added in its colour. Original values
    (one value range for all channels) unless *stretch*: then each channel is stretched
    between its 0.5 and 99.5 percentiles (auto contrast)."""
    h, w = arrays[0].shape[:2]
    out = np.zeros((h, w, 3), np.float32)
    top = max(value_range(a) for a in arrays) if not stretch else None
    for i, (a, col) in enumerate(zip(arrays, colours)):
        if chosen is not None and i not in chosen:
            continue
        if stretch:
            a = a.astype(np.float32)
            lo, hi = np.percentile(a, (0.5, 99.5))
            if hi <= lo:
                continue
            v = np.clip((a - lo) / (hi - lo), 0, 1)
        else:
            v = to_display(a, top)
        out += v[..., None] * np.asarray(col, np.float32)
    return np.clip(out, 0, 1)


def colour_of(rgb: np.ndarray) -> tuple[float, float, float]:
    """The main colour of a pseudo-coloured RGB picture (e.g. a blue DAPI channel)."""
    m = rgb.reshape(-1, rgb.shape[-1])[:, :3].astype(np.float64)
    bright = m.max(axis=1)
    sel = m[bright >= np.percentile(bright, 99)] if bright.max() > 0 else m
    c = sel.mean(axis=0)
    c = c / c.max() if c.max() > 0 else np.ones(3)
    if c.min() < 0.9:                       # a coloured channel: drop the faint bleed of other colours
        c = np.where(c < 0.4, 0.0, c)
    return tuple(float(v) for v in c)


# ── masks per plane ──────────────────────────────────────────────────────────

def plane_suffix(inf: ImageInfo, plane: Plane) -> str:
    s = ""
    if len(inf.scenes) > 1:
        s += f"_s{plane.scene}"
    if inf.T > 1:
        s += f"_t{plane.t}"
    if inf.Z > 1 and plane.z >= 0:
        s += f"_z{plane.z}"
    return s


def mask_name(image_path, inf: ImageInfo, plane: Plane, mask_suffix: str = "_cp_masks") -> str:
    return f"{base_name(image_path)}{plane_suffix(inf, plane)}{mask_suffix}.tif"


def plane_from_mask_name(image_path, mask_path, mask_suffix: str = "_cp_masks") -> Plane:
    """The plane a mask file belongs to, from its name (plane 0 / max projection if not encoded)."""
    stem = Path(mask_path).name
    if stem.endswith(mask_suffix + ".tif"):
        stem = stem[: -len(mask_suffix + ".tif")]
    rest = stem[len(base_name(image_path)):] if stem.startswith(base_name(image_path)) else ""
    m = _PLANE_RE.match(rest) if rest else None
    if not m or m.end() != len(rest):
        return Plane()
    s, t, z = m.groups()
    return Plane(scene=int(s or 0), t=int(t or 0), z=int(z) if z is not None else -1)


def strip_plane_suffix(stem: str) -> str:
    """'x_s0_t3' -> 'x' (to match a per-plane mask to its microscopy file)."""
    return _PLANE_RE.sub("", stem) or stem


# ── fallback without bioio: LSM / OME-TIFF with tifffile ─────────────────────

def _tiff_series(path):
    import tifffile
    low = path.lower()
    if not low.endswith((".lsm", ".tif", ".tiff")):
        raise ImportError(f"Reading {Path(path).suffix} files needs the bioio readers "
                          "(pip install bioio bioio-nd2 bioio-lif bioio-czi bioio-ome-zarr).")
    tf = tifffile.TiffFile(path)
    return tf, tf.series[0]


def _tiff_info(path) -> ImageInfo:
    tf, s = _tiff_series(path)
    try:
        ax = _tiff_axes(s.axes, s.shape, tf)
        dims = dict(zip(ax, s.shape))
        names = []
        if dims.get("C", 1) > 1 and "C" not in str(s.axes).upper():
            labels = _imagej_slice_labels(tf)
            if len(labels) >= dims["C"]:
                names = _label_channel_names(labels[:dims["C"]])
        return ImageInfo(T=dims.get("T", 1), C=dims.get("C", 1), Z=dims.get("Z", 1),
                         Y=dims.get("Y", 0), X=dims.get("X", 0), rgb="S" in ax, channel_names=names)
    finally:
        tf.close()


_tiff_cache: dict = {}


def _tiff_array(path):
    """The whole first series of a TIFF and its axes (the last file is kept, so stepping
    through its planes and channels does not read it again)."""
    try:
        st = os.stat(path)
        key = (os.path.normcase(str(path)), st.st_mtime_ns, st.st_size)
    except OSError:
        key = None
    with _lock:
        if key is not None and key in _tiff_cache:
            return _tiff_cache[key]
    tf, s = _tiff_series(path)
    try:
        arr = s.asarray()
        ax = _tiff_axes(s.axes, s.shape, tf)
    finally:
        tf.close()
    if key is not None:
        with _lock:
            _tiff_cache.clear()
            _tiff_cache[key] = (arr, ax)
    return arr, ax


def _tiff_plane(path, plane: Plane) -> np.ndarray:
    arr, ax = _tiff_array(path)
    idx = []
    for a, n in zip(ax, arr.shape):
        if a in ("Y", "X", "S"):
            idx.append(slice(None))
        elif a == "T":
            idx.append(min(plane.t, n - 1))
        elif a == "Z":
            idx.append(slice(None) if plane.z < 0 else min(plane.z, n - 1))
        elif a == "C":
            idx.append(slice(None) if plane.c < 0 and n > 1 else min(max(plane.c, 0), n - 1))
        else:
            idx.append(0)
    out = arr[tuple(idx)]
    kept = [a for a, i in zip(ax, idx) if isinstance(i, slice)]
    if "Z" in kept:
        out = out.max(axis=kept.index("Z"))
        kept.remove("Z")
    if "C" in kept and "S" in kept:          # channels saved as colour pictures: lay them together
        out = out.max(axis=kept.index("C"))
        kept.remove("C")
    if "C" in kept:
        out = np.moveaxis(out, kept.index("C"), -1)[..., :3]
        if out.shape[-1] < 3:
            out = np.concatenate([out, np.zeros(out.shape[:-1] + (3 - out.shape[-1],), out.dtype)], -1)
    return out
