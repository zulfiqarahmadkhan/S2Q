"""Edits applied to any drawn gallery plot, whatever its own drawing code does.

* :func:`plot_colours` / :func:`recolour` — the colours of the data (bars, wedges, points, lines…)
  and replacing any of them with the user's colour;
* :func:`scale_points` — the size of every data point / marker;
* :func:`tick_texts` / :func:`set_tick_texts` — the tick labels of the main axes.
"""
from __future__ import annotations

import numpy as np

_NO_MARKER = (None, "", " ", "None", "none", "_", "|", 0, 1, 2, 3)


def _hex(rgba) -> str:
    from matplotlib.colors import to_hex
    return to_hex(rgba[:3] if len(rgba) >= 3 else rgba, keep_alpha=False).lower()


def _excluded(fig) -> set:
    """Artists that are not data: axes frames, ticks, grid, spines, legend frames, backgrounds."""
    out = {fig.patch}
    for ax in fig.axes:
        out.add(ax.patch)
        out.update(ax.spines.values())
        for axis in (ax.xaxis, ax.yaxis):
            out.update(axis.findobj())
        if getattr(ax, "zaxis", None) is not None:
            out.update(ax.zaxis.findobj())
    legends = list(fig.legends) + [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
    for lg in legends:
        out.add(lg.legendPatch)
    return out


def _data_artists(fig):
    from matplotlib.collections import Collection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    skip = _excluded(fig)
    for a in fig.findobj(lambda a: isinstance(a, (Patch, Line2D, Collection))):
        if a in skip:
            continue
        if isinstance(a, Collection) and a.get_array() is not None:
            continue                  # coloured by the colour map (the "Colour map" option sets it)
        yield a


def _colour_slots(a):
    """[(getter, setter, single)] of the colour properties an artist has."""
    from matplotlib.collections import Collection
    from matplotlib.lines import Line2D
    if isinstance(a, Line2D):
        return [(a.get_color, a.set_color, True),
                (a.get_markerfacecolor, a.set_markerfacecolor, True),
                (a.get_markeredgecolor, a.set_markeredgecolor, True)]
    if isinstance(a, Collection):
        return [(a.get_facecolor, a.set_facecolor, False), (a.get_edgecolor, a.set_edgecolor, False)]
    return [(a.get_facecolor, a.set_facecolor, True), (a.get_edgecolor, a.set_edgecolor, True)]


def _rgba_list(value, single: bool):
    from matplotlib.colors import to_rgba, to_rgba_array
    if value is None:
        return []
    if isinstance(value, str) and value.lower() in ("none", "auto"):
        return []
    try:
        return [to_rgba(value)] if single else [tuple(c) for c in to_rgba_array(value)]
    except (ValueError, TypeError):
        return []


def plot_colours(fig, limit: int = 20) -> list[str]:
    """The distinct colours of the plot's data, in the order they first appear."""
    seen: dict[str, None] = {}
    for a in _data_artists(fig):
        for get, _, single in _colour_slots(a):
            for c in _rgba_list(get(), single):
                if c[3] > 0.02:
                    seen.setdefault(_hex(c), None)
        if len(seen) >= limit:
            break
    return list(seen)[:limit]


def recolour(fig, mapping: dict) -> int:
    """Replace colours (``{'#old': '#new'}``, hex) in the plot's data; the transparency stays."""
    from matplotlib.colors import to_rgb
    mapping = {str(k).lower(): to_rgb(v) for k, v in (mapping or {}).items() if v}
    if not mapping:
        return 0
    n = 0
    for a in _data_artists(fig):
        for get, put, single in _colour_slots(a):
            cols = _rgba_list(get(), single)
            if not cols:
                continue
            new, changed = [], False
            for c in cols:
                m = mapping.get(_hex(c))
                if m is not None and c[3] > 0.02:
                    new.append((*m, c[3]))
                    changed = True
                else:
                    new.append(c)
            if changed:
                put(new[0] if single else np.array(new))
                n += 1
    return n


def scale_points(fig, percent: float) -> int:
    """Make every data point / marker *percent* % of its size."""
    from matplotlib.collections import PathCollection
    from matplotlib.lines import Line2D
    f = float(percent) / 100.0
    if abs(f - 1.0) < 1e-6 or f <= 0:
        return 0
    n = 0
    skip = _excluded(fig)
    for a in fig.findobj(lambda a: isinstance(a, (PathCollection, Line2D))):
        if a in skip:
            continue
        if isinstance(a, PathCollection):
            s = a.get_sizes()
            if len(s):
                a.set_sizes(np.asarray(s, float) * f)
                n += 1
        elif a.get_marker() not in _NO_MARKER:
            a.set_markersize(a.get_markersize() * f)
            n += 1
    return n


def _labels_shown(ax, which: str) -> bool:
    axis = ax.xaxis if which == "x" else ax.yaxis
    try:
        kw = axis.get_tick_params(which="major")
        keys = ("labelbottom", "labeltop") if which == "x" else ("labelleft", "labelright")
        if not any(kw.get(k, k in ("labelbottom", "labelleft")) for k in keys):
            return False
    except Exception:
        pass
    return len(axis.get_majorticklocs()) > 0 and not isinstance(axis.get_major_formatter(),
                                                                 __import__("matplotlib.ticker", fromlist=["NullFormatter"]).NullFormatter)


def main_axes(fig, which: str | None = None):
    """The plot's main axes (the first one shown, not a colour bar); with *which* ('x' / 'y') the
    first one whose tick labels on that axis are shown (e.g. the lower panel of a shared X axis)."""
    cands = [ax for ax in fig.axes if ax.axison and ax.get_visible() and ax.get_label() != "<colorbar>"]
    if which:
        for ax in cands:
            if _labels_shown(ax, which):
                return ax
        return None
    for ax in cands:
        if len(ax.get_xticks()) or len(ax.get_yticks()):
            return ax
    return None


def _ticks(ax, which: str):
    axis = ax.xaxis if which == "x" else ax.yaxis
    lo, hi = sorted(ax.get_xlim() if which == "x" else ax.get_ylim())
    locs = [float(v) for v in axis.get_majorticklocs() if lo - 1e-9 <= v <= hi + 1e-9]
    try:
        texts = list(axis.get_major_formatter().format_ticks(locs))
    except Exception:
        texts = [t.get_text() for t in (ax.get_xticklabels() if which == "x" else ax.get_yticklabels())]
    texts = [str(t).replace("−", "-") for t in texts]
    return locs, texts


def tick_texts(fig, which: str) -> list[str]:
    ax = main_axes(fig, which)
    if ax is None:
        return []
    return _ticks(ax, which)[1]


def parse_ticks(text: str) -> list[str | None]:
    """'a; ; c' → ['a', None, 'c'] (an empty entry keeps that tick's own label)."""
    if not text or not text.strip():
        return []
    return [p.strip() or None for p in text.split(";")]


def set_tick_texts(fig, which: str, text: str) -> bool:
    """Replace the main axes' tick labels with the ';'-separated *text* (in order)."""
    new = parse_ticks(text)
    ax = main_axes(fig, which)
    if not new or ax is None:
        return False
    locs, texts = _ticks(ax, which)
    if not locs:
        return False
    labels = [new[i] if i < len(new) and new[i] is not None else texts[i] for i in range(len(locs))]
    if which == "x":
        ax.set_xticks(locs, labels=labels)
    else:
        ax.set_yticks(locs, labels=labels)
    return True


# ── axis range and tick spacing ─────────────────────────────────────────────

def parse_range(text) -> tuple:
    """'min; max; step' (each may be empty = automatic) → (min, max, step) as floats or None."""
    parts = [p.strip() for p in str(text or "").replace(",", ";").split(";")] + ["", "", ""]
    out = []
    for p in parts[:3]:
        try:
            v = float(p)
            out.append(v if np.isfinite(v) else None)
        except ValueError:
            out.append(None)
    if out[2] is not None and out[2] <= 0:
        out[2] = None
    return tuple(out)


def axis_limits(fig, which: str):
    """(low, high) of the main axes on *which*, or None."""
    ax = main_axes(fig, which)
    if ax is None:
        return None
    lo, hi = sorted(ax.get_xlim() if which == "x" else ax.get_ylim())
    return float(lo), float(hi)


def set_range(fig, which: str, text) -> bool:
    """Set the main axes' range on *which* ('x' / 'y') and, with a step, the tick spacing.
    An empty min / max keeps that end where the plot put it; an axis drawn upside down stays so."""
    lo, hi, step = parse_range(text)
    if lo is None and hi is None and step is None:
        return False
    ax = main_axes(fig, which)
    if ax is None:
        return False
    get = ax.get_xlim if which == "x" else ax.get_ylim
    setter = ax.set_xlim if which == "x" else ax.set_ylim
    inverted = ax.xaxis_inverted() if which == "x" else ax.yaxis_inverted()
    log = (ax.get_xscale() if which == "x" else ax.get_yscale()) == "log"
    cur_lo, cur_hi = sorted(get())
    a = cur_lo if lo is None else lo
    b = cur_hi if hi is None else hi
    if a > b:
        a, b = b, a
    if log and a <= 0:
        a = cur_lo if cur_lo > 0 else min(x for x in (b / 1000, 1e-9) if x > 0)
    if a == b:
        b = a + (abs(a) * 0.01 or 1.0)
    if ax.get_aspect() != "auto":
        ax.set_adjustable("box")       # a fixed aspect would otherwise move the limits again when drawn
    setter((b, a) if inverted else (a, b))
    if step is not None and not log and (b - a) / step <= 500:
        from matplotlib.ticker import MultipleLocator
        (ax.xaxis if which == "x" else ax.yaxis).set_major_locator(MultipleLocator(step))
    return True
