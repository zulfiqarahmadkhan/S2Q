"""Line-profile window of the correction editor: intensity of every channel along a drawn line."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QAbstractItemView, QCheckBox, QColorDialog, QComboBox, QFileDialog, QHBoxLayout, QHeaderView, QLabel,
    QMenu, QMessageBox, QPushButton, QScrollArea, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

_COLOURS_KEY = "line_profile/colours"     # settings key: {channel name: "#rrggbb"} chosen by the user

# channel colours: named RGB channels get their own colour, others follow this list
_PALETTE = ["#e5484d", "#30a46c", "#3b82f6", "#d946ef", "#06b6d4", "#f59e0b", "#64748b", "#111111"]
_NAMED = {"red": "#e5484d", "r": "#e5484d", "green": "#30a46c", "g": "#30a46c", "blue": "#3b82f6", "b": "#3b82f6",
          "intensity": "#111111"}


def themed_window(w: QWidget):
    """Top-level windows don't get the page background; give them the theme's background."""
    from s2q.ui.theme import COLORS
    w.setObjectName("ToolWindow")
    w.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
    w.setStyleSheet(f"QWidget#ToolWindow {{ background-color: {COLORS['bg_base']}; }} "
                    f"QWidget#ToolWindow QLabel {{ color: {COLORS['text']}; background: transparent; }}")


def channel_colour(name: str, i: int) -> str:
    return _NAMED.get(name.strip().lower().split()[-1], _PALETTE[i % len(_PALETTE)])


class LineProfileWindow(QWidget):
    """Plot + table of a line profile. Emits ``width_changed`` when the line width is changed."""
    width_changed = pyqtSignal(int)
    clear_requested = pyqtSignal()
    layers_changed = pyqtSignal()          # the user ticked / unticked a layer (or "Follow shown layers")

    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Line profile")
        self.resize(980, 860)
        themed_window(self)
        self._result = None
        self._source = ""
        self._colours: dict[str, str] = {}
        self._custom_colours: dict[str, str] = self._load_custom_colours()
        self._layer_checks: dict[str, QCheckBox] = {}

        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(10)
        self.width_spin = self._spin(ctrl, "Line width", 1, 500, 1, " px",
                                     "Thickness of the line: pixels across it are averaged (plot) and summed "
                                     "(integrated intensity)")
        self.width_spin.valueChanged.connect(self.width_changed.emit)
        self.plot_w = self._spin(ctrl, "Plot width", 300, 4000, 820, " px", "Width of the plot (also when saving)")
        self.plot_h = self._spin(ctrl, "Plot height", 200, 3000, 380, " px", "Height of the plot (also when saving)")
        self.plot_w.valueChanged.connect(self._resize_plot)
        self.plot_h.valueChanged.connect(self._resize_plot)
        self.norm_chk = QCheckBox("Normalise each channel (0–1)")
        self.norm_chk.setToolTip("Compare the shape of channels with very different brightness")
        self.norm_chk.toggled.connect(lambda _: self._draw())
        ctrl.addWidget(self.norm_chk)
        self.cells_chk = QCheckBox("Shade cells")
        self.cells_chk.setChecked(True)
        self.cells_chk.setToolTip("Grey bands where the line crosses a cell of the mask")
        self.cells_chk.toggled.connect(lambda _: self._draw())
        ctrl.addWidget(self.cells_chk)
        ctrl.addStretch()
        root.addLayout(ctrl)

        # second row: legend placement + which channels to draw
        row2 = QHBoxLayout()
        row2.setSpacing(10)
        row2.addWidget(QLabel("Legend"))
        self.legend_combo = QComboBox()
        for text, key in [("Inside (best place)", "best"), ("Outside, right", "outside"),
                          ("Below the plot", "below"), ("Off", "off")]:
            self.legend_combo.addItem(text, key)
        self.legend_combo.setToolTip("Move the legend off the curves, or hide it")
        self.legend_combo.currentIndexChanged.connect(lambda _: self._draw())
        row2.addWidget(self.legend_combo)
        row2.addSpacing(16)
        row2.addWidget(QLabel("Channels"))
        self._chan_box = QHBoxLayout()
        self._chan_box.setSpacing(8)
        row2.addLayout(self._chan_box)
        row2.addSpacing(16)
        lay_lbl = QLabel("Layers")
        lay_lbl.setToolTip("Which image layers of the correction window are profiled")
        row2.addWidget(lay_lbl)
        # many layers (e.g. every time point) scroll sideways instead of widening the window
        lay_host = QWidget()
        self._layer_box = QHBoxLayout(lay_host)
        self._layer_box.setContentsMargins(0, 0, 0, 0)
        self._layer_box.setSpacing(8)
        self._layer_box.addStretch()
        lay_scroll = QScrollArea()
        lay_scroll.setWidget(lay_host)
        lay_scroll.setWidgetResizable(True)
        lay_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        lay_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        lay_scroll.setFixedHeight(lay_host.sizeHint().height() + 22)
        lay_scroll.setMinimumWidth(160)
        lay_scroll.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }")
        row2.addWidget(lay_scroll, 1)
        self.follow_chk = QCheckBox("Follow shown layers")
        self.follow_chk.setChecked(True)
        self.follow_chk.setToolTip("Profile the image layers that are ticked (shown) in the correction window; "
                                   "tick layers here to choose them yourself")
        self.follow_chk.toggled.connect(lambda _: self.layers_changed.emit())
        row2.addWidget(self.follow_chk)
        root.addLayout(row2)
        self._chan_checks: dict[str, QCheckBox] = {}
        self._chan_swatches: dict[str, QPushButton] = {}
        self._chan_items: dict[str, QWidget] = {}       # tick box + colour button of one channel

        self.fig = Figure(facecolor="white", layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        holder = QScrollArea()
        holder.setWidget(self.canvas)
        holder.setWidgetResizable(False)
        holder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        holder.setStyleSheet("QScrollArea { background: white; }")
        self._holder = holder
        root.addWidget(holder, 1)
        self._resize_plot()

        self.info = QLabel("Drag a line on the image with the Line profile tool (I).")
        self.info.setWordWrap(True)
        root.addWidget(self.info)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Channel", "Mean", "Min", "Max", "Integrated intensity", "Points"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setMaximumHeight(150)
        root.addWidget(self.table)

        btns = QHBoxLayout()
        save = QPushButton("Save plot…")
        save.clicked.connect(self._save_plot)
        csv_btn = QPushButton("Export CSV…")
        csv_btn.clicked.connect(self._export_csv)
        clear = QPushButton("Clear line")
        clear.clicked.connect(self.clear_requested.emit)
        for b in (save, csv_btn, clear):
            btns.addWidget(b)
        btns.addStretch()
        root.addLayout(btns)

    @staticmethod
    def _spin(layout, label, lo, hi, val, suffix, tip):
        lbl = QLabel(label)
        s = QSpinBox()
        s.setRange(lo, hi)
        s.setValue(val)
        s.setSuffix(suffix)
        s.setToolTip(tip)
        lbl.setToolTip(tip)
        layout.addWidget(lbl)
        layout.addWidget(s)
        return s

    # ── data ──────────────────────────────────────────────────────────────

    def set_result(self, result: dict, source: str = ""):
        self._result, self._source = result, source
        r = result
        n = len(r["distance"])
        self.info.setText(f"{source}\nLine length {r['length']:.1f} {r['unit']} · width {r['width']} px · "
                          f"{n} points · {len(r['channels'])} channel(s). Integrated intensity = sum of all "
                          f"pixel values inside the line.")
        self._colours = self._channel_colours(r["channels"], self._custom_colours)
        self.table.setRowCount(len(r["channels"]))
        for row, ch in enumerate(r["channels"]):
            vals = [ch["name"], f"{ch['mean']:.4g}", f"{ch['min']:.4g}", f"{ch['max']:.4g}",
                    f"{ch['integrated']:.6g}", str(n)]
            for col, v in enumerate(vals):
                self.table.setItem(row, col, QTableWidgetItem(v))
        self._sync_channel_checks([c["name"] for c in r["channels"]])
        self._draw()

    @staticmethod
    def _channel_colours(channels, custom: dict | None = None) -> dict:
        """A distinct colour per curve: red / green / blue channels keep their colour where possible.
        Colours the user picked (*custom*, by channel name) always win."""
        custom = custom or {}
        out, used = {}, set(custom.values())
        for i, ch in enumerate(channels):
            if ch["name"] in custom:
                out[ch["name"]] = custom[ch["name"]]
                continue
            col = channel_colour(ch["name"], i)
            if col in used:
                col = next((c for c in _PALETTE if c not in used), col)
            used.add(col)
            out[ch["name"]] = col
        return out

    # ── colours chosen by the user ────────────────────────────────────────

    @staticmethod
    def _load_custom_colours() -> dict:
        try:
            from s2q.ui.widgets import settings
            data = json.loads(settings().value(_COLOURS_KEY, "{}", type=str) or "{}")
            return {str(k): str(v) for k, v in data.items() if QColor(str(v)).isValid()}
        except Exception:
            return {}

    def _save_custom_colours(self):
        try:
            from s2q.ui.widgets import settings
            settings().setValue(_COLOURS_KEY, json.dumps(self._custom_colours))
        except Exception:
            pass

    def _pick_colour(self, name: str):
        """Colour dialog for one channel's curve."""
        current = QColor(self._colours.get(name, channel_colour(name, 0)))
        col = QColorDialog.getColor(current, self, f"Colour of “{name}”")
        if not col.isValid():
            return                                   # cancelled
        self.set_channel_colour(name, col.name())

    def set_channel_colour(self, name: str, colour: str | None):
        """Use *colour* (``"#rrggbb"``) for channel *name*, or its default colour when *colour* is None.
        The choice is remembered between sessions."""
        if colour is None:
            self._custom_colours.pop(name, None)
        else:
            self._custom_colours[name] = QColor(colour).name()
        self._save_custom_colours()
        if self._result is not None:
            self._colours = self._channel_colours(self._result["channels"], self._custom_colours)
        self._style_channel_items()
        self._draw()

    def _reset_all_colours(self):
        self._custom_colours.clear()
        self._save_custom_colours()
        if self._result is not None:
            self._colours = self._channel_colours(self._result["channels"], self._custom_colours)
        self._style_channel_items()
        self._draw()

    def _swatch_menu(self, name: str, pos):
        btn = self._chan_swatches.get(name)
        if btn is None:
            return
        menu = QMenu(self)
        menu.addAction("Choose colour…", lambda: self._pick_colour(name))
        reset = menu.addAction("Reset to default colour", lambda: self.set_channel_colour(name, None))
        reset.setEnabled(name in self._custom_colours)
        reset_all = menu.addAction("Reset all channel colours", self._reset_all_colours)
        reset_all.setEnabled(bool(self._custom_colours))
        menu.exec(btn.mapToGlobal(pos))

    def clear_result(self, message: str):
        self._result = None
        self.info.setText(message)
        self.table.setRowCount(0)
        self._draw()

    # ── layers ────────────────────────────────────────────────────────────

    def set_layers(self, options: list, shown: set):
        """*options*: [(key, label)] of the image layers; *shown*: keys ticked in the correction window."""
        keys = [k for k, _ in options]
        if keys != list(self._layer_checks) or any(cb.text() != lab for (k, lab), cb in
                                                     zip(options, self._layer_checks.values())):
            old = {k: cb.isChecked() for k, cb in self._layer_checks.items()}
            for cb in self._layer_checks.values():
                self._layer_box.removeWidget(cb)
                cb.deleteLater()
            self._layer_checks = {}
            for k, label in options:
                cb = QCheckBox(label)
                cb.setChecked(old.get(k, k in shown))
                cb.setToolTip(label)
                cb.toggled.connect(self._on_layer_ticked)
                self._layer_box.insertWidget(self._layer_box.count() - 1, cb)   # before the stretch
                self._layer_checks[k] = cb
        if self.follow_chk.isChecked():
            for k, cb in self._layer_checks.items():
                cb.blockSignals(True)
                cb.setChecked(k in shown)
                cb.blockSignals(False)

    def _on_layer_ticked(self, _=None):
        self.follow_chk.blockSignals(True)
        self.follow_chk.setChecked(False)          # chosen by hand from now on
        self.follow_chk.blockSignals(False)
        self.layers_changed.emit()

    def selected_layers(self) -> list:
        return [k for k, cb in self._layer_checks.items() if cb.isChecked()]

    def _sync_channel_checks(self, names: list[str]):
        """One tick box and colour button per channel; ticks are kept when the line or the time point changes."""
        if list(self._chan_checks) == names:
            self._style_channel_items()
            return
        old = {k: cb.isChecked() for k, cb in self._chan_checks.items()}
        for item in self._chan_items.values():
            self._chan_box.removeWidget(item)
            item.deleteLater()
        self._chan_checks, self._chan_swatches, self._chan_items = {}, {}, {}
        for name in names:
            item = QWidget()
            lay = QHBoxLayout(item)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(4)
            cb = QCheckBox(name)
            cb.setChecked(old.get(name, True))
            cb.toggled.connect(lambda _: self._draw())
            sw = QPushButton()
            sw.setFixedSize(18, 18)
            sw.setCursor(Qt.CursorShape.PointingHandCursor)
            sw.setToolTip(f"Colour of the “{name}” line: click to choose, right-click to reset")
            sw.clicked.connect(lambda _=False, n=name: self._pick_colour(n))
            sw.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            sw.customContextMenuRequested.connect(lambda pos, n=name: self._swatch_menu(n, pos))
            lay.addWidget(cb)
            lay.addWidget(sw)
            self._chan_box.addWidget(item)
            self._chan_checks[name], self._chan_swatches[name], self._chan_items[name] = cb, sw, item
        self._style_channel_items()

    def _style_channel_items(self):
        """Tick-box text and colour button in the colour of the channel's line."""
        for i, name in enumerate(self._chan_checks):
            col = self._colours.get(name, channel_colour(name, i))
            self._chan_checks[name].setStyleSheet(f"QCheckBox {{ color: {col}; font-weight: 600; }}")
            self._chan_swatches[name].setStyleSheet(
                f"QPushButton {{ background-color: {col}; border: 1px solid #888888; border-radius: 3px; "
                f"padding: 0px; min-width: 0px; min-height: 0px; }} "
                f"QPushButton:hover {{ border: 2px solid #444444; }}")

    def _resize_plot(self, *_):
        w, h = self.plot_w.value(), self.plot_h.value()
        self.canvas.setFixedSize(w, h)
        # show the whole plot (legend below it included) without scrolling, up to a sensible size
        self._holder.setMinimumHeight(min(h + 6, 900))
        if self.isVisible() and self.height() < self.sizeHint().height():
            self.resize(self.width(), min(self.sizeHint().height(), 1200))
        dpi = self.fig.get_dpi()
        self.fig.set_size_inches(w / dpi, h / dpi)
        self._draw()

    def _draw(self, fig=None):
        fig = fig or self.fig
        fig.clear()
        ax = fig.add_subplot(111)
        r = self._result
        if r is None:
            ax.text(0.5, 0.5, "Draw a line on the image (Line profile tool, I)", ha="center", va="center",
                    transform=ax.transAxes, color="#666666")
            ax.set_axis_off()
        else:
            d = r["distance"]
            if self.cells_chk.isChecked() and r.get("labels") is not None and len(d) > 1:
                inside = r["labels"] > 0
                edges = np.flatnonzero(np.diff(np.r_[0, inside.astype(int), 0]))
                for a, b in zip(edges[::2], edges[1::2]):
                    ax.axvspan(d[a], d[min(b, len(d) - 1)], color="#000000", alpha=0.07, lw=0)
            for i, ch in enumerate(r["channels"]):
                cb = self._chan_checks.get(ch["name"])
                if cb is not None and not cb.isChecked():
                    continue
                y = ch["profile"]
                if self.norm_chk.isChecked():
                    lo, hi = float(np.min(y)), float(np.max(y))
                    y = (y - lo) / (hi - lo) if hi > lo else y * 0
                ax.plot(d, y, color=self._colours.get(ch["name"], channel_colour(ch["name"], i)), lw=1.8,
                        ls=["-", "--", ":", "-."][ch.get("layer", 0) % 4], label=ch["name"])
            ax.set_xlabel(f"Distance along the line ({r['unit']})")
            ax.set_ylabel("Normalised intensity" if self.norm_chk.isChecked() else "Intensity (mean across the line width)")
            ax.set_xlim(d[0], d[-1] if len(d) > 1 else 1)
            ax.grid(True, color="#e5e5e5", lw=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            where = self.legend_combo.currentData()
            if len(ax.lines) > 1 and where != "off":
                # figure legends with "outside …" are fitted by the layout, so they are never cut off
                if where == "outside":
                    fig.legend(frameon=False, fontsize=9, loc="outside right upper")
                elif where == "below":
                    fig.legend(frameon=False, fontsize=9, loc="outside lower center", ncol=min(len(ax.lines), 6))
                else:
                    ax.legend(frameon=True, framealpha=0.85, edgecolor="none", fontsize=9, loc="best")
        if fig is self.fig:
            self.canvas.draw_idle()

    # ── export ────────────────────────────────────────────────────────────

    def _default_path(self, ext: str) -> str:
        base = Path(self._source.split("\n")[0].replace("Image: ", "")).stem if self._source else "line"
        return str(Path.home() / f"{base}_line_profile.{ext}")

    def _save_plot(self):
        if self._result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save plot", self._default_path("png"),
                                              "PNG (*.png);;SVG (*.svg);;PDF (*.pdf);;JPEG (*.jpg)")
        if not path:
            return
        from matplotlib.figure import Figure
        dpi = 300
        fig = Figure(figsize=(self.plot_w.value() / 100, self.plot_h.value() / 100), dpi=dpi,
                     facecolor="white", layout="constrained")
        self._draw(fig)
        fig.savefig(path, dpi=dpi, facecolor="white")
        QMessageBox.information(self, "Saved", f"Plot saved to:\n{path}")

    def _export_csv(self):
        if self._result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export line profile", self._default_path("csv"), "CSV (*.csv)")
        if not path:
            return
        r = self._result
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            names = [c["name"] for c in r["channels"]]
            w.writerow([f"distance_{r['unit']}"] + [f"{n} (mean across width)" for n in names]
                       + (["cell_label"] if r.get("labels") is not None else []))
            for i, dist in enumerate(r["distance"]):
                row = [f"{dist:.4f}"] + [f"{c['profile'][i]:.6g}" for c in r["channels"]]
                if r.get("labels") is not None:
                    row.append(int(r["labels"][i]))
                w.writerow(row)
            w.writerow([])
            w.writerow(["channel", "mean", "min", "max", "integrated_intensity", "line_length", "line_width_px"])
            for c in r["channels"]:
                w.writerow([c["name"], f"{c['mean']:.6g}", f"{c['min']:.6g}", f"{c['max']:.6g}",
                            f"{c['integrated']:.6g}", f"{r['length']:.3f} {r['unit']}", r["width"]])
        QMessageBox.information(self, "Exported", f"Line profile saved to:\n{path}")
