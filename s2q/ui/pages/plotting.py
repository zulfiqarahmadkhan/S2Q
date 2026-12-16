"""S2QPlotting page: 126 plot types for any CSV / Excel table (the plot gallery), shown directly."""
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QVBoxLayout, QWidget

from s2q.ui.theme import PALETTES
from s2q.ui.widgets import page_shell, scrollable, show_error

# Saved figures always use this white "paper" style, whatever the app theme.
PRINT_COLORS = dict(PALETTES["light"], bg_card="#ffffff", bg_input="#ffffff", text="#1a1a1a",
                    text_secondary="#333333", plot_grid="#d0d0d0")


class PlottingPage(QWidget):
    open_in_viewer = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        page, col = page_shell("S2QPlotting", "Make any of 126 plot types from a CSV / Excel table "
                                              "(your S2Q results or any other data).")
        # the gallery is built the first time the page is shown (keeps start-up fast)
        self._gallery_holder = QWidget()
        QVBoxLayout(self._gallery_holder).setContentsMargins(0, 0, 0, 0)
        self._gallery = None
        col.addWidget(self._gallery_holder)
        col.addStretch()

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(scrollable(page))

    def showEvent(self, ev):
        super().showEvent(ev)
        self._ensure_gallery()

    def _ensure_gallery(self, *_):
        if self._gallery is not None:
            return
        from s2q.ui.pages.plot_gallery import PlotGalleryTab
        try:
            self._gallery = PlotGalleryTab(self)
        except Exception as e:
            show_error(self, "S2QPlotting", "The plots could not be opened.", str(e))
            return
        self._gallery_holder.layout().addWidget(self._gallery)
