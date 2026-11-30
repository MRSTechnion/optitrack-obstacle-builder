"""
Colour picking for the selected obstacle.

    ColourButton : shows the colour (swatch + hex); click → a pop-up picker
    ColourPicker : the palette swatches, a hex code field and Custom… (the
                   system colour dialog)

Signals (both):
    colour_changed(colour: str) — "#RRGGBB"
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QPixmap
from PyQt6.QtWidgets import (
    QColorDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..colours import PALETTE, normalise


class ColourPicker(QWidget):

    colour_changed   = pyqtSignal(str)
    custom_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.dialog_parent: QWidget | None = None   # parent of the Custom… dialog
        self._colour = PALETTE[0][1]
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        grid = QGridLayout()
        grid.setSpacing(4)
        grid.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self._swatches: list[QPushButton] = []
        for i, (name, hexstr) in enumerate(PALETTE):
            b = QPushButton()
            b.setFixedSize(22, 22)
            b.setToolTip(f"{name} {hexstr}")
            b.setCheckable(True)
            b.setProperty("colour", hexstr)
            b.clicked.connect(lambda _c=False, h=hexstr: self._pick(h))
            grid.addWidget(b, i // 5, i % 5)          # two rows: fits the sidebar
            self._swatches.append(b)
        layout.addLayout(grid)

        row = QHBoxLayout()
        self._hex = QLineEdit()
        self._hex.setPlaceholderText("#RRGGBB")
        self._hex.setMaxLength(7)
        self._hex.setToolTip("Any colour as a hex code, e.g. #1D9E75")
        self._hex.editingFinished.connect(self._on_hex)
        custom = QPushButton("Custom…")
        custom.clicked.connect(self._on_custom)
        row.addWidget(self._hex, stretch=1)
        row.addWidget(custom)
        layout.addLayout(row)
        self._refresh()

    def colour(self) -> str:
        return self._colour

    def set_colour(self, colour: str):
        """Show a colour (no colour_changed)."""
        self._colour = normalise(colour) or self._colour
        self._refresh()

    def _pick(self, colour: str):
        colour = normalise(colour)
        if colour is None:
            self._refresh()                        # restore the field
            return
        changed = colour != self._colour
        self._colour = colour
        self._refresh()
        if changed:
            self.colour_changed.emit(colour)

    def _on_hex(self):
        self._pick(self._hex.text())

    def _on_custom(self):
        self.custom_requested.emit()               # e.g. close a pop-up first
        parent = self.dialog_parent or self
        chosen = QColorDialog.getColor(QColor(self._colour), parent, "Obstacle colour")
        if chosen.isValid():
            self._pick(chosen.name())

    def _refresh(self):
        for b in self._swatches:
            hexstr = b.property("colour")
            on = hexstr == self._colour
            b.setChecked(on)
            border = "2px solid white" if on else "1px solid #333"
            b.setStyleSheet(f"QPushButton {{ background: {hexstr}; border: {border}; }}")
        self._hex.setText(self._colour)


class ColourButton(QPushButton):
    """
    A button showing a colour (swatch + hex). Clicking it opens a pop-up
    ColourPicker; picking a colour closes it and emits colour_changed.
    """

    colour_changed = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._popup = QFrame(self, Qt.WindowType.Popup)
        self._popup.setFrameShape(QFrame.Shape.StyledPanel)
        box = QVBoxLayout(self._popup)
        box.setContentsMargins(8, 8, 8, 8)
        self.picker = ColourPicker(self._popup)
        box.addWidget(self.picker)
        self.picker.colour_changed.connect(self._on_picked)
        self.picker.custom_requested.connect(self._before_custom)
        self.clicked.connect(self.open_popup)
        self.setToolTip("Change the colour")
        self.set_colour(self.picker.colour())

    def colour(self) -> str:
        return self.picker.colour()

    def set_colour(self, colour: str):
        """Show a colour (no colour_changed)."""
        self.picker.set_colour(colour)
        shown = self.picker.colour()
        pix = QPixmap(28, 14)
        pix.fill(QColor(shown))
        self.setIcon(QIcon(pix))
        self.setIconSize(pix.size())
        self.setText(f"  {shown}")

    def open_popup(self):
        self._popup.adjustSize()
        self._popup.move(self.mapToGlobal(self.rect().bottomLeft()))
        self._popup.show()

    def _before_custom(self):
        self._popup.hide()
        self.picker.dialog_parent = self.window()

    def _on_picked(self, colour: str):
        self._popup.hide()
        self.set_colour(colour)
        self.colour_changed.emit(colour)
